#!/usr/bin/env python3
from __future__ import annotations

import importlib
import math
import random
from pathlib import Path
from typing import Iterable

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import Dataset


from .backbone import config, model as model_module, model_adapted as adapted_module


INPUT_COLS = ["drug_row", "drug_col", "DepMap_ID", "drug_pair"]


def patch_dgl_pickle_alias() -> None:
    try:
        heterograph = importlib.import_module("dgl.heterograph")
        if not hasattr(heterograph, "DGLHeteroGraph"):
            setattr(heterograph, "DGLHeteroGraph", dgl.DGLGraph)
    except Exception:
        pass


def setup_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(gpu: int) -> torch.device:
    if int(gpu) >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{int(gpu)}")
    return torch.device("cpu")


def load_model_config(gpu: int, batch_size: int, epochs: int) -> dict:
    cfg = dict(config.model_config)
    cfg.update(gpu=int(gpu), batch_size=int(batch_size), epochs=int(epochs), out_dim=1)
    return cfg


def build_shared_base(model_dir: Path, cfg: dict, pair_fusion: str = "deepset") -> nn.Module:
    """Build the exact same scalar encoder class for regression and classification."""
    patch_dgl_pickle_alias()
    pair_graph = np.load(model_dir / "Pair_graph.npy", allow_pickle=True)
    cell = pd.read_csv(model_dir / "Cell_use.csv").drop(columns=["id"])
    drug_fp = pd.read_csv(model_dir / "Drug_use.csv").drop(columns=["id"])
    view1 = model_module.Net_View1(cfg, pair_graph)
    view2 = model_module.Net_View2(cfg, drug_fp, cell)
    model = adapted_module.NetAdaptive(
        cfg,
        pair_graph,
        drug_fp,
        cell,
        view1,
        view2,
        pair_fusion=str(pair_fusion),
        view_gate=True,
        view_norm=True,
        pair_view_scale=1.0,
    )
    model.uses_shared_encoder = True
    return model


class JointSynDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, task: str, extra_cols: Iterable[str] = ()):
        extra_cols = list(extra_cols)
        self.inputs = frame[INPUT_COLS].to_numpy(dtype=np.float32)
        if extra_cols:
            extra = frame[extra_cols].to_numpy(dtype=np.float32)
            self.inputs = np.concatenate((self.inputs, extra), axis=1)
        label_col = "synergy_loewe" if task == "reg" else "label"
        dtype = np.float32 if task == "reg" else np.int64
        self.labels = frame[label_col].to_numpy(dtype=dtype)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, index: int):
        return torch.from_numpy(self.inputs[index]).float(), self.labels[index]


def _kfold_groups(values: Iterable[int], repeat: int, fold: int) -> tuple[set[int], set[int]]:
    unique = np.array(sorted(set(int(v) for v in values)), dtype=int)
    kfold = KFold(n_splits=5, shuffle=True, random_state=int(repeat))
    for index, (train_index, test_index) in enumerate(kfold.split(unique), start=1):
        if index == int(fold):
            return set(unique[train_index].tolist()), set(unique[test_index].tolist())
    raise ValueError(f"fold must be in 1..5, got {fold}")


def _split_random(frame: pd.DataFrame, repeat: int, fold: int):
    kfold = KFold(n_splits=5, shuffle=True, random_state=int(repeat))
    for index, (train_val_index, test_index) in enumerate(kfold.split(frame), start=1):
        if index == int(fold):
            train_val = frame.iloc[train_val_index]
            test = frame.iloc[test_index]
            train, val = train_test_split(train_val, test_size=0.25, random_state=42)
            return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), {
                "split_rule": "row KFold; validation row split from train_val",
                "discarded_rows": 0,
            }
    raise ValueError(f"fold must be in 1..5, got {fold}")


def _split_group(frame: pd.DataFrame, column: str, repeat: int, fold: int, name: str):
    train_val_groups, test_groups = _kfold_groups(frame[column].astype(int), repeat, fold)
    train_groups, val_groups = train_test_split(sorted(train_val_groups), test_size=0.25, random_state=42)
    train_groups = set(int(value) for value in train_groups)
    val_groups = set(int(value) for value in val_groups)
    train = frame[frame[column].astype(int).isin(train_groups)]
    val = frame[frame[column].astype(int).isin(val_groups)]
    test = frame[frame[column].astype(int).isin(test_groups)]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), {
        "split_rule": f"{name} grouped KFold over {column}; grouped validation split",
        "discarded_rows": 0,
    }


def _split_drugout(frame: pd.DataFrame, repeat: int, fold: int):
    drugs = set(frame["drug_row"].astype(int)) | set(frame["drug_col"].astype(int))
    train_val_drugs, test_drugs = _kfold_groups(drugs, repeat, fold)
    train_drugs, val_drugs = train_test_split(sorted(train_val_drugs), test_size=0.25, random_state=42)
    train_drugs = set(int(value) for value in train_drugs)
    val_drugs = set(int(value) for value in val_drugs)

    def both_in(values: set[int]) -> pd.Series:
        return frame["drug_row"].astype(int).isin(values) & frame["drug_col"].astype(int).isin(values)

    train = frame[both_in(train_drugs)]
    val = frame[both_in(val_drugs)]
    test = frame[both_in(test_drugs)]
    kept = set(train.index) | set(val.index) | set(test.index)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), {
        "split_rule": "DrugOut KFold over unique drugs; mixed-split drug pairs discarded",
        "discarded_rows": int(len(frame) - len(kept)),
    }


def make_split(frame: pd.DataFrame, protocol: str, repeat: int, fold: int):
    if protocol == "random":
        return _split_random(frame, repeat, fold)
    if protocol == "pairout":
        return _split_group(frame, "drug_pair", repeat, fold, "PairOut")
    if protocol == "cellout":
        return _split_group(frame, "DepMap_ID", repeat, fold, "CellOut")
    if protocol == "drugout":
        return _split_drugout(frame, repeat, fold)
    raise ValueError(protocol)


def negative_pearson_loss(score: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    score = score.reshape(-1).float()
    target = target.reshape(-1).float()
    if score.numel() < 3:
        return score.new_tensor(0.0)
    score = score - score.mean()
    target = target - target.mean()
    denom = torch.sqrt(torch.sum(score * score) + eps) * torch.sqrt(torch.sum(target * target) + eps)
    return 1.0 - torch.sum(score * target) / denom


def grouped_rank_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    group_ids: torch.Tensor,
    margin: float = 0.05,
    max_pairs: int = 1024,
) -> torch.Tensor:
    score = score.reshape(-1)
    target = target.reshape(-1).float()
    group_ids = group_ids.reshape(-1).to(score.device)
    if score.numel() < 2:
        return score.new_tensor(0.0)
    same_group = group_ids.unsqueeze(1) == group_ids.unsqueeze(0)
    target_difference = target.unsqueeze(1) - target.unsqueeze(0)
    positive = torch.nonzero(same_group & (target_difference > 1e-6), as_tuple=False)
    if positive.numel() == 0:
        return score.new_tensor(0.0)
    high = positive[:, 0]
    low = positive[:, 1]
    pair_loss = F.relu(float(margin) - (score[high] - score[low]))
    positive_groups = group_ids[high]
    unique_groups, inverse = torch.unique(positive_groups, sorted=False, return_inverse=True)
    sums = score.new_zeros(unique_groups.numel())
    counts = score.new_zeros(sums.shape)
    sums.index_add_(0, inverse, pair_loss)
    counts.index_add_(0, inverse, torch.ones_like(pair_loss))
    return torch.mean(sums / torch.clamp_min(counts, 1.0))


def universal_rank_loss(score: torch.Tensor, target: torch.Tensor, inputs: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    pair = grouped_rank_loss(score, target, inputs[:, 3].long(), margin=margin)
    cell = inputs[:, 2].long()
    left = grouped_rank_loss(score, target, inputs[:, 0].long() * 100000 + cell, margin=margin)
    right = grouped_rank_loss(score, target, inputs[:, 1].long() * 100000 + cell, margin=margin)
    return 0.5 * pair + 0.25 * left + 0.25 * right


def safe_pcc(true: np.ndarray, pred: np.ndarray) -> float:
    if len(true) < 2 or np.std(true) <= 1e-12 or np.std(pred) <= 1e-12:
        return 0.0
    return float(pearsonr(true, pred)[0])


def reg_metrics(frame: pd.DataFrame) -> dict[str, float]:
    true = frame["true"].to_numpy(float)
    pred = frame["pred"].to_numpy(float)
    mse = float(mean_squared_error(true, pred))
    true_class = (true > 0.0).astype(int)
    pred_class = (pred > 0.0).astype(int)
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "r2": float(r2_score(true, pred)),
        "pcc": safe_pcc(true, pred),
        "f1_at_0": float(f1_score(true_class, pred_class, zero_division=0)),
        "kappa_at_0": float(cohen_kappa_score(true_class, pred_class)),
    }


def cls_metrics(frame: pd.DataFrame) -> dict[str, float]:
    true = frame["true"].to_numpy(dtype=np.int64)
    pred = frame["pred"].to_numpy(dtype=np.int64)
    return {
        "f1": float(f1_score(true, pred, zero_division=0)),
        "kappa": float(cohen_kappa_score(true, pred)),
    }


def select_score(task: str, metrics: dict[str, float]) -> float:
    if task == "reg":
        return float(metrics["pcc"]) + 0.10 * float(metrics["r2"]) - 0.003 * float(metrics["rmse"])
    return 0.5 * float(metrics["f1"]) + 0.5 * float(metrics["kappa"])
