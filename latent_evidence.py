#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


EMPIRICAL_COLUMNS = [
    "emp_global_mean",
    "emp_drug_mean_avg",
    "emp_drug_mean_absdiff",
    "emp_drug_log_count_min",
    "emp_drug_seen_min",
    "emp_drug_missing_min",
    "emp_drug_cell_mean_avg",
    "emp_drug_cell_mean_absdiff",
    "emp_drug_cell_log_count_min",
    "emp_drug_cell_seen_min",
    "emp_drug_cell_missing_min",
    "emp_cell_mean",
    "emp_cell_log_count",
    "emp_cell_seen",
    "emp_cell_missing",
    "emp_pair_mean",
    "emp_pair_log_count",
    "emp_pair_seen",
    "emp_pair_missing",
]


def _task_spec(task: str) -> tuple[str, float]:
    if task == "reg":
        return "synergy_loewe", 20.0
    if task == "cls":
        return "label", 1.0
    raise ValueError(task)


def _build_stats(frame: pd.DataFrame, label_col: str, key_fn) -> tuple[dict, dict]:
    sums: dict = {}
    counts: dict = {}
    for row in frame.itertuples(index=False):
        value = float(getattr(row, label_col))
        for key in key_fn(row):
            sums[key] = float(sums.get(key, 0.0)) + value
            counts[key] = int(counts.get(key, 0)) + 1
    return sums, counts


def _lookup(
    frame: pd.DataFrame,
    label_col: str,
    sums: dict,
    counts: dict,
    keys: list,
    fallback: float,
    leave_one_out: bool,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.empty(len(frame), dtype=np.float32)
    available = np.empty(len(frame), dtype=np.float32)
    labels = frame[label_col].to_numpy(dtype=float)
    for index, key in enumerate(keys):
        total = float(sums.get(key, 0.0))
        count = int(counts.get(key, 0))
        if leave_one_out and count > 0:
            total -= float(labels[index])
            count -= 1
        available[index] = float(max(count, 0))
        values[index] = np.float32(total / count if count > 0 else fallback)
    return values, available


def add_train_only_evidence(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    task: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict]:
    """Attach one task-normalized feature schema without using a protocol name."""
    label_col, scale = _task_spec(task)
    global_mean = float(train[label_col].astype(float).mean())
    drug_sums, drug_counts = _build_stats(
        train, label_col, lambda row: [int(row.drug_row), int(row.drug_col)]
    )
    drug_cell_sums, drug_cell_counts = _build_stats(
        train,
        label_col,
        lambda row: [
            (int(row.drug_row), int(row.DepMap_ID)),
            (int(row.drug_col), int(row.DepMap_ID)),
        ],
    )
    cell_sums, cell_counts = _build_stats(train, label_col, lambda row: [int(row.DepMap_ID)])
    pair_sums, pair_counts = _build_stats(train, label_col, lambda row: [int(row.drug_pair)])

    def attach(frame: pd.DataFrame, leave_one_out: bool) -> pd.DataFrame:
        out = frame.copy()
        drug_a, drug_a_count = _lookup(
            out, label_col, drug_sums, drug_counts, out["drug_row"].astype(int).tolist(), global_mean, leave_one_out
        )
        drug_b, drug_b_count = _lookup(
            out, label_col, drug_sums, drug_counts, out["drug_col"].astype(int).tolist(), global_mean, leave_one_out
        )
        keys_a = list(zip(out["drug_row"].astype(int), out["DepMap_ID"].astype(int)))
        keys_b = list(zip(out["drug_col"].astype(int), out["DepMap_ID"].astype(int)))
        dc_a, dc_a_count = _lookup(
            out, label_col, drug_cell_sums, drug_cell_counts, keys_a, global_mean, leave_one_out
        )
        dc_b, dc_b_count = _lookup(
            out, label_col, drug_cell_sums, drug_cell_counts, keys_b, global_mean, leave_one_out
        )
        cell_mean, cell_count = _lookup(
            out, label_col, cell_sums, cell_counts, out["DepMap_ID"].astype(int).tolist(), global_mean, leave_one_out
        )
        pair_mean, pair_count = _lookup(
            out, label_col, pair_sums, pair_counts, out["drug_pair"].astype(int).tolist(), global_mean, leave_one_out
        )
        drug_min_count = np.minimum(drug_a_count, drug_b_count)
        dc_min_count = np.minimum(dc_a_count, dc_b_count)
        out["emp_global_mean"] = np.float32(global_mean / scale)
        out["emp_drug_mean_avg"] = (0.5 * (drug_a + drug_b) / scale).astype(np.float32)
        out["emp_drug_mean_absdiff"] = (np.abs(drug_a - drug_b) / scale).astype(np.float32)
        out["emp_drug_log_count_min"] = np.log1p(drug_min_count).astype(np.float32)
        out["emp_drug_seen_min"] = (drug_min_count > 0).astype(np.float32)
        out["emp_drug_missing_min"] = (drug_min_count <= 0).astype(np.float32)
        out["emp_drug_cell_mean_avg"] = (0.5 * (dc_a + dc_b) / scale).astype(np.float32)
        out["emp_drug_cell_mean_absdiff"] = (np.abs(dc_a - dc_b) / scale).astype(np.float32)
        out["emp_drug_cell_log_count_min"] = np.log1p(dc_min_count).astype(np.float32)
        out["emp_drug_cell_seen_min"] = (dc_min_count > 0).astype(np.float32)
        out["emp_drug_cell_missing_min"] = (dc_min_count <= 0).astype(np.float32)
        out["emp_cell_mean"] = (cell_mean / scale).astype(np.float32)
        out["emp_cell_log_count"] = np.log1p(cell_count).astype(np.float32)
        out["emp_cell_seen"] = (cell_count > 0).astype(np.float32)
        out["emp_cell_missing"] = (cell_count <= 0).astype(np.float32)
        out["emp_pair_mean"] = (pair_mean / scale).astype(np.float32)
        out["emp_pair_log_count"] = np.log1p(pair_count).astype(np.float32)
        out["emp_pair_seen"] = (pair_count > 0).astype(np.float32)
        out["emp_pair_missing"] = (pair_count <= 0).astype(np.float32)
        return out

    train_out = attach(train, True)
    val_out = attach(val, False)
    test_out = attach(test, False)
    seen_columns = [column for column in EMPIRICAL_COLUMNS if "seen" in column]
    report = {
        "task": task,
        "label_col": label_col,
        "label_scale": float(scale),
        "global_mean": global_mean,
        "feature_cols": list(EMPIRICAL_COLUMNS),
        "policy": "identical schema for every split protocol; train rows use LOO and val/test use train-only statistics",
        "validation_seen_rates": {column: float(val_out[column].mean()) for column in seen_columns},
        "test_seen_rates": {column: float(test_out[column].mean()) for column in seen_columns},
    }
    return train_out, val_out, test_out, list(EMPIRICAL_COLUMNS), report


class LatentResponseTeacher(nn.Module):
    def __init__(self, n_drugs: int, n_cells: int, dim: int, initial_bias: float):
        super().__init__()
        self.drug = nn.Embedding(int(n_drugs), int(dim))
        self.cell = nn.Embedding(int(n_cells), int(dim))
        self.drug_bias = nn.Embedding(int(n_drugs), 1)
        self.cell_bias = nn.Embedding(int(n_cells), 1)
        self.head = nn.Sequential(
            nn.LayerNorm(int(dim) * 7),
            nn.Linear(int(dim) * 7, max(32, int(dim) * 4)),
            nn.GELU(),
            nn.Linear(max(32, int(dim) * 4), 1),
        )
        self.global_bias = nn.Parameter(torch.tensor(float(initial_bias), dtype=torch.float32))
        nn.init.normal_(self.drug.weight, std=0.05)
        nn.init.normal_(self.cell.weight, std=0.05)
        nn.init.zeros_(self.drug_bias.weight)
        nn.init.zeros_(self.cell_bias.weight)
        nn.init.kaiming_normal_(self.head[1].weight)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, drug_a: torch.Tensor, drug_b: torch.Tensor, cell: torch.Tensor):
        a = self.drug(drug_a.long())
        b = self.drug(drug_b.long())
        c = self.cell(cell.long())
        sym = 0.5 * (a + b)
        diff = torch.abs(a - b)
        prod = a * b
        features = torch.cat((sym, diff, prod, c, sym * c, diff * c, prod * c), dim=1)
        prediction = (
            self.global_bias
            + self.drug_bias(drug_a.long()).reshape(-1)
            + self.drug_bias(drug_b.long()).reshape(-1)
            + self.cell_bias(cell.long()).reshape(-1)
            + self.head(features).reshape(-1)
        )
        scale = float(max(1, a.shape[1])) ** 0.5
        auxiliary = {
            "drug_dot": torch.sum(a * b, dim=1) / scale,
            "cell_sym_dot": torch.sum(sym * c, dim=1) / scale,
            "cell_diff_dot": torch.sum(diff * c, dim=1) / scale,
            "latent_norm": 0.5 * (torch.linalg.vector_norm(a, dim=1) + torch.linalg.vector_norm(b, dim=1)),
            "token": torch.cat((sym, diff, prod, c, sym * c, diff * c), dim=1),
        }
        return prediction, auxiliary


def _fit_teacher(
    fit_frame: pd.DataFrame,
    predict_frame: pd.DataFrame,
    task: str,
    n_drugs: int,
    n_cells: int,
    dim: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    global_scaled: float,
) -> dict[str, np.ndarray]:
    label_col, scale = _task_spec(task)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    model = LatentResponseTeacher(n_drugs, n_cells, dim, global_scaled).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    a = torch.as_tensor(fit_frame["drug_row"].to_numpy(int), dtype=torch.long, device=device)
    b = torch.as_tensor(fit_frame["drug_col"].to_numpy(int), dtype=torch.long, device=device)
    c = torch.as_tensor(fit_frame["DepMap_ID"].to_numpy(int), dtype=torch.long, device=device)
    target = torch.as_tensor(fit_frame[label_col].to_numpy(float) / scale, dtype=torch.float32, device=device)
    batch_size = min(2048, max(128, len(fit_frame)))
    for _ in range(int(epochs)):
        order = torch.randperm(len(fit_frame), device=device)
        for start in range(0, len(fit_frame), batch_size):
            index = order[start : start + batch_size]
            prediction, _ = model(a[index], b[index], c[index])
            loss = F.mse_loss(prediction, target[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    pa = torch.as_tensor(predict_frame["drug_row"].to_numpy(int), dtype=torch.long, device=device)
    pb = torch.as_tensor(predict_frame["drug_col"].to_numpy(int), dtype=torch.long, device=device)
    pc = torch.as_tensor(predict_frame["DepMap_ID"].to_numpy(int), dtype=torch.long, device=device)
    output = {key: [] for key in ["pred", "centered", "drug_dot", "cell_sym_dot", "cell_diff_dot", "latent_norm", "token"]}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(predict_frame), batch_size):
            prediction, auxiliary = model(pa[start : start + batch_size], pb[start : start + batch_size], pc[start : start + batch_size])
            output["pred"].append(prediction.cpu().numpy().astype(np.float32))
            output["centered"].append((prediction - global_scaled).cpu().numpy().astype(np.float32))
            for key in ["drug_dot", "cell_sym_dot", "cell_diff_dot", "latent_norm", "token"]:
                output[key].append(auxiliary[key].cpu().numpy().astype(np.float32))
    return {key: np.concatenate(values).astype(np.float32) for key, values in output.items()}


def add_latent_tokens(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    task: str,
    dim: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    oof_folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict]:
    """Use pair-grouped OOF for every protocol, so no protocol switch is needed."""
    label_col, scale = _task_spec(task)
    frames = [train, val, test]
    n_drugs = max(int(max(frame["drug_row"].max(), frame["drug_col"].max())) for frame in frames) + 1
    n_cells = max(int(frame["DepMap_ID"].max()) for frame in frames) + 1
    full_global_scaled = float(train[label_col].astype(float).mean() / scale)
    pair_keys = train["drug_pair"].to_numpy(dtype=int)
    unique_pairs = np.array(sorted(set(pair_keys.tolist())), dtype=int)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(unique_pairs)
    pair_fold = {int(pair): int(index % int(oof_folds)) for index, pair in enumerate(unique_pairs)}
    folds = np.asarray([pair_fold[int(pair)] for pair in pair_keys], dtype=int)
    token_dim = int(dim) * 6
    keys = ["pred", "centered", "drug_dot", "cell_sym_dot", "cell_diff_dot", "latent_norm"]
    train_prediction = {key: np.zeros(len(train), dtype=np.float32) for key in keys}
    train_prediction["token"] = np.zeros((len(train), token_dim), dtype=np.float32)
    train_global_scaled = np.zeros(len(train), dtype=np.float32)
    for fold in range(int(oof_folds)):
        fit_mask = folds != fold
        prediction_mask = ~fit_mask
        fold_global_scaled = float(train.loc[fit_mask, label_col].astype(float).mean() / scale)
        prediction = _fit_teacher(
            train.iloc[fit_mask].reset_index(drop=True),
            train.iloc[prediction_mask].reset_index(drop=True),
            task,
            n_drugs,
            n_cells,
            dim,
            epochs,
            lr,
            weight_decay,
            seed + fold + 1,
            fold_global_scaled,
        )
        for key, value in prediction.items():
            train_prediction[key][prediction_mask] = value
        train_global_scaled[prediction_mask] = np.float32(fold_global_scaled)

    evaluation = pd.concat((val, test), ignore_index=True)
    evaluation_prediction = _fit_teacher(
        train,
        evaluation,
        task,
        n_drugs,
        n_cells,
        dim,
        epochs,
        lr,
        weight_decay,
        seed + 101,
        full_global_scaled,
    )
    val_prediction = {key: value[: len(val)] for key, value in evaluation_prediction.items()}
    test_prediction = {key: value[len(val) :] for key, value in evaluation_prediction.items()}

    scalar_columns = [
        "latent_pred",
        "latent_centered",
        "latent_drug_dot",
        "latent_cell_sym_dot",
        "latent_cell_diff_dot",
        "latent_norm",
    ]
    token_columns = [f"latent_tok_{index:03d}" for index in range(token_dim)]

    def attach(
        frame: pd.DataFrame,
        prediction: dict[str, np.ndarray],
        fallback_scaled: float | np.ndarray,
    ) -> pd.DataFrame:
        out = frame.copy()
        for key, column in zip(keys, scalar_columns):
            out[column] = prediction[key]
        for index, column in enumerate(token_columns):
            out[column] = prediction["token"][:, index]
        invalid = (out["emp_drug_seen_min"].to_numpy(float) < 0.5) | (out["emp_cell_seen"].to_numpy(float) < 0.5)
        if np.any(invalid):
            fallback = np.asarray(fallback_scaled, dtype=np.float32)
            out.loc[invalid, "latent_pred"] = (
                fallback[invalid] if fallback.ndim else np.float32(fallback)
            )
            out.loc[invalid, [column for column in scalar_columns if column != "latent_pred"]] = np.float32(0.0)
            out.loc[invalid, token_columns] = np.float32(0.0)
        return out

    report = {
        "task": task,
        "dim": int(dim),
        "epochs": int(epochs),
        "oof_folds": int(oof_folds),
        "policy": "drug-pair-grouped OOF for train rows in every protocol; val/test use one full train-only teacher",
        "unseen_policy": "latent tokens are zeroed when a drug or cell has no train observation",
    }
    columns = scalar_columns + token_columns
    return (
        attach(train, train_prediction, train_global_scaled),
        attach(val, val_prediction, full_global_scaled),
        attach(test, test_prediction, full_global_scaled),
        columns,
        report,
    )


def build_feature_frames(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    task: str,
    latent_dim: int,
    latent_epochs: int,
    latent_lr: float,
    latent_weight_decay: float,
    latent_oof_folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict]:
    train, val, test, empirical_columns, empirical_report = add_train_only_evidence(train, val, test, task)
    train, val, test, latent_columns, latent_report = add_latent_tokens(
        train,
        val,
        test,
        task,
        latent_dim,
        latent_epochs,
        latent_lr,
        latent_weight_decay,
        latent_oof_folds,
        seed,
    )
    return train, val, test, empirical_columns + latent_columns, {
        "empirical": empirical_report,
        "latent": latent_report,
    }
