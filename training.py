#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


from . import core, evidence
from .fusion import SingleHeadFusionModel
from .model import EvidSyn


PROTOCOL_ORDER = {"random": 0, "pairout": 1, "cellout": 2, "drugout": 3}
TASK_ORDER = {"reg": 0, "cls": 1}
LABEL_SCALE = {"reg": 20.0, "cls": 1.0}
SINGLE_HEAD_FORBIDDEN_STATE_FRAGMENTS = ("expert", "router", "pair_missing", "cell_missing", "drug_missing")
MODEL_FORBIDDEN_IDENTIFIERS = ("random", "pairout", "cellout", "drugout")
SUPPORT_CONDITIONED_VARIANT = "u4"  # Value stored in benchmark configurations.


class EnvironmentDataset(Dataset):
    def __init__(self, bundle: evidence.EnvironmentBundle):
        self.inputs = torch.from_numpy(bundle.train_inputs).float()
        self.full_inputs = torch.from_numpy(bundle.train_full_inputs).float()
        self.labels = torch.from_numpy(bundle.train_labels)
        self.environments = torch.from_numpy(bundle.train_environment).long()

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, index: int):
        return self.inputs[index], self.full_inputs[index], self.labels[index], self.environments[index]


class ArrayDataset(Dataset):
    def __init__(self, inputs: np.ndarray, labels: np.ndarray):
        self.inputs = torch.from_numpy(inputs).float()
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, index: int):
        return self.inputs[index], self.labels[index]


def data_dir(args, task: str) -> Path:
    return args.data_dir / task


def shared_model_dir(args) -> Path:
    return data_dir(args, "reg")


def read_raw(args, task: str) -> pd.DataFrame:
    frame = pd.read_csv(data_dir(args, task) / "data_to_split.csv")
    return frame.drop(columns=["Unnamed: 0"], errors="ignore")


def normalized_target(labels: torch.Tensor, task: str, device: torch.device) -> torch.Tensor:
    return labels.reshape(-1, 1).to(device, non_blocking=True).float() / float(LABEL_SCALE[task])


def positive_weight(train: pd.DataFrame, device: torch.device, enabled: bool) -> torch.Tensor | None:
    if not enabled:
        return None
    positive = max(1, int((train["label"].astype(int) == 1).sum()))
    negative = max(1, int((train["label"].astype(int) == 0).sum()))
    return torch.tensor([float(negative / positive) ** 0.5], dtype=torch.float32, device=device)


def predict_scalar(model: nn.Module, loader: DataLoader, task: str, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for inputs, labels in loader:
            output = model(inputs.to(device, non_blocking=True).float()).reshape(-1)
            if task == "reg":
                rows.append(
                    pd.DataFrame(
                        {
                            "true": labels.numpy().reshape(-1).astype(float),
                            "pred": output.cpu().numpy().astype(float) * float(LABEL_SCALE[task]),
                        }
                    )
                )
            else:
                probability = torch.sigmoid(output)
                rows.append(
                    pd.DataFrame(
                        {
                            "true": labels.numpy().reshape(-1).astype(int),
                            "pred": (probability >= 0.5).long().cpu().numpy().astype(int),
                            "prob": probability.cpu().numpy().astype(float),
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def predict_base(model: nn.Module, loader: DataLoader, task: str, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for inputs, labels in loader:
            output = model(inputs[:, :4].long()).reshape(-1)
            if task == "reg":
                rows.append(
                    pd.DataFrame(
                        {
                            "true": labels.numpy().reshape(-1).astype(float),
                            "pred": output.cpu().numpy().astype(float) * float(LABEL_SCALE[task]),
                        }
                    )
                )
            else:
                probability = torch.sigmoid(output)
                rows.append(
                    pd.DataFrame(
                        {
                            "true": labels.numpy().reshape(-1).astype(int),
                            "pred": (probability >= 0.5).long().cpu().numpy().astype(int),
                            "prob": probability.cpu().numpy().astype(float),
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def calculate_metrics(task: str, predictions: pd.DataFrame) -> dict[str, float]:
    return core.reg_metrics(predictions) if task == "reg" else core.cls_metrics(predictions)


def selection_score(task: str, metrics: dict[str, float]) -> float:
    return core.select_score(task, metrics)


def grouped_negative_pearson(
    output: torch.Tensor, target: torch.Tensor, group_ids: torch.Tensor
) -> torch.Tensor:
    losses = []
    for group in torch.unique(group_ids):
        mask = group_ids == group
        if int(mask.sum().item()) >= 3:
            losses.append(core.negative_pearson_loss(output[mask], target[mask]))
    return torch.stack(losses).mean() if losses else output.new_tensor(0.0)


def grouped_residual_mean_square(residual: torch.Tensor, pair_ids: torch.Tensor) -> torch.Tensor:
    residual = residual.reshape(-1)
    if residual.numel() == 0:
        return residual.new_tensor(0.0)
    unique_pairs, inverse = torch.unique(
        pair_ids.reshape(-1).to(residual.device), sorted=False, return_inverse=True
    )
    sums = residual.new_zeros(unique_pairs.numel())
    counts = residual.new_zeros(unique_pairs.numel())
    sums.scatter_add_(0, inverse, residual)
    counts.scatter_add_(0, inverse, torch.ones_like(residual))
    return (sums / counts.clamp_min(1.0)).square().mean()


def worst_cell_loss(per_sample: torch.Tensor, cell_ids: torch.Tensor, fraction: float = 0.25) -> torch.Tensor:
    values = []
    for cell in torch.unique(cell_ids):
        mask = cell_ids == cell
        if bool(torch.any(mask)):
            values.append(torch.mean(per_sample[mask]))
    if not values:
        return per_sample.new_tensor(0.0)
    stacked = torch.stack(values)
    count = max(1, int(math.ceil(float(fraction) * stacked.numel())))
    return torch.topk(stacked, k=count, largest=True).values.mean()


def task_components(
    output: torch.Tensor,
    target: torch.Tensor,
    inputs: torch.Tensor,
    task: str,
    cls_pos_weight: torch.Tensor | None,
    args,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if task == "reg":
        per_sample = (output - target).square().reshape(-1)
        main = per_sample.mean()
        corr = core.negative_pearson_loss(output, target)
        rank = core.universal_rank_loss(output, target, inputs[:, :4], margin=float(args.rank_margin))
        cell_corr = (
            grouped_negative_pearson(output, target, inputs[:, 2].long())
            if float(args.within_cell_corr_weight) > 0.0
            else output.new_tensor(0.0)
        )
    else:
        per_sample = F.binary_cross_entropy_with_logits(
            output.reshape(-1),
            target.reshape(-1),
            pos_weight=cls_pos_weight,
            reduction="none",
        )
        main = per_sample.mean()
        corr = output.new_tensor(0.0)
        rank = output.new_tensor(0.0)
        cell_corr = output.new_tensor(0.0)
    structured_enabled = bool(
        getattr(
            args,
            "stage2_structured_objective_enabled",
            getattr(args, "structured_objective_enabled", True),
        )
    )
    if not structured_enabled:
        zero = output.new_tensor(0.0)
        return main, {
            "main": main,
            "corr": zero,
            "rank": zero,
            "cell_corr": zero,
            "group_dro": zero,
        }
    group_dro = worst_cell_loss(per_sample, inputs[:, 2].long()) if args.group_dro_weight > 0 else output.new_tensor(0.0)
    loss = (
        main
        + (float(args.reg_corr_weight) * corr if task == "reg" else 0.0)
        + (float(args.reg_rank_weight) * rank if task == "reg" else 0.0)
        + (float(args.within_cell_corr_weight) * cell_corr if task == "reg" else 0.0)
        + float(args.group_dro_weight) * group_dro
    )
    return loss, {
        "main": main,
        "corr": corr,
        "rank": rank,
        "cell_corr": cell_corr,
        "group_dro": group_dro,
    }


def masked_main_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    task: str,
    cls_pos_weight: torch.Tensor | None,
) -> torch.Tensor:
    flat_output = output.reshape(-1)
    flat_target = target.reshape(-1)
    weights = mask.reshape(-1).to(dtype=flat_output.dtype)
    if task == "reg":
        per_sample = (flat_output - flat_target).square()
    else:
        per_sample = F.binary_cross_entropy_with_logits(
            flat_output, flat_target, pos_weight=cls_pos_weight, reduction="none"
        )
    return (per_sample * weights).sum() / weights.sum().clamp_min(1.0)


def masked_negative_pearson(
    output: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    score = output.reshape(-1).float()
    truth = target.reshape(-1).float()
    weights = mask.reshape(-1).to(dtype=score.dtype)
    count = weights.sum()
    safe_count = count.clamp_min(1.0)
    centered_score = (score - (score * weights).sum() / safe_count) * weights
    centered_truth = (truth - (truth * weights).sum() / safe_count) * weights
    denom = torch.sqrt((centered_score.square()).sum() + eps) * torch.sqrt(
        (centered_truth.square()).sum() + eps
    )
    loss = 1.0 - (centered_score * centered_truth).sum() / denom
    return torch.where(count >= 3.0, loss, loss.new_zeros(()))


def make_raw_loader(frame: pd.DataFrame, task: str, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        core.JointSynDataset(frame, task),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        pin_memory=torch.cuda.is_available(),
        num_workers=0,
    )


def make_train_loader(
    bundle: evidence.EnvironmentBundle,
    batch_size: int,
    seed: int,
    environment_rates: tuple[float, ...],
    num_workers: int,
) -> DataLoader:
    dataset = EnvironmentDataset(bundle)
    if len(environment_rates) != len(evidence.ENVIRONMENT_NAMES):
        raise ValueError("environment_rates must contain four values")
    if any(rate < 0.0 for rate in environment_rates) or sum(environment_rates) <= 0.0:
        raise ValueError("environment_rates must be non-negative with a positive sum")
    normalized_rates = np.asarray(environment_rates, dtype=np.float64)
    normalized_rates /= normalized_rates.sum()
    counts = np.bincount(bundle.train_environment, minlength=len(environment_rates)).astype(np.float64)
    sample_weights = normalized_rates[bundle.train_environment] / np.maximum(counts[bundle.train_environment], 1.0)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights).double(),
        num_samples=max(int(bundle.report["environment_sizes"]["full"]), int(batch_size)),
        replacement=True,
        generator=generator,
    )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        sampler=sampler,
        pin_memory=torch.cuda.is_available(),
        num_workers=int(num_workers),
        persistent_workers=int(num_workers) > 0,
        prefetch_factor=4 if int(num_workers) > 0 else None,
    )


def make_eval_loader(
    inputs: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        ArrayDataset(inputs, labels),
        batch_size=int(batch_size),
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=int(num_workers),
        persistent_workers=int(num_workers) > 0,
        prefetch_factor=4 if int(num_workers) > 0 else None,
    )


def _cpu_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if not name.startswith("base_model.")
    }


def _device_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
        if not name.startswith("base_model.")
    }


def _load_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    current = model.state_dict()
    current.update(state)
    model.load_state_dict(current, strict=True)


def json_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_shared_file(path: Path, payload: dict, description: str) -> str:
    digest = json_hash(payload)
    expected = {"sha256": digest, "signature": payload}
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current != expected:
            raise RuntimeError(f"EvidSyn {description} changed across runs")
    else:
        path.write_text(json.dumps(expected, indent=2, ensure_ascii=False), encoding="utf-8")
    return digest


def state_key_audit(model: nn.Module, allow_multi_view: bool = False) -> None:
    forbidden = MODEL_FORBIDDEN_IDENTIFIERS if allow_multi_view else SINGLE_HEAD_FORBIDDEN_STATE_FRAGMENTS
    invalid = [
        name
        for name in model.state_dict()
        if any(fragment in name.lower() for fragment in forbidden)
    ]
    if invalid:
        raise RuntimeError(f"forbidden EvidSyn state keys: {invalid[:10]}")


def load_raw_features(args) -> tuple[np.ndarray, np.ndarray]:
    model_dir = shared_model_dir(args)
    drug = pd.read_csv(model_dir / "Drug_use.csv").drop(columns=["id"]).to_numpy(np.float32)
    cell = pd.read_csv(model_dir / "Cell_use.csv").drop(columns=["id"]).to_numpy(np.float32)
    return drug, cell


def mask_response_content(bundle: evidence.EnvironmentBundle) -> evidence.EnvironmentBundle:
    """Remove label-derived values while retaining support availability fields."""
    value_columns = {
        column
        for column in bundle.feature_cols
        if column.startswith("latent_")
        or column.endswith("_mean")
        or column.endswith("_mean_avg")
        or column.endswith("_mean_absdiff")
    }
    positions = [bundle.feature_cols.index(column) + 4 for column in value_columns]
    for array in (
        bundle.train_inputs,
        bundle.train_full_inputs,
        bundle.val_inputs,
        bundle.test_inputs,
    ):
        if positions:
            array[:, positions] = np.float32(0.0)
    availability_columns = {
        column
        for column in bundle.feature_cols
        if column.endswith("_seen")
        or column.endswith("_seen_min")
        or column.endswith("_missing")
        or column.endswith("_missing_min")
        or column.endswith("_log_count")
        or column.endswith("_log_count_min")
    }
    availability_positions = [bundle.feature_cols.index(column) + 4 for column in availability_columns]
    bundle.cache_hash = hashlib.sha256(
        (str(bundle.cache_hash) + "|response_content_removed_v1").encode("ascii")
    ).hexdigest()
    bundle.report = dict(bundle.report)
    bundle.report["response_content_enabled"] = False
    bundle.report["response_value_columns_zeroed"] = sorted(value_columns)
    bundle.report["response_content_audit"] = {
        "max_abs_zeroed_values": float(
            max((np.max(np.abs(bundle.test_inputs[:, positions])) if positions else 0.0), 0.0)
        ),
        "availability_nonzero_count": int(
            np.count_nonzero(bundle.test_inputs[:, availability_positions]) if availability_positions else 0
        ),
        "availability_columns": sorted(availability_columns),
    }
    return bundle


def permute_response_content(
    bundle: evidence.EnvironmentBundle,
    permutation_seed: int,
) -> evidence.EnvironmentBundle:
    """Break sample-to-evidence alignment while preserving content marginals.

    Only label-derived evidence columns are permuted. Raw identifiers, labels,
    availability/count columns, split membership and the model are unchanged.
    The operation is applied independently to train, validation and test arrays
    with deterministic seed offsets, so it is a data-layer negative control.
    """
    content_columns = {
        column
        for column in bundle.feature_cols
        if column.startswith("latent_")
        or column.endswith("_mean")
        or column.endswith("_mean_avg")
        or column.endswith("_mean_absdiff")
    }
    positions = [bundle.feature_cols.index(column) + 4 for column in content_columns]
    if not positions:
        raise RuntimeError("response-content permutation found no content columns")

    arrays = {
        "train": bundle.train_inputs,
        "train_full": bundle.train_full_inputs,
        "val": bundle.val_inputs,
        "test": bundle.test_inputs,
    }
    changed_rows: dict[str, int] = {}
    max_abs_delta: dict[str, float] = {}
    for offset, (name, array) in enumerate(arrays.items()):
        before = array[:, positions].copy()
        rng = np.random.default_rng(int(permutation_seed) + offset * 1000003)
        permutation = rng.permutation(len(array))
        array[:, positions] = array[permutation][:, positions]
        delta = np.max(np.abs(array[:, positions] - before), axis=1)
        changed_rows[name] = int(np.count_nonzero(delta > 0.0))
        max_abs_delta[name] = float(delta.max(initial=0.0))

    bundle.cache_hash = hashlib.sha256(
        (
            str(bundle.cache_hash)
            + f"|response_content_permuted_v1|seed={int(permutation_seed)}"
        ).encode("ascii")
    ).hexdigest()
    bundle.report = dict(bundle.report)
    bundle.report["response_content_mode"] = "permuted"
    bundle.report["response_permutation_seed"] = int(permutation_seed)
    bundle.report["response_permutation_content_columns"] = sorted(content_columns)
    bundle.report["response_permutation_audit"] = {
        "availability_columns_untouched": True,
        "changed_rows": changed_rows,
        "max_abs_delta": max_abs_delta,
        "content_column_count": len(content_columns),
    }
    return bundle


def train_base(
    task: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    args,
    cache_dir: Path,
    training_signature: dict,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache_dir / "base_best.pth"
    history_path = cache_dir / "base_history.csv"
    if checkpoint_path.exists() and history_path.exists() and not args.rebuild_base:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if checkpoint.get("training_signature") != training_signature:
            raise RuntimeError(f"cached EvidSyn base training signature mismatch: {checkpoint_path}")
        return {
            "checkpoint": str(checkpoint_path),
            "history": str(history_path),
            "best_epoch": int(checkpoint["epoch"]),
            "best_score": float(checkpoint["best_score"]),
            "reused": True,
            "training_signature": training_signature,
        }

    device = core.resolve_device(args.gpu)
    cfg = core.load_model_config(
        args.gpu, args.base_batch_size, args.base_epochs
    )
    model = core.build_shared_base(
        shared_model_dir(args), cfg, pair_fusion=str(getattr(args, "pair_fusion", "deepset"))
    ).to(device)
    train_loader = make_raw_loader(train, task, args.base_batch_size, True)
    val_loader = make_raw_loader(val, task, args.base_batch_size, False)
    cls_weight = positive_weight(train, device, args.cls_weighted_bce) if task == "cls" else None
    optimizer = optim.AdamW(model.parameters(), lr=float(args.base_lr), weight_decay=float(args.weight_decay))
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, int(args.base_epochs) + 1):
        model.train()
        totals = {"loss": 0.0, "main": 0.0, "corr": 0.0, "rank": 0.0}
        batches = 0
        for inputs, labels in train_loader:
            target = normalized_target(labels, task, device)
            triplets = inputs[:, :4].long()
            optimizer.zero_grad()
            output = model(triplets).float()
            if task == "reg":
                main = F.mse_loss(output, target)
                corr = core.negative_pearson_loss(output, target)
                rank = core.universal_rank_loss(output, target, triplets.to(device), margin=float(args.rank_margin))
                if not bool(
                    getattr(
                        args,
                        "stage1_structured_objective_enabled",
                        getattr(args, "structured_objective_enabled", True),
                    )
                ):
                    corr = output.new_tensor(0.0)
                    rank = output.new_tensor(0.0)
                loss = main + float(args.reg_corr_weight) * corr + float(args.reg_rank_weight) * rank
            else:
                main = F.binary_cross_entropy_with_logits(output, target, pos_weight=cls_weight)
                corr = output.new_tensor(0.0)
                rank = output.new_tensor(0.0)
                loss = main
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
            totals["loss"] += float(loss.item())
            totals["main"] += float(main.item())
            totals["corr"] += float(corr.item())
            totals["rank"] += float(rank.item())
            batches += 1

        val_predictions = predict_base(model, val_loader, task, device)
        metrics = calculate_metrics(task, val_predictions)
        score = selection_score(task, metrics)
        row = {"epoch": epoch, **{f"train_{key}": value / max(1, batches) for key, value in totals.items()}}
        row.update({f"val_{key}": value for key, value in metrics.items()})
        row["select"] = score
        history.append(row)
        if score > best_score + float(args.min_delta):
            best_score = float(score)
            best_epoch = int(epoch)
            stale = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_score": best_score,
                    "model": model.state_dict(),
                    "config": cfg,
                    "encoder_class": model.__class__.__name__,
                    "training_signature": training_signature,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        if epoch == 1 or epoch % int(args.log_every) == 0:
            print(f"[EvidSyn][base][{task}] epoch={epoch} score={score:.6f} best={best_score:.6f}", flush=True)
        if stale >= int(args.patience):
            break
    pd.DataFrame(history).to_csv(history_path, index=False)
    del model
    torch.cuda.empty_cache()
    return {
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "reused": False,
        "training_signature": training_signature,
    }


def frozen_parent_base_report(args, task: str, checkpoint_path: Path) -> dict:
    """Validate a Full parent Stage-1 checkpoint without touching its cache."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"frozen parent base checkpoint missing: {checkpoint_path}")
    if str(getattr(args, "pair_fusion", "deepset")) != "deepset":
        raise RuntimeError("frozen parent base requires pair_fusion=deepset")
    if not bool(getattr(args, "stage1_structured_objective_enabled", True)):
        raise RuntimeError("frozen parent base requires Stage-1 structured objective enabled")
    if not bool(args.cls_weighted_bce):
        raise RuntimeError("frozen parent base requires weighted BCE")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected = base_training_signature(args, task)
    actual = checkpoint.get("training_signature")
    if actual != expected:
        raise RuntimeError(
            f"frozen parent base signature mismatch: {checkpoint_path}\n"
            f"expected={expected}\nactual={actual}"
        )
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise RuntimeError(f"frozen parent checkpoint has no model state: {checkpoint_path}")
    return {
        "checkpoint": str(checkpoint_path),
        "history": str(checkpoint_path.with_name("base_history.csv")),
        "best_epoch": int(checkpoint.get("epoch", 0)),
        "best_score": float(checkpoint.get("best_score", float("nan"))),
        "reused": True,
        "source": "frozen_parent_read_only",
        "training_signature": actual,
        "state_numel": int(sum(value.numel() for value in state.values())),
    }


def load_base(args, checkpoint_path: Path) -> nn.Module:
    device = core.resolve_device(args.gpu)
    cfg = core.load_model_config(
        args.gpu, args.base_batch_size, args.base_epochs
    )
    model = core.build_shared_base(
        shared_model_dir(args), cfg, pair_fusion=str(getattr(args, "pair_fusion", "deepset"))
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def base_training_signature(args, task: str) -> dict:
    stage1_enabled = bool(
        getattr(
            args,
            "stage1_structured_objective_enabled",
            getattr(args, "structured_objective_enabled", True),
        )
    )
    # Full and ablated Stage 1 objectives use distinct checkpoint identifiers.
    signature = {
        "version": "g32-base-v2" if stage1_enabled else "g33-base-v3-stage1-ablation",
        "task": task,
        "pair_fusion": str(getattr(args, "pair_fusion", "deepset")),
        "batch_size": int(args.base_batch_size),
        "epochs": int(args.base_epochs),
        "patience": int(args.patience),
        "min_delta": float(args.min_delta),
        "learning_rate": float(args.base_lr),
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "reg_corr_weight": float(args.reg_corr_weight),
        "reg_rank_weight": float(args.reg_rank_weight),
        "rank_margin": float(args.rank_margin),
        "cls_weighted_bce": bool(args.cls_weighted_bce),
        "seed": int(args.seed),
    }
    if not stage1_enabled:
        signature["stage1_structured_objective_enabled"] = False
    return signature


def build_fusion_model(
    args,
    base_checkpoint: Path,
    feature_cols: list[str],
) -> SingleHeadFusionModel | EvidSyn:
    base_model = load_base(args, base_checkpoint)
    drug, cell = load_raw_features(args)
    common = {
        "base_model": base_model,
        "feature_cols": feature_cols,
        "drug_fingerprint": drug,
        "cell_expression": cell,
        "token_dim": args.token_dim,
        "transformer_depth": args.transformer_depth,
        "transformer_heads": args.transformer_heads,
        "cross_layers": args.cross_layers,
        "low_rank": args.low_rank,
        "tabm_members": args.tabm_members,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "intrinsic_input_dropout": args.intrinsic_input_dropout,
    }
    if args.model_variant == SUPPORT_CONDITIONED_VARIANT:
        model = EvidSyn(
            **common,
            anchor_dropout=args.anchor_dropout,
            rich_bound=args.rich_bound,
            anchor_bound=args.anchor_bound,
            inductive_bound=args.inductive_bound,
            rank_bound=args.rank_bound,
            router_epsilon=args.router_epsilon,
            router_rank_floor=args.router_rank_floor,
            pair_cold_rich_score=args.pair_cold_rich_score,
            pair_cold_inductive_score=args.pair_cold_inductive_score,
            pair_cold_rank_bonus=args.pair_cold_rank_bonus,
            anchor_isolated=args.anchor_isolated,
            train_pair_cold_inductive=args.train_pair_cold_inductive,
            availability_routing=bool(getattr(args, "availability_routing_enabled", True)),
            high_order_enabled=bool(getattr(args, "high_order_enabled", True)),
        )
        state_key_audit(model, allow_multi_view=True)
    else:
        model = SingleHeadFusionModel(
            **common,
            residual_bound=args.residual_bound,
            residual_scale=args.residual_scale,
            rho_max=args.rho_max,
            residual_variant=args.residual_variant,
            source_priority=args.source_priority,
            source_reliability=args.source_reliability,
            reliability_delta_bound=args.reliability_delta_bound,
        )
        state_key_audit(model)
    return model


def collect_diagnostics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    residual = []
    if isinstance(model, EvidSyn):
        weights = []
        views = []
        model.eval()
        with torch.no_grad():
            for inputs, _ in loader:
                model(inputs.to(device).float())
                weights.append(model._last_router_weight.detach().cpu().numpy())
                views.append(model._last_view_outputs.detach().cpu().numpy())
                residual.append(model._last_residual.detach().cpu().numpy())
        weight_array = np.concatenate(weights, axis=0)
        view_array = np.concatenate(views, axis=0)
        residual_array = np.concatenate(residual, axis=0)
        return {
            "residual_mean": float(np.mean(residual_array)),
            "residual_std": float(np.std(residual_array)),
            "router_weight_mean": {
                name: float(weight_array[:, index].mean())
                for index, name in enumerate(model.VIEW_NAMES)
            },
            "router_weight_std": {
                name: float(weight_array[:, index].std())
                for index, name in enumerate(model.VIEW_NAMES)
            },
            "view_output_mean": {
                name: float(view_array[:, index].mean())
                for index, name in enumerate(model.VIEW_NAMES)
            },
            "view_output_std": {
                name: float(view_array[:, index].std())
                for index, name in enumerate(model.VIEW_NAMES)
            },
        }

    rho = []
    weights = []
    model.eval()
    with torch.no_grad():
        for inputs, _ in loader:
            model(inputs.to(device).float())
            rho.append(model._last_rho.detach().cpu().numpy())
            weights.append(model._last_source_weights.detach().cpu().numpy())
            residual.append(model._last_residual.detach().cpu().numpy())
    rho_array = np.concatenate(rho, axis=0)
    weight_array = np.concatenate(weights, axis=0)
    residual_array = np.concatenate(residual, axis=0)
    return {
        "rho_mean": float(np.mean(rho_array)),
        "rho_std": float(np.std(rho_array)),
        "residual_mean": float(np.mean(residual_array)),
        "residual_std": float(np.std(residual_array)),
        "source_weight_mean": {
            name: float(weight_array[:, index].mean())
            for index, name in enumerate(model.SOURCE_NAMES)
        },
    }


def collect_view_predictions(
    model: EvidSyn,
    loader: DataLoader,
    task: str,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    rows = []
    model.eval()
    with torch.no_grad():
        for inputs, labels in loader:
            model(inputs.to(device).float())
            outputs = model._last_view_outputs.detach().cpu()
            frame = pd.DataFrame({"true": labels.numpy().reshape(-1)})
            for index, name in enumerate(model.VIEW_NAMES):
                values = outputs[:, index].numpy().astype(float)
                if task == "reg":
                    frame[f"{name}_pred"] = values * float(LABEL_SCALE[task])
                else:
                    probability = torch.sigmoid(outputs[:, index]).numpy().astype(float)
                    frame[f"{name}_logit"] = values
                    frame[f"{name}_prob"] = probability
            rows.append(frame)
    predictions = pd.concat(rows, ignore_index=True)
    metrics = {}
    for name in model.VIEW_NAMES:
        if task == "reg":
            view_frame = pd.DataFrame(
                {"true": predictions["true"], "pred": predictions[f"{name}_pred"]}
            )
        else:
            probability = predictions[f"{name}_prob"].to_numpy(float)
            view_frame = pd.DataFrame(
                {
                    "true": predictions["true"].astype(int),
                    "pred": (probability >= 0.5).astype(int),
                    "prob": probability,
                }
            )
        metrics[name] = calculate_metrics(task, view_frame)
    return predictions, metrics


def train_stage2(
    task: str,
    train: pd.DataFrame,
    bundle: evidence.EnvironmentBundle,
    args,
    output_dir: Path,
    base_report: dict,
    run_root: Path,
) -> dict:
    device = core.resolve_device(args.gpu)
    model = build_fusion_model(args, Path(base_report["checkpoint"]), bundle.feature_cols).to(device)
    architecture_signature = dict(model.architecture_signature)
    architecture_signature["trainable_parameter_count"] = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    architecture_sha = verify_shared_file(
        run_root / "architecture_signature.json",
        architecture_signature,
        "architecture signature",
    )
    config_signature = {
        "candidate": args.candidate,
        "p2a_ablation": str(getattr(args, "p2a_ablation", "FULL")),
        "p2b_ablation": str(getattr(args, "p2b_ablation", "FULL")),
        "p2c_condition": str(getattr(args, "p2c_condition", "NONE")),
        "pair_fusion": str(getattr(args, "pair_fusion", "deepset")),
        "response_content_enabled": bool(getattr(args, "response_content_enabled", True)),
        "response_evidence_mode": str(
            getattr(args, "response_evidence_mode", "matched")
        ),
        "response_permutation_seed": int(
            getattr(args, "response_permutation_seed", 0)
        ),
        "availability_routing_enabled": bool(getattr(args, "availability_routing_enabled", True)),
        "high_order_enabled": bool(getattr(args, "high_order_enabled", True)),
        "structured_objective_enabled": bool(getattr(args, "structured_objective_enabled", True)),
        "stage1_structured_objective_enabled": bool(
            getattr(args, "stage1_structured_objective_enabled", True)
        ),
        "stage2_structured_objective_enabled": bool(
            getattr(args, "stage2_structured_objective_enabled", True)
        ),
        "model_variant": args.model_variant,
        "token_dim": args.token_dim,
        "transformer_depth": args.transformer_depth,
        "transformer_heads": args.transformer_heads,
        "cross_layers": args.cross_layers,
        "low_rank": args.low_rank,
        "tabm_members": args.tabm_members,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "residual_bound": args.residual_bound,
        "residual_scale": args.residual_scale,
        "rho_max": args.rho_max,
        "residual_variant": args.residual_variant,
        "source_priority": list(args.source_priority),
        "source_reliability": list(args.source_reliability),
        "reliability_delta_bound": args.reliability_delta_bound,
        "intrinsic_input_dropout": args.intrinsic_input_dropout,
        "anchor_dropout": args.anchor_dropout,
        "rich_bound": args.rich_bound,
        "anchor_bound": args.anchor_bound,
        "inductive_bound": args.inductive_bound,
        "rank_bound": args.rank_bound,
        "router_epsilon": args.router_epsilon,
        "router_rank_floor": args.router_rank_floor,
        "pair_cold_rich_score": args.pair_cold_rich_score,
        "pair_cold_inductive_score": args.pair_cold_inductive_score,
        "pair_cold_rank_bonus": args.pair_cold_rank_bonus,
        "anchor_isolated": args.anchor_isolated,
        "train_pair_cold_inductive": args.train_pair_cold_inductive,
        "rich_aux_weight": args.rich_aux_weight,
        "anchor_aux_weight": args.anchor_aux_weight,
        "inductive_aux_weight": args.inductive_aux_weight,
        "rank_aux_weight": args.rank_aux_weight,
        "anchor_corr_weight": args.anchor_corr_weight,
        "reg_corr_weight": args.reg_corr_weight,
        "reg_rank_weight": args.reg_rank_weight,
        "within_cell_corr_weight": args.within_cell_corr_weight,
        "reg_consistency_weight": args.reg_consistency_weight,
        "cls_consistency_weight": args.cls_consistency_weight,
        "residual_l2_weight": args.residual_l2_weight,
        "residual_mean_weight": args.residual_mean_weight,
        "group_dro_weight": args.group_dro_weight,
        "cls_weighted_bce": args.cls_weighted_bce,
        "environment_rates": list(args.environment_rates),
        "base_batch_size": args.base_batch_size,
        "stage2_batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "base_lr": args.base_lr,
        "stage2_lr": args.stage2_lr,
        "weight_decay": args.weight_decay,
        "base_frozen_stage2": True,
    }
    config_sha = verify_shared_file(
        run_root / "config_signature.json",
        config_signature,
        "shared configuration",
    )
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    train_loader = make_train_loader(
        bundle, args.batch_size, args.seed, args.environment_rates, args.num_workers
    )
    val_loader = make_eval_loader(
        bundle.val_inputs, bundle.val_labels, args.batch_size, args.num_workers
    )
    test_loader = make_eval_loader(
        bundle.test_inputs, bundle.test_labels, args.batch_size, args.num_workers
    )
    cls_weight = positive_weight(train, device, args.cls_weighted_bce) if task == "cls" else None
    optimizer = optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(args.stage2_lr),
        weight_decay=float(args.weight_decay),
    )
    consistency_weight = (
        float(args.reg_consistency_weight) if task == "reg" else float(args.cls_consistency_weight)
    )
    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        totals = {
            "loss": 0.0,
            "main": 0.0,
            "corr": 0.0,
            "rank": 0.0,
            "cell_corr": 0.0,
            "group_dro": 0.0,
            "consistency": 0.0,
            "residual_l2": 0.0,
            "residual_mean_sq": 0.0,
            "pair_residual_mean_sq": 0.0,
            "rich_aux": 0.0,
            "anchor_aux": 0.0,
            "inductive_aux": 0.0,
            "rank_aux": 0.0,
            "anchor_corr": 0.0,
        }
        totals = {name: torch.zeros((), device=device) for name in totals}
        batches = 0
        environment_count = torch.zeros(
            len(evidence.ENVIRONMENT_NAMES), dtype=torch.long, device=device
        )
        for selected_inputs, full_inputs, labels, environment_ids in train_loader:
            selected_inputs = selected_inputs.to(device, non_blocking=True).float()
            full_inputs = full_inputs.to(device, non_blocking=True).float()
            target = normalized_target(labels, task, device)
            environment_device = environment_ids.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(selected_inputs).float()
            task_loss, parts = task_components(output, target, selected_inputs, task, cls_weight, args)
            regularization = model.regularization_losses()
            if isinstance(model, EvidSyn):
                full_mask = environment_device == 0
                pair_mask = environment_device == 1
                cell_mask = environment_device == 2
                drug_mask = environment_device == 3
                view_outputs = model._last_view_outputs
                rich_aux = masked_main_loss(
                    view_outputs[:, 0], target, full_mask, task, cls_weight
                )
                anchor_aux = masked_main_loss(
                    view_outputs[:, 1], target, cell_mask, task, cls_weight
                )
                inductive_aux = masked_main_loss(
                    view_outputs[:, 2], target, pair_mask | drug_mask, task, cls_weight
                )
                rank_aux = masked_main_loss(
                    view_outputs[:, 3], target, torch.ones_like(full_mask), task, cls_weight
                )
                anchor_corr = (
                    masked_negative_pearson(
                        view_outputs[:, 1:2], target, cell_mask
                    )
                    if task == "reg"
                    else output.new_tensor(0.0)
                )
                pair_residual_mean = grouped_residual_mean_square(
                    model._last_anchor_residual.reshape(-1)[cell_mask],
                    selected_inputs[:, 3].long()[cell_mask],
                )
                consistency = output.new_tensor(0.0)
                if bool(
                    getattr(
                        args,
                        "stage2_structured_objective_enabled",
                        getattr(args, "structured_objective_enabled", True),
                    )
                ):
                    loss = (
                        task_loss
                        + float(args.rich_aux_weight) * rich_aux
                        + float(args.anchor_aux_weight) * anchor_aux
                        + float(args.inductive_aux_weight) * inductive_aux
                        + float(args.rank_aux_weight) * rank_aux
                        + (float(args.anchor_corr_weight) * anchor_corr if task == "reg" else 0.0)
                        + float(args.residual_l2_weight) * regularization["residual_l2"]
                        + float(args.residual_mean_weight) * regularization["residual_mean_sq"]
                        + float(args.residual_mean_weight) * pair_residual_mean
                    )
                else:
                    loss = task_loss
            else:
                selected_residual = model._last_residual
                full_output = model(full_inputs).float()
                held_mask = environment_device != 0
                consistency = (
                    F.mse_loss(output[held_mask], full_output[held_mask])
                    if bool(torch.any(held_mask))
                    else output.new_tensor(0.0)
                )
                pair_residual_mean = grouped_residual_mean_square(
                    selected_residual.reshape(-1), selected_inputs[:, 3].long()
                )
                rich_aux = anchor_aux = inductive_aux = rank_aux = anchor_corr = output.new_tensor(0.0)
                loss = (
                    task_loss
                    + consistency_weight * consistency
                    + float(args.residual_l2_weight) * regularization["residual_l2"]
                    + float(args.residual_mean_weight) * regularization["residual_mean_sq"]
                    + float(args.residual_mean_weight) * pair_residual_mean
                ) if bool(
                    getattr(
                        args,
                        "stage2_structured_objective_enabled",
                        getattr(args, "structured_objective_enabled", True),
                    )
                ) else task_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                float(args.grad_clip),
            )
            optimizer.step()
            with torch.no_grad():
                totals["loss"].add_(loss.detach())
                for name, value in parts.items():
                    totals[name].add_(value.detach())
                totals["consistency"].add_(consistency.detach())
                totals["residual_l2"].add_(regularization["residual_l2"].detach())
                totals["residual_mean_sq"].add_(regularization["residual_mean_sq"].detach())
                totals["pair_residual_mean_sq"].add_(pair_residual_mean.detach())
                totals["rich_aux"].add_(rich_aux.detach())
                totals["anchor_aux"].add_(anchor_aux.detach())
                totals["inductive_aux"].add_(inductive_aux.detach())
                totals["rank_aux"].add_(rank_aux.detach())
                totals["anchor_corr"].add_(anchor_corr.detach())
                environment_count.add_(
                    torch.bincount(
                        environment_device,
                        minlength=len(evidence.ENVIRONMENT_NAMES),
                    )
                )
            batches += 1

        val_predictions = predict_scalar(model, val_loader, task, device)
        metrics = calculate_metrics(task, val_predictions)
        score = selection_score(task, metrics)
        total_values = torch.stack(tuple(totals.values())).cpu().tolist()
        row = {
            "epoch": epoch,
            **{
                f"train_{key}": float(value) / max(1, batches)
                for key, value in zip(totals, total_values)
            },
        }
        environment_values = environment_count.cpu().tolist()
        row.update(
            {
                f"train_environment_{name}": int(environment_values[index])
                for index, name in enumerate(evidence.ENVIRONMENT_NAMES)
            }
        )
        row.update({f"val_{key}": value for key, value in metrics.items()})
        row["select"] = score
        history.append(row)
        if score > best_score + float(args.min_delta):
            best_score = float(score)
            best_epoch = int(epoch)
            best_state = _device_trainable_state(model)
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % int(args.log_every) == 0:
            print(f"[EvidSyn][fusion][{task}] epoch={epoch} score={score:.6f} best={best_score:.6f}", flush=True)
        if stale >= int(args.patience):
            break

    if best_state is None:
        raise RuntimeError("EvidSyn Stage 2 did not produce a checkpoint")
    _load_trainable_state(model, best_state)
    best_state_cpu = {name: tensor.cpu() for name, tensor in best_state.items()}
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    checkpoint_path = output_dir / "best.pth"
    torch.save(
        {
            "epoch": best_epoch,
            "best_score": best_score,
            "model": best_state_cpu,
            "base_checkpoint": base_report["checkpoint"],
            "architecture_sha256": architecture_sha,
            "config_sha256": config_sha,
        },
        checkpoint_path,
    )
    test_predictions = predict_scalar(model, test_loader, task, device)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    test_metrics = calculate_metrics(task, test_predictions)
    diagnostics = collect_diagnostics(model, test_loader, device)
    view_metrics = None
    if isinstance(model, EvidSyn):
        view_predictions, view_metrics = collect_view_predictions(model, test_loader, task, device)
        view_predictions.to_csv(output_dir / "view_diagnostics.csv", index=False)
        diagnostics["view_metrics"] = view_metrics
    del model
    torch.cuda.empty_cache()
    return {
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "test_metrics": test_metrics,
        "diagnostics": diagnostics,
        "view_metrics": view_metrics,
        "architecture_sha256": architecture_sha,
        "config_sha256": config_sha,
        "checkpoint": str(checkpoint_path),
    }


def run_one(task: str, protocol: str, args, output_dir: Path, make_split) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "result_summary.json"
    if summary_path.exists() and not args.rebuild:
        print(f"[EvidSyn] reuse complete result {task}/{protocol}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print(f"[EvidSyn] start {task}/{protocol} repeat={args.repeat} fold={args.fold}", flush=True)
    core.setup_seed(args.seed)
    raw = read_raw(args, task)
    train, val, test, split_info = make_split(raw, protocol, args.repeat, args.fold)
    split_sha = evidence.split_hash(train, val, test, task)
    split_audit = {
        "split_sha256": split_sha,
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
    }

    base_signature = base_training_signature(args, task)
    base_signature_sha = json_hash(base_signature)
    base_dir = args.base_cache / "base_v2" / task / split_sha / base_signature_sha[:16]
    frozen_base = getattr(args, "frozen_base_checkpoint", None)
    if frozen_base:
        base_report = frozen_parent_base_report(args, task, Path(frozen_base))
    else:
        base_report = train_base(task, train, val, args, base_dir, base_signature)
        base_report["source"] = "trained_p2b_or_local_cache"
        base_report["state_numel"] = int(
            sum(value.numel() for value in torch.load(
                base_report["checkpoint"], map_location="cpu", weights_only=False
            )["model"].values())
        )
    evidence_cache = getattr(args, "evidence_cache", None)
    evidence_cache = Path(evidence_cache) if evidence_cache else args.base_cache / "evidence"
    bundle = evidence.build_environment_bundle(
        train,
        val,
        test,
        task,
        evidence_cache / task,
        args.latent_dim,
        args.latent_epochs,
        args.latent_lr,
        args.latent_weight_decay,
        args.latent_oof_folds,
        args.seed,
        rebuild=args.rebuild_evidence,
        readonly_cache=bool(getattr(args, "evidence_readonly", False)),
    )
    response_mode = str(getattr(args, "response_evidence_mode", "matched"))
    if response_mode == "permuted":
        if not bool(getattr(args, "response_content_enabled", True)):
            raise RuntimeError("permuted response evidence requires response_content_enabled=True")
        bundle = permute_response_content(
            bundle, int(getattr(args, "response_permutation_seed", 0))
        )
    elif response_mode != "matched":
        raise RuntimeError(f"unknown response_evidence_mode: {response_mode}")
    if not bool(getattr(args, "response_content_enabled", True)):
        bundle = mask_response_content(bundle)
    # Evidence construction may train or load latent teachers. Decouple that
    # cache-dependent RNG history from the Stage-2 initialization.
    core.setup_seed(args.seed)
    (output_dir / "split_audit.json").write_text(
        json.dumps(split_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    environment_report = dict(bundle.report)
    environment_report["sampling_rates_effective"] = list(args.environment_rates)
    (output_dir / "environment_report.json").write_text(
        json.dumps(environment_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    stage2 = train_stage2(task, train, bundle, args, output_dir, base_report, output_dir)
    summary = {
        "method": "EvidSyn",
        "dataset": args.dataset,
        "condition": args.condition,
        "candidate": args.candidate,
        "p2a_ablation": str(getattr(args, "p2a_ablation", "FULL")),
        "p2b_ablation": str(getattr(args, "p2b_ablation", "FULL")),
        "p2c_condition": str(getattr(args, "p2c_condition", "NONE")),
        "response_evidence_mode": str(getattr(args, "response_evidence_mode", "matched")),
        "response_permutation_seed": int(
            getattr(args, "response_permutation_seed", 0)
        ),
        "task": task,
        "protocol": protocol,
        "repeat": int(args.repeat),
        "fold": int(args.fold),
        "best_epoch": stage2["best_epoch"],
        "best_validation_score": stage2["best_validation_score"],
        "test_metrics": stage2["test_metrics"],
        "diagnostics": stage2["diagnostics"],
        "architecture_sha256": stage2["architecture_sha256"],
        "config_sha256": stage2["config_sha256"],
        "split_sha256": split_sha,
        "environment_sha256": bundle.cache_hash,
        "base_stage": base_report,
        "feature_cols": bundle.feature_cols,
        "split_info": split_info,
        "split_audit": split_audit,
        "run_dir": str(output_dir),
        "checkpoint": stage2["checkpoint"],
        "policy": (
            "Same four scalar views and fixed train-only availability router for every task/protocol; all views execute on every forward."
            if args.model_variant == SUPPORT_CONDITIONED_VARIANT
            else "Same multi-view body and single scalar head for every task/protocol; protocol is split/report metadata only."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EvidSyn] done {task}/{protocol}: {stage2['test_metrics']}", flush=True)
    return summary
