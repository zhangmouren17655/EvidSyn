#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import latent_evidence as latent_backend


INPUT_COLUMNS = ["drug_row", "drug_col", "DepMap_ID", "drug_pair"]
ENVIRONMENT_NAMES = ("full", "pair_held", "cell_held", "drug_held")
ENVIRONMENT_RATES = (0.55, 0.15, 0.15, 0.15)
EVIDENCE_VERSION = "g33-evidence-v2"

EMPIRICAL_COLUMNS = [
    "emp_global_mean",
    "emp_global_log_count",
    "emp_global_seen",
    "emp_global_missing",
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


@dataclass
class EnvironmentBundle:
    train_inputs: np.ndarray
    train_full_inputs: np.ndarray
    train_labels: np.ndarray
    train_environment: np.ndarray
    train_weights: np.ndarray
    val_inputs: np.ndarray
    val_labels: np.ndarray
    test_inputs: np.ndarray
    test_labels: np.ndarray
    feature_cols: list[str]
    cache_hash: str
    report: dict


def task_spec(task: str) -> tuple[str, float]:
    if task == "reg":
        return "synergy_loewe", 20.0
    if task == "cls":
        return "label", 1.0
    raise ValueError(f"unsupported task: {task}")


def frame_hash(frame: pd.DataFrame, task: str) -> str:
    label_col, _ = task_spec(task)
    columns = INPUT_COLUMNS + [label_col]
    values = pd.util.hash_pandas_object(frame[columns], index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def split_hash(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, task: str) -> str:
    payload = "|".join((frame_hash(train, task), frame_hash(val, task), frame_hash(test, task)))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _build_stats(frame: pd.DataFrame, label_col: str, key_fn) -> tuple[dict, dict]:
    sums: dict = {}
    counts: dict = {}
    for row in frame.itertuples(index=False):
        value = float(getattr(row, label_col))
        for key in key_fn(row):
            sums[key] = float(sums.get(key, 0.0)) + value
            counts[key] = int(counts.get(key, 0)) + 1
    return sums, counts


def _safe_logit(rate: float | np.ndarray) -> float | np.ndarray:
    clipped = np.clip(rate, 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


def _global_value(total: float, count: int, task: str) -> float:
    if count <= 0:
        return 0.0
    if task == "reg":
        return float(total / count / 20.0)
    return float(_safe_logit((total + 0.5) / (count + 1.0)))


def _group_value(total: float, count: int, global_raw: float, global_output: float, task: str) -> float:
    if count <= 0:
        return float(global_output)
    if task == "reg":
        return float((total + global_raw) / (count + 1.0) / 20.0)
    return float(_safe_logit((total + 0.5) / (count + 1.0)))


def _lookup(
    query: pd.DataFrame,
    label_col: str,
    sums: dict,
    counts: dict,
    keys: list,
    global_raw: np.ndarray,
    global_output: np.ndarray,
    task: str,
    leave_one_out: bool,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.empty(len(query), dtype=np.float32)
    available = np.empty(len(query), dtype=np.float32)
    labels = query[label_col].to_numpy(dtype=float) if leave_one_out else None
    for index, key in enumerate(keys):
        total = float(sums.get(key, 0.0))
        count = int(counts.get(key, 0))
        if leave_one_out and count > 0:
            total -= float(labels[index])
            count -= 1
        values[index] = np.float32(
            _group_value(
                total,
                count,
                float(global_raw[index]),
                float(global_output[index]),
                task,
            )
        )
        available[index] = np.float32(max(count, 0))
    return values, available


def attach_support_evidence(
    support: pd.DataFrame,
    query: pd.DataFrame,
    task: str,
    leave_one_out: bool = False,
) -> pd.DataFrame:
    """Build query features from support labels only.

    ``leave_one_out`` is valid only when support and query contain the same rows
    in the same order. Group-held environments always pass ``False``.
    """
    label_col, _ = task_spec(task)
    if leave_one_out and len(support) != len(query):
        raise ValueError("leave-one-out evidence requires aligned support/query rows")
    global_total = float(support[label_col].astype(float).sum())
    global_count = int(len(support))
    global_raw = global_total / max(global_count, 1)
    global_output = _global_value(global_total, global_count, task)

    drug_sums, drug_counts = _build_stats(
        support, label_col, lambda row: [int(row.drug_row), int(row.drug_col)]
    )
    drug_cell_sums, drug_cell_counts = _build_stats(
        support,
        label_col,
        lambda row: [
            (int(row.drug_row), int(row.DepMap_ID)),
            (int(row.drug_col), int(row.DepMap_ID)),
        ],
    )
    cell_sums, cell_counts = _build_stats(support, label_col, lambda row: [int(row.DepMap_ID)])
    pair_sums, pair_counts = _build_stats(support, label_col, lambda row: [int(row.drug_pair)])

    out = query.copy()
    own = out[label_col].to_numpy(dtype=float) if leave_one_out else None
    global_values = np.empty(len(out), dtype=np.float32)
    global_raw_values = np.empty(len(out), dtype=np.float64)
    global_counts = np.empty(len(out), dtype=np.float32)
    for index in range(len(out)):
        total = global_total - (float(own[index]) if leave_one_out else 0.0)
        count = global_count - (1 if leave_one_out else 0)
        global_raw_values[index] = total / count if count > 0 else 0.0
        global_values[index] = np.float32(_global_value(total, count, task))
        global_counts[index] = np.float32(max(count, 0))

    drug_a, drug_a_count = _lookup(
        out,
        label_col,
        drug_sums,
        drug_counts,
        out["drug_row"].astype(int).tolist(),
        global_raw_values,
        global_values,
        task,
        leave_one_out,
    )
    drug_b, drug_b_count = _lookup(
        out,
        label_col,
        drug_sums,
        drug_counts,
        out["drug_col"].astype(int).tolist(),
        global_raw_values,
        global_values,
        task,
        leave_one_out,
    )
    keys_a = list(zip(out["drug_row"].astype(int), out["DepMap_ID"].astype(int)))
    keys_b = list(zip(out["drug_col"].astype(int), out["DepMap_ID"].astype(int)))
    dc_a, dc_a_count = _lookup(
        out,
        label_col,
        drug_cell_sums,
        drug_cell_counts,
        keys_a,
        global_raw_values,
        global_values,
        task,
        leave_one_out,
    )
    dc_b, dc_b_count = _lookup(
        out,
        label_col,
        drug_cell_sums,
        drug_cell_counts,
        keys_b,
        global_raw_values,
        global_values,
        task,
        leave_one_out,
    )
    cell_mean, cell_count = _lookup(
        out,
        label_col,
        cell_sums,
        cell_counts,
        out["DepMap_ID"].astype(int).tolist(),
        global_raw_values,
        global_values,
        task,
        leave_one_out,
    )
    pair_mean, pair_count = _lookup(
        out,
        label_col,
        pair_sums,
        pair_counts,
        out["drug_pair"].astype(int).tolist(),
        global_raw_values,
        global_values,
        task,
        leave_one_out,
    )

    drug_min_count = np.minimum(drug_a_count, drug_b_count)
    dc_min_count = np.minimum(dc_a_count, dc_b_count)
    out["emp_global_mean"] = global_values
    out["emp_global_log_count"] = np.log1p(global_counts).astype(np.float32)
    out["emp_global_seen"] = (global_counts > 0).astype(np.float32)
    out["emp_global_missing"] = (global_counts <= 0).astype(np.float32)
    out["emp_drug_mean_avg"] = (0.5 * (drug_a + drug_b)).astype(np.float32)
    out["emp_drug_mean_absdiff"] = np.abs(drug_a - drug_b).astype(np.float32)
    out["emp_drug_log_count_min"] = np.log1p(drug_min_count).astype(np.float32)
    out["emp_drug_seen_min"] = (drug_min_count > 0).astype(np.float32)
    out["emp_drug_missing_min"] = (drug_min_count <= 0).astype(np.float32)
    out["emp_drug_cell_mean_avg"] = (0.5 * (dc_a + dc_b)).astype(np.float32)
    out["emp_drug_cell_mean_absdiff"] = np.abs(dc_a - dc_b).astype(np.float32)
    out["emp_drug_cell_log_count_min"] = np.log1p(dc_min_count).astype(np.float32)
    out["emp_drug_cell_seen_min"] = (dc_min_count > 0).astype(np.float32)
    out["emp_drug_cell_missing_min"] = (dc_min_count <= 0).astype(np.float32)
    out["emp_cell_mean"] = cell_mean.astype(np.float32)
    out["emp_cell_log_count"] = np.log1p(cell_count).astype(np.float32)
    out["emp_cell_seen"] = (cell_count > 0).astype(np.float32)
    out["emp_cell_missing"] = (cell_count <= 0).astype(np.float32)
    out["emp_pair_mean"] = pair_mean.astype(np.float32)
    out["emp_pair_log_count"] = np.log1p(pair_count).astype(np.float32)
    out["emp_pair_seen"] = (pair_count > 0).astype(np.float32)
    out["emp_pair_missing"] = (pair_count <= 0).astype(np.float32)
    return out


def _group_assignments(values: pd.Series, folds: int, seed: int) -> dict[int, int]:
    unique = np.array(sorted(set(values.astype(int).tolist())), dtype=int)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(unique)
    return {int(value): int(index % int(folds)) for index, value in enumerate(unique)}


def _assemble_group_environment(
    train: pd.DataFrame,
    task: str,
    column: str,
    folds: int,
    seed: int,
) -> pd.DataFrame:
    assignment = _group_assignments(train[column], folds, seed)
    fold_values = train[column].astype(int).map(assignment).to_numpy(dtype=int)
    output = []
    for fold in range(int(folds)):
        query_mask = fold_values == fold
        support = train.loc[~query_mask].reset_index(drop=True)
        query = train.loc[query_mask].reset_index(drop=True)
        if len(query) == 0 or len(support) == 0:
            continue
        output.append(attach_support_evidence(support, query, task, leave_one_out=False))
    if not output:
        raise RuntimeError(f"no rows produced for grouped environment: {column}")
    return pd.concat(output, ignore_index=True).sort_values("_training_row_id").reset_index(drop=True)


def _assemble_drug_environment(
    train: pd.DataFrame,
    task: str,
    folds: int,
    seed: int,
) -> pd.DataFrame:
    drugs = pd.Series(
        sorted(set(train["drug_row"].astype(int)) | set(train["drug_col"].astype(int))),
        dtype=int,
    )
    assignment = _group_assignments(drugs, folds, seed)
    output = []
    for fold in range(int(folds)):
        held = {drug for drug, assigned in assignment.items() if assigned == fold}
        left_held = train["drug_row"].astype(int).isin(held)
        right_held = train["drug_col"].astype(int).isin(held)
        query = train.loc[left_held & right_held].reset_index(drop=True)
        support = train.loc[~left_held & ~right_held].reset_index(drop=True)
        if len(query) == 0 or len(support) == 0:
            continue
        output.append(attach_support_evidence(support, query, task, leave_one_out=False))
    if not output:
        raise RuntimeError("no both-drug-held rows produced for drug environment")
    return pd.concat(output, ignore_index=True).sort_values("_training_row_id").reset_index(drop=True)


def _zero_latent(frame: pd.DataFrame, latent_columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    out.loc[:, latent_columns] = np.float32(0.0)
    return out


def _cache_key(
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
) -> str:
    payload = {
        "version": EVIDENCE_VERSION,
        "split": split_hash(train, val, test, task),
        "task": task,
        "latent_dim": int(latent_dim),
        "latent_epochs": int(latent_epochs),
        "latent_lr": float(latent_lr),
        "latent_weight_decay": float(latent_weight_decay),
        "latent_oof_folds": int(latent_oof_folds),
        "seed": int(seed),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _save_bundle(path: Path, metadata_path: Path, bundle: EnvironmentBundle) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train_inputs=bundle.train_inputs,
        train_full_inputs=bundle.train_full_inputs,
        train_labels=bundle.train_labels,
        train_environment=bundle.train_environment,
        train_weights=bundle.train_weights,
        val_inputs=bundle.val_inputs,
        val_labels=bundle.val_labels,
        test_inputs=bundle.test_inputs,
        test_labels=bundle.test_labels,
    )
    metadata_path.write_text(
        json.dumps(
            {
                "feature_cols": bundle.feature_cols,
                "cache_hash": bundle.cache_hash,
                "report": bundle.report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _load_bundle(path: Path, metadata_path: Path, expected_hash: str) -> EnvironmentBundle:
    arrays = np.load(path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("cache_hash") != expected_hash:
        raise RuntimeError(f"Evidence cache hash mismatch: {metadata_path}")
    if metadata.get("report", {}).get("version") != EVIDENCE_VERSION:
        raise RuntimeError(f"Evidence cache version mismatch: {metadata_path}")
    return EnvironmentBundle(
        train_inputs=arrays["train_inputs"],
        train_full_inputs=arrays["train_full_inputs"],
        train_labels=arrays["train_labels"],
        train_environment=arrays["train_environment"],
        train_weights=arrays["train_weights"],
        val_inputs=arrays["val_inputs"],
        val_labels=arrays["val_labels"],
        test_inputs=arrays["test_inputs"],
        test_labels=arrays["test_labels"],
        feature_cols=list(metadata["feature_cols"]),
        cache_hash=str(metadata["cache_hash"]),
        report=dict(metadata["report"]),
    )


def build_environment_bundle(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    task: str,
    cache_dir: Path,
    latent_dim: int,
    latent_epochs: int,
    latent_lr: float,
    latent_weight_decay: float,
    latent_oof_folds: int,
    seed: int,
    rebuild: bool = False,
    readonly_cache: bool = False,
) -> EnvironmentBundle:
    label_col, _ = task_spec(task)
    train = train.copy().reset_index(drop=True)
    val = val.copy().reset_index(drop=True)
    test = test.copy().reset_index(drop=True)
    train["_training_row_id"] = np.arange(len(train), dtype=np.int64)
    cache_hash = _cache_key(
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
    cache_path = Path(cache_dir) / f"{cache_hash}.npz"
    metadata_path = Path(cache_dir) / f"{cache_hash}.json"
    if cache_path.exists() and metadata_path.exists() and not rebuild:
        return _load_bundle(cache_path, metadata_path, cache_hash)
    if readonly_cache:
        raise FileNotFoundError(
            f"read-only evidence cache miss for {cache_hash}: {cache_path} / {metadata_path}"
        )

    full_train = attach_support_evidence(train, train, task, leave_one_out=True)
    full_val = attach_support_evidence(train, val, task, leave_one_out=False)
    full_test = attach_support_evidence(train, test, task, leave_one_out=False)
    full_train, full_val, full_test, latent_columns, latent_report = latent_backend.add_latent_tokens(
        full_train,
        full_val,
        full_test,
        task,
        int(latent_dim),
        int(latent_epochs),
        float(latent_lr),
        float(latent_weight_decay),
        int(latent_oof_folds),
        int(seed),
    )

    pair_environment = _assemble_group_environment(
        train, task, "drug_pair", int(latent_oof_folds), int(seed)
    )
    pair_environment = pair_environment.merge(
        full_train[["_training_row_id"] + latent_columns], on="_training_row_id", how="left", validate="one_to_one"
    )
    cell_environment = _zero_latent(
        _assemble_group_environment(train, task, "DepMap_ID", int(latent_oof_folds), int(seed)),
        latent_columns,
    )
    drug_environment = _zero_latent(
        _assemble_drug_environment(train, task, int(latent_oof_folds), int(seed)),
        latent_columns,
    )

    feature_cols = list(EMPIRICAL_COLUMNS) + list(latent_columns)
    full_lookup = full_train.set_index("_training_row_id")
    environment_frames = [full_train, pair_environment, cell_environment, drug_environment]
    expanded_inputs = []
    expanded_full = []
    expanded_labels = []
    expanded_environment = []
    expanded_weights = []
    environment_sizes = {}
    for environment_id, (name, rate, frame) in enumerate(
        zip(ENVIRONMENT_NAMES, ENVIRONMENT_RATES, environment_frames)
    ):
        row_ids = frame["_training_row_id"].to_numpy(dtype=np.int64)
        counterpart = full_lookup.loc[row_ids].reset_index()
        expanded_inputs.append(frame[INPUT_COLUMNS + feature_cols].to_numpy(dtype=np.float32))
        expanded_full.append(counterpart[INPUT_COLUMNS + feature_cols].to_numpy(dtype=np.float32))
        label_dtype = np.float32 if task == "reg" else np.int64
        expanded_labels.append(frame[label_col].to_numpy(dtype=label_dtype))
        expanded_environment.append(np.full(len(frame), environment_id, dtype=np.int64))
        expanded_weights.append(np.full(len(frame), float(rate) / max(1, len(frame)), dtype=np.float64))
        environment_sizes[name] = int(len(frame))

    report = {
        "version": EVIDENCE_VERSION,
        "policy": "full LOO plus pair/cell/drug grouped support-only OOF environments",
        "environment_names": list(ENVIRONMENT_NAMES),
        "environment_rates": list(ENVIRONMENT_RATES),
        "environment_sizes": environment_sizes,
        "feature_cols": feature_cols,
        "latent": latent_report,
        "split_hash": split_hash(train, val, test, task),
    }
    bundle = EnvironmentBundle(
        train_inputs=np.concatenate(expanded_inputs, axis=0),
        train_full_inputs=np.concatenate(expanded_full, axis=0),
        train_labels=np.concatenate(expanded_labels, axis=0),
        train_environment=np.concatenate(expanded_environment, axis=0),
        train_weights=np.concatenate(expanded_weights, axis=0),
        val_inputs=full_val[INPUT_COLUMNS + feature_cols].to_numpy(dtype=np.float32),
        val_labels=full_val[label_col].to_numpy(dtype=np.float32 if task == "reg" else np.int64),
        test_inputs=full_test[INPUT_COLUMNS + feature_cols].to_numpy(dtype=np.float32),
        test_labels=full_test[label_col].to_numpy(dtype=np.float32 if task == "reg" else np.int64),
        feature_cols=feature_cols,
        cache_hash=cache_hash,
        report=report,
    )
    _save_bundle(cache_path, metadata_path, bundle)
    return bundle
