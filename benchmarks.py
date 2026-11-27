"""Published benchmark inputs and ordered train/validation/test assignments."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import core, evidence


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
DATASETS = ("oneil", "astrazeneca")
TASKS = ("reg", "cls")
PROTOCOLS = ("random", "pairout", "cellout")
PARTITIONS = ("train", "val", "test")


def read_manifest(dataset):
    return json.loads((BENCHMARKS / "manifest.json").read_text(encoding="utf-8"))[dataset]


def graph_sha256(path):
    """Hash the ordered edges and atom features used by the original backbone."""
    core.patch_dgl_pickle_alias()
    digest = hashlib.sha256()
    graphs = np.load(path, allow_pickle=True)
    digest.update(str(len(graphs)).encode("ascii"))
    for graph in graphs:
        for tensor in (*graph.edges(order="eid"), graph.ndata["feat"]):
            values = tensor.detach().cpu().contiguous().numpy()
            digest.update(str((values.shape, values.dtype)).encode("ascii"))
            digest.update(values.tobytes())
    return digest.hexdigest()


def verify_inputs(data_dir, manifest):
    for relative, expected in manifest["inputs"].items():
        path = data_dir / relative
        with path.open("rb") as source:
            observed = hashlib.file_digest(source, "sha256").hexdigest()
        if observed == expected["sha256"]:
            continue
        graph_digest = expected.get("graph_sha256")
        if graph_digest is not None and graph_sha256(path) == graph_digest:
            continue
        raise ValueError(f"Benchmark input does not match the published version: {path}")


def frozen_split(raw, protocol, repeat, fold, *, dataset, task, manifest):
    if repeat != 1:
        raise ValueError(f"The published benchmark uses repeat 1, received {repeat}")
    key = f"{task}_{protocol}_fold{fold}"
    reference = manifest["splits"][key]
    with np.load(BENCHMARKS / f"{dataset}_splits.npz", allow_pickle=False) as indices:
        frames = [
            raw.iloc[indices[f"{key}_{part}"]].reset_index(drop=True)
            for part in PARTITIONS
        ]
    if evidence.split_hash(*frames, task) != reference["sha256"]:
        raise ValueError(f"Frozen split hash mismatch: {dataset}/{key}")
    return *frames, dict(reference["info"])
