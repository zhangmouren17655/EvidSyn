"""Train and evaluate EvidSyn under the published benchmark protocol."""

import argparse
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from .benchmarks import DATASETS, PROTOCOLS, TASKS


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "paper.json"
CONTROLS = {
    "ordered_pair": "pairout",
    "remove_response": "cellout",
    "permute_response": "cellout",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared benchmark directory containing reg/ and cls/.")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--condition", choices=("full", *CONTROLS), default="full")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--check-data", action="store_true", help="Verify the benchmark files and selected split.")
    return parser.parse_args()


def experiment_args(options, config, cell_dir, split_sha256):
    settings = dict(config["training"])
    settings.update(
        dataset=options.dataset,
        condition=options.condition,
        data_dir=options.data_dir.resolve(),
        fold=options.fold,
        gpu=options.gpu,
        base_cache=cell_dir / options.condition / "cache",
        evidence_readonly=False,
        frozen_base_checkpoint=None,
    )
    settings.update(config["interventions"].get(options.condition, {}))
    if options.condition == "permute_response":
        settings["response_permutation_seed"] = config["permutation_seeds"][options.task][str(options.fold)]
    if options.condition in ("remove_response", "permute_response"):
        full = cell_dir / "full"
        full_summary = full / "result_summary.json"
        result = json.loads(full_summary.read_text(encoding="utf-8"))
        if result["split_sha256"] != split_sha256:
            raise ValueError(f"Full-model split hash mismatch: {full_summary}")
        settings["frozen_base_checkpoint"] = Path(result["base_stage"]["checkpoint"])
        settings["evidence_cache"] = full / "cache" / "evidence"
        settings["evidence_readonly"] = True
    return SimpleNamespace(**settings)


def main():
    options = parse_args()
    if options.condition != "full" and (
        options.dataset != "oneil" or options.protocol != CONTROLS[options.condition]
    ):
        raise SystemExit("Use the O'Neil protocol specified for this intervention in the README.")

    import fcntl

    import torch

    from . import benchmarks, training

    manifest = benchmarks.read_manifest(options.dataset)
    benchmarks.verify_inputs(options.data_dir, manifest)
    make_split = partial(
        benchmarks.frozen_split,
        dataset=options.dataset,
        task=options.task,
        manifest=manifest,
    )
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    key = f"{options.task}_{options.protocol}_fold{options.fold}"
    split_sha256 = manifest["splits"][key]["sha256"]
    if options.check_data:
        raw = training.read_raw(SimpleNamespace(data_dir=options.data_dir), options.task)
        make_split(raw, options.protocol, config["training"]["repeat"], options.fold)
        print(f"{options.dataset}/{key} verified ({split_sha256})")
        return

    cell_dir = (
        options.output_dir.resolve() / options.dataset / options.task / options.protocol / f"fold{options.fold}"
    )
    args = experiment_args(options, config, cell_dir, split_sha256)
    output_dir = cell_dir / options.condition
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        training.run_one(options.task, options.protocol, args, output_dir, make_split)
    print(output_dir)


if __name__ == "__main__":
    main()
