#!/usr/bin/env python3
"""Build a review-only ASTRAZENECA inclusion/exclusion preview.

This script does not create model-ready data, splits, checkpoints, or metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


REGIMENS = {
    "Carboplatin Paclitaxel",
    "FOLFIRI regimen",
    "Folfox protocol",
}
BIOLOGICS = {"MED-575", "MEDI3622", "TNF-Alpha", "TRAIL"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_mol(smiles: object):
    if pd.isna(smiles) or not str(smiles).strip():
        return None
    return Chem.MolFromSmiles(str(smiles))


def structure_for_name(name: str, rows: pd.DataFrame) -> dict:
    raw_smiles = [str(value) for value in rows["smiles"] if pd.notna(value)]
    direct = [(value, valid_mol(value)) for value in raw_smiles]
    direct = [(value, mol) for value, mol in direct if mol is not None]

    selected = ""
    structure_kind = ""
    fragment_count = np.nan
    if direct:
        selected, mol = direct[0]
        structure_kind = "official_valid_smiles"
        fragment_count = len(Chem.GetMolFrags(mol))
    else:
        alternatives = []
        for value in raw_smiles:
            parts = [part.strip() for part in value.split(";") if part.strip()]
            molecules = [Chem.MolFromSmiles(part) for part in parts]
            if parts and all(mol is not None for mol in molecules):
                canonical = [Chem.MolToSmiles(mol, isomericSmiles=True) for mol in molecules]
                if len(set(canonical)) == 1:
                    alternatives.append((parts[0], molecules[0]))
        if alternatives:
            selected, mol = alternatives[0]
            structure_kind = "official_equivalent_semicolon_smiles"
            fragment_count = len(Chem.GetMolFrags(mol))

    if name in REGIMENS:
        decision = "EXCLUDE"
        reason = "multi_drug_regimen_not_one_molecular_entity"
    elif name in BIOLOGICS:
        decision = "EXCLUDE"
        reason = "biologic_or_protein_not_small_molecule"
    elif selected:
        decision = "KEEP"
        reason = (
            "single_agent_multicomponent_structure_requires_standardization"
            if fragment_count > 1
            else "official_structure_available"
        )
    else:
        decision = "EXCLUDE_PENDING_RESCUE"
        reason = "no_authoritative_single_molecule_smiles_in_official_identifier_table"

    return {
        "drug_name": name,
        "decision": decision,
        "reason": reason,
        "structure_kind": structure_kind,
        "selected_source_smiles": selected,
        "fragment_count_before_standardization": fragment_count,
        "drugcomb_record_count": len(rows),
        "drugcomb_ids": ";".join(str(int(value)) for value in rows["id"].dropna()),
        "pubchem_cids": ";".join(str(int(value)) for value in rows["cid"].dropna()),
        "chembl_ids": ";".join(str(value) for value in rows["chembl_id"].dropna()),
        "inchikeys": ";".join(str(value) for value in rows["inchikey"].dropna()),
    }


def main() -> None:
    if not SOURCE.is_file() or not DRUG_IDS.is_file() or not CELL_IDS.is_file():
        raise FileNotFoundError("source CSV or official DrugComb identifier workbook is missing")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(SOURCE)
    drug_ids = pd.read_excel(DRUG_IDS, sheet_name="drug")
    cell_ids = pd.read_excel(CELL_IDS, sheet_name="cell_line")

    drug_names = sorted(set(raw["drug_row"]) | set(raw["drug_col"]))
    drug_rows = []
    for name in drug_names:
        matches = drug_ids.loc[drug_ids["dname"] == name].copy()
        if matches.empty:
            raise RuntimeError(f"missing official drug identifier row: {name}")
        record = structure_for_name(name, matches)
        record["raw_response_rows"] = int(
            ((raw["drug_row"] == name) | (raw["drug_col"] == name)).sum()
        )
        drug_rows.append(record)
    drug_decisions = pd.DataFrame(drug_rows).sort_values(
        ["decision", "drug_name"], kind="stable"
    )
    drug_decisions.to_csv(OUTPUT / "drug_decisions.csv", index=False)
    kept_drugs = set(
        drug_decisions.loc[drug_decisions["decision"] == "KEEP", "drug_name"]
    )

    cell_names = sorted(raw["cell_line_name"].unique())
    cells = pd.DataFrame({"cell_line_name": cell_names}).merge(
        cell_ids, left_on="cell_line_name", right_on="name", how="left", validate="one_to_one"
    )
    if cells["id"].isna().any():
        raise RuntimeError("one or more ASTRAZENECA cells lack an official identifier row")
    cells["decision"] = np.where(
        cells["depmap_id"].notna() & cells["expression_data"].eq("BROAD_DepMap"),
        "KEEP",
        "EXCLUDE",
    )
    cells["reason"] = np.select(
        [
            cells["decision"].eq("KEEP"),
            cells["expression_data"].eq("CellModelPassport"),
            cells["depmap_id"].notna(),
        ],
        [
            "broad_depmap_id_and_expression_available",
            "expression_source_is_cell_model_passport_not_broad_depmap",
            "depmap_id_present_but_no_broad_expression_flag",
        ],
        default="no_depmap_id_or_broad_expression",
    )
    cell_counts = raw["cell_line_name"].value_counts()
    cells["raw_response_rows"] = cells["cell_line_name"].map(cell_counts).astype(int)
    cell_columns = [
        "cell_line_name",
        "decision",
        "reason",
        "depmap_id",
        "ccle_name",
        "cellosaurus_accession",
        "cell_model_passport_id",
        "cosmic_id",
        "expression_data",
        "raw_response_rows",
    ]
    cell_decisions = cells[cell_columns].sort_values(
        ["decision", "cell_line_name"], kind="stable"
    )
    cell_decisions.to_csv(OUTPUT / "cell_decisions.csv", index=False)
    kept_cells = set(
        cell_decisions.loc[cell_decisions["decision"] == "KEEP", "cell_line_name"]
    )

    raw = raw.copy()
    raw["drug_a"] = np.minimum(raw["drug_row"].astype(str), raw["drug_col"].astype(str))
    raw["drug_b"] = np.maximum(raw["drug_row"].astype(str), raw["drug_col"].astype(str))
    group_columns = ["drug_a", "drug_b", "cell_line_name"]
    triplet_rows = []
    for key, group in raw.groupby(group_columns, sort=False):
        drug_a, drug_b, cell = key
        values = group["synergy_loewe"].to_numpy(dtype=float)
        nonzero_signs = set(np.sign(values[values != 0]).tolist())
        sign_inconsistent = len(nonzero_signs) > 1
        if len(values) <= 1:
            cv = 0.0
        else:
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=0))
            cv = std / abs(mean) if abs(mean) > 0 else (math.inf if std > 0 else 0.0)
        self_pair = drug_a == drug_b
        repeat_unreliable = sign_inconsistent or cv > 0.5
        missing_drugs = sorted({drug_a, drug_b} - kept_drugs)
        cell_unavailable = cell not in kept_cells
        reasons = []
        if self_pair:
            reasons.append("self_pair")
        if repeat_unreliable:
            reasons.append("replicate_sign_or_cv_failure")
        if missing_drugs:
            reasons.append("drug_structure_unavailable:" + ";".join(missing_drugs))
        if cell_unavailable:
            reasons.append("broad_depmap_expression_unavailable:" + cell)
        decision = "KEEP" if not reasons else "EXCLUDE"
        triplet_rows.append(
            {
                "drug_a": drug_a,
                "drug_b": drug_b,
                "cell_line_name": cell,
                "decision": decision,
                "reason_codes": "|".join(reasons),
                "source_block_count": len(group),
                "source_block_ids": ";".join(str(int(value)) for value in group["block_id"]),
                "sign_inconsistent": sign_inconsistent,
                "replicate_cv_ddof0": cv,
                "median_synergy_loewe": float(np.median(values)),
            }
        )
    triplets = pd.DataFrame(triplet_rows)
    triplets.to_csv(OUTPUT / "triplet_decisions.csv", index=False)

    retained = triplets.loc[triplets["decision"] == "KEEP"].copy()
    retained.to_csv(OUTPUT / "retained_triplets_preview.csv", index=False)
    triplets.loc[triplets["decision"] == "EXCLUDE"].to_csv(
        OUTPUT / "excluded_triplets_preview.csv", index=False
    )

    nonself = triplets.loc[triplets["drug_a"] != triplets["drug_b"]]
    repeat_pass = nonself.loc[
        ~nonself["reason_codes"].str.contains("replicate_sign_or_cv_failure", regex=False)
    ]
    drug_pass = repeat_pass.loc[
        ~repeat_pass["reason_codes"].str.contains("drug_structure_unavailable", regex=False)
    ]
    cell_pass = drug_pass.loc[
        ~drug_pass["reason_codes"].str.contains(
            "broad_depmap_expression_unavailable", regex=False
        )
    ]
    final_drugs = set(cell_pass["drug_a"]) | set(cell_pass["drug_b"])
    final_pairs = set(zip(cell_pass["drug_a"], cell_pass["drug_b"]))
    y = cell_pass["median_synergy_loewe"]
    cls = cell_pass.loc[(y >= 5) | (y <= -5)]
    waterfall = {
        "policy": "strict Broad DepMap expression; unresolved structures excluded pending rescue",
        "raw_summary_rows": len(raw),
        "self_pair_source_rows": int((raw["drug_row"] == raw["drug_col"]).sum()),
        "nonself_source_rows": int((raw["drug_row"] != raw["drug_col"]).sum()),
        "canonical_nonself_triplets": len(nonself),
        "duplicate_source_rows_collapsed": int(
            (raw["drug_row"] != raw["drug_col"]).sum() - len(nonself)
        ),
        "replicate_unreliable_triplets": int(len(nonself) - len(repeat_pass)),
        "after_replicate_qc": len(repeat_pass),
        "drug_unavailable_triplets_removed_next": int(len(repeat_pass) - len(drug_pass)),
        "after_drug_filter": len(drug_pass),
        "cell_unavailable_triplets_removed_next": int(len(drug_pass) - len(cell_pass)),
        "final_regression_triplets": len(cell_pass),
        "final_classification_triplets": len(cls),
        "final_classification_positive": int((cls["median_synergy_loewe"] >= 5).sum()),
        "final_classification_negative": int((cls["median_synergy_loewe"] <= -5).sum()),
        "source_drugs": len(drug_names),
        "drug_decision_keep": int((drug_decisions["decision"] == "KEEP").sum()),
        "drug_decision_exclude": int((drug_decisions["decision"] == "EXCLUDE").sum()),
        "drug_decision_exclude_pending_rescue": int(
            (drug_decisions["decision"] == "EXCLUDE_PENDING_RESCUE").sum()
        ),
        "final_used_drugs": len(final_drugs),
        "final_used_pairs": len(final_pairs),
        "source_cells": len(cell_names),
        "cell_decision_keep": int((cell_decisions["decision"] == "KEEP").sum()),
        "cell_decision_exclude": int((cell_decisions["decision"] == "EXCLUDE").sum()),
        "final_used_cells": int(cell_pass["cell_line_name"].nunique()),
        "loewe_abs_gt_100_final": int((cell_pass["median_synergy_loewe"].abs() > 100).sum()),
        "loewe_abs_gt_200_final": int((cell_pass["median_synergy_loewe"].abs() > 200).sum()),
    }
    (OUTPUT / "retention_waterfall.json").write_text(
        json.dumps(waterfall, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Materialization copies the same detailed inclusion/exclusion audit.
    for kind, decisions in (("drugs", drug_decisions), ("cells", cell_decisions)):
        keep = decisions["decision"].eq("KEEP")
        decisions.loc[keep].to_csv(OUTPUT / f"retained_{kind}.csv", index=False)
        decisions.loc[~keep].to_csv(OUTPUT / f"excluded_{kind}.csv", index=False)

    for name, reason in (
        ("excluded_self_pairs", "self_pair"),
        ("excluded_replicate_qc", "replicate_sign_or_cv_failure"),
        ("excluded_due_to_drug", "drug_structure_unavailable"),
        ("excluded_due_to_cell", "broad_depmap_expression_unavailable"),
    ):
        rejected = triplets["reason_codes"].str.contains(reason, regex=False)
        triplets.loc[rejected].to_csv(OUTPUT / f"{name}.csv", index=False)
    retained.loc[retained["median_synergy_loewe"].abs() > 100].to_csv(
        OUTPUT / "retained_extreme_loewe.csv", index=False
    )
    manifest = {
        "status": "REVIEW_ONLY_NOT_MODEL_READY",
        "source_sha256": sha256_file(SOURCE),
        "drug_identifier_md5": hashlib.md5(DRUG_IDS.read_bytes()).hexdigest(),
        "cell_identifier_md5": hashlib.md5(CELL_IDS.read_bytes()).hexdigest(),
        "outputs": {
            path.name: sha256_file(path)
            for path in sorted(OUTPUT.glob("*.csv"))
        },
        "waterfall": waterfall,
        "no_split_generated": True,
        "no_model_or_training_run": True,
    }
    (OUTPUT / "review_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(waterfall, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.work_dir.resolve()
    SOURCE = ROOT / "summary_v_1_5_ASTRAZENECA.csv"
    DRUG_IDS = ROOT / "source_metadata/DrugComb_drug_identifiers.xlsx"
    CELL_IDS = ROOT / "source_metadata/DrugComb_cell_line_identifiers.xlsx"
    OUTPUT = ROOT / "inclusion_review_v1"
    main()
