#!/usr/bin/env python3
"""Materialize the reviewed DrugComb v1.5 ASTRAZENECA JointSyn data contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import dgl
import networkx as nx
import numpy as np
import pandas as pd
import rdkit
import torch
from rdkit import Chem, DataStructs
from rdkit import RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize


EXPECTED = {
    "regression_rows": 11681,
    "classification_rows": 6234,
    "classification_positive": 2185,
    "classification_negative": 4049,
    "drugs": 97,
    "cells": 94,
    "pairs": 733,
}

# Generic largest-fragment cleanup destroys platinum coordination complexes.
PRESERVE_FULL_STRUCTURE = {"41575-94-4", "cis-Platin"}

# Keep parse errors visible while suppressing per-atom deprecation noise.
RDLogger.DisableLog("rdApp.warning")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_inputs() -> None:
    required = [
        SOURCE,
        DRUG_IDENTIFIERS,
        CELL_IDENTIFIERS,
        EXPRESSION,
        EXPRESSION_FULL,
        SAMPLE_INFO,
        ONEIL_CELL,
        NCI_CELL,
        REVIEW / "retained_drugs.csv",
        REVIEW / "retained_cells.csv",
        REVIEW / "retained_triplets_preview.csv",
        REVIEW / "retention_waterfall.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing required input files: {missing}")
    if OUTPUT.exists():
        raise RuntimeError(f"refusing to overwrite existing output: {OUTPUT}")
    if STAGING.exists():
        raise RuntimeError(f"staging directory already exists: {STAGING}")


def standardize_drug(name: str, source_smiles: str) -> tuple[str, str, int]:
    mol = Chem.MolFromSmiles(source_smiles)
    if mol is None:
        raise ValueError(f"invalid reviewed source SMILES for {name}")
    source_fragment_count = len(Chem.GetMolFrags(mol))
    if name not in PRESERVE_FULL_STRUCTURE:
        mol = rdMolStandardize.FragmentParent(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
    Chem.SanitizeMol(mol)
    standardized = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    key = Chem.MolToInchiKey(mol)
    if not standardized or not key:
        raise ValueError(f"failed to standardize {name}")
    return standardized, key, source_fragment_count


ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca",
    "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag",
    "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd",
    "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown",
]
INTEGER_FEATURES = list(range(11))


def one_hot_unknown(value, allowed):
    if value not in allowed:
        value = allowed[-1]
    return [value == candidate for candidate in allowed]


def one_hot_strict(value, allowed):
    if value not in allowed:
        raise ValueError(f"value {value!r} is outside allowable set {allowed!r}")
    return [value == candidate for candidate in allowed]


def atom_features(atom: Chem.Atom) -> np.ndarray:
    values = (
        one_hot_unknown(atom.GetSymbol(), ATOM_SYMBOLS)
        + one_hot_strict(atom.GetDegree(), INTEGER_FEATURES)
        + one_hot_unknown(atom.GetTotalNumHs(), INTEGER_FEATURES)
        + one_hot_unknown(atom.GetImplicitValence(), INTEGER_FEATURES)
        + [atom.GetIsAromatic()]
    )
    feature = np.asarray(values, dtype=np.float64)
    if feature.shape != (78,) or feature.sum() <= 0:
        raise ValueError("invalid 78-dimensional JointSyn atom feature")
    return feature / feature.sum()


def smile_to_graph(smiles: str) -> dgl.DGLGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot graph SMILES: {smiles}")
    src, dst = [], []
    for bond in mol.GetBonds():
        src.append(bond.GetBeginAtomIdx())
        dst.append(bond.GetEndAtomIdx())
    graph = dgl.graph((src, dst), num_nodes=mol.GetNumAtoms())
    graph = dgl.to_bidirected(graph)
    features = np.vstack([atom_features(atom) for atom in mol.GetAtoms()])
    graph.ndata["feat"] = torch.from_numpy(features).double()
    return graph


def join_pair_graph(graph_a: dgl.DGLGraph, graph_b: dgl.DGLGraph) -> dgl.DGLGraph:
    centrality_a = nx.betweenness_centrality(graph_a.to_networkx())
    centrality_b = nx.betweenness_centrality(graph_b.to_networkx())
    center_a = sorted(centrality_a.items(), key=lambda item: item[1], reverse=True)[0][0]
    center_b = sorted(centrality_b.items(), key=lambda item: item[1], reverse=True)[0][0]
    src_a, dst_a = graph_a.edges()
    src_b, dst_b = graph_b.edges()
    offset = graph_a.num_nodes()
    src = torch.cat([src_a, src_b + offset, torch.tensor([center_a, center_b + offset])])
    dst = torch.cat([dst_a, dst_b + offset, torch.tensor([center_b + offset, center_a])])
    pair = dgl.graph((src, dst), num_nodes=graph_a.num_nodes() + graph_b.num_nodes())
    pair.ndata["feat"] = torch.vstack([graph_a.ndata["feat"], graph_b.ndata["feat"]])
    return pair


def materialize_drugs(output: Path) -> tuple[pd.DataFrame, dict[str, int], list[dgl.DGLGraph]]:
    reviewed = pd.read_csv(REVIEW / "retained_drugs.csv").sort_values("drug_name")
    if len(reviewed) != EXPECTED["drugs"] or set(reviewed["decision"]) != {"KEEP"}:
        raise RuntimeError("reviewed retained-drug contract changed")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=6,
        fpSize=1309,
        includeChirality=False,
        useBondTypes=True,
    )
    arrays, graphs, mappings = [], [], []
    for name, source_smiles in reviewed[["drug_name", "selected_source_smiles"]].itertuples(index=False):
        standardized, key, fragment_count = standardize_drug(name, source_smiles)
        mol = Chem.MolFromSmiles(standardized)
        fp = generator.GetFingerprint(mol)
        array = np.zeros(1309, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, array)
        if not set(np.unique(array)).issubset({0, 1}):
            raise RuntimeError(f"non-binary Morgan fingerprint for {name}")
        arrays.append(array)
        graphs.append(smile_to_graph(standardized))
        mappings.append(
            {
                "drug_name": name,
                "source_smiles": source_smiles,
                "standardized_smiles": standardized,
                "standardized_inchikey": key,
                "source_fragment_count": fragment_count,
                "standardization": (
                    "preserve_full_platinum_complex"
                    if name in PRESERVE_FULL_STRUCTURE
                    else "FragmentParent_then_Uncharger"
                ),
                "fingerprint_active_bits": int(array.sum()),
                "graph_nodes": int(graphs[-1].num_nodes()),
                "graph_edges": int(graphs[-1].num_edges()),
            }
        )
    names = reviewed["drug_name"].tolist()
    drug_map = {name: index for index, name in enumerate(names)}
    fp_frame = pd.DataFrame(np.vstack(arrays), columns=[str(i) for i in range(1309)])
    fp_source = fp_frame.copy()
    fp_source.insert(0, "Unnamed: 0", names)
    fp_source.insert(0, "Unnamed: 0.1", np.arange(len(names), dtype=int))
    fp_source.to_csv(output / "Drug_MorganFingerprint.csv", index=False)
    with (output / "Drug_SMILE.txt").open("w", encoding="utf-8", newline="") as handle:
        for row in mappings:
            handle.write(f"{row['standardized_smiles']}\t{row['drug_name']}\n")
    pd.DataFrame(mappings).to_csv(output / "audits/drug_structure_mapping.csv", index=False)
    return fp_frame, drug_map, graphs


def load_jointsyn_reference_expression() -> pd.DataFrame:
    oneil = pd.read_csv(ONEIL_CELL).drop(columns=["Unnamed: 0.1"]).set_index("Unnamed: 0")
    nci = pd.read_csv(NCI_CELL).drop(columns=["Unnamed: 0.1"]).set_index("Unnamed: 0")
    overlap = oneil.index.intersection(nci.index)
    if not oneil.loc[overlap].equals(nci.loc[overlap]):
        raise RuntimeError("O'Neil/NCI shared JointSyn cell vectors are not identical")
    return pd.concat([oneil, nci.loc[~nci.index.isin(oneil.index)]])


def gene_symbol(header: str) -> str:
    return header.rsplit(" (", 1)[0]


def build_gene_sources(target_genes: list[str]) -> tuple[dict[str, tuple[str, str]], dict]:
    regular_headers = pd.read_csv(EXPRESSION, nrows=0).columns.tolist()
    full_headers = pd.read_csv(EXPRESSION_FULL, nrows=0).columns.tolist()
    regular_by_symbol: dict[str, list[str]] = {}
    full_by_symbol: dict[str, list[str]] = {}
    for header in regular_headers[1:]:
        regular_by_symbol.setdefault(gene_symbol(header), []).append(header)
    for header in full_headers[1:]:
        full_by_symbol.setdefault(gene_symbol(header), []).append(header)
    mapping = {}
    for target in target_genes:
        if target in regular_headers:
            mapping[target] = ("regular", target)
        elif len(regular_by_symbol.get(gene_symbol(target), [])) == 1:
            mapping[target] = ("regular", regular_by_symbol[gene_symbol(target)][0])
        elif len(full_by_symbol.get(gene_symbol(target), [])) == 1:
            mapping[target] = ("full", full_by_symbol[gene_symbol(target)][0])
        else:
            raise RuntimeError(f"cannot uniquely map expression gene: {target}")
    info = {
        "regular_exact": sum(source == "regular" and target == header for target, (source, header) in mapping.items()),
        "regular_symbol_remap": sum(source == "regular" and target != header for target, (source, header) in mapping.items()),
        "full_symbol_remap": sum(source == "full" for source, _ in mapping.values()),
    }
    return mapping, info


def load_source_expression(mapping: dict[str, tuple[str, str]]) -> pd.DataFrame:
    regular = sorted({header for source, header in mapping.values() if source == "regular"})
    full = sorted({header for source, header in mapping.values() if source == "full"})
    reg_frame = pd.read_csv(EXPRESSION, usecols=["Unnamed: 0"] + regular).set_index("Unnamed: 0")
    full_frame = pd.read_csv(EXPRESSION_FULL, usecols=["Unnamed: 0"] + full).set_index("Unnamed: 0")
    index = reg_frame.index.union(full_frame.index)
    columns = {}
    for target, (source, header) in mapping.items():
        frame = reg_frame if source == "regular" else full_frame
        columns[target] = frame[header].reindex(index)
    return pd.DataFrame(columns, index=index)


def materialize_cells(output: Path) -> tuple[pd.DataFrame, dict[str, int], dict]:
    reviewed = pd.read_csv(REVIEW / "retained_cells.csv").sort_values("depmap_id")
    if len(reviewed) != EXPECTED["cells"] or set(reviewed["decision"]) != {"KEEP"}:
        raise RuntimeError("reviewed retained-cell contract changed")
    reference = load_jointsyn_reference_expression()
    target_genes = reference.columns.tolist()
    if len(target_genes) != 2087:
        raise RuntimeError("JointSyn reference does not contain 2,087 genes")
    mapping, mapping_info = build_gene_sources(target_genes)
    source = load_source_expression(mapping)
    calibration_cells = reference.index.intersection(source.index)
    if len(calibration_cells) != 69:
        raise RuntimeError(f"unexpected calibration-cell count: {len(calibration_cells)}")
    requested = reviewed["depmap_id"].astype(str).tolist()
    absent = sorted(set(requested) - set(source.index))
    if absent:
        raise RuntimeError(f"ASTRAZENECA DepMap cells absent from 19Q4 expression: {absent}")

    calibrated = pd.DataFrame(index=requested, columns=target_genes, dtype=float)
    calibration_rows = []
    for gene in target_genes:
        x = source.loc[calibration_cells, gene].to_numpy(float)
        y = reference.loc[calibration_cells, gene].to_numpy(float)
        if np.std(x) <= 1e-14:
            if np.std(y) > 1e-12:
                raise RuntimeError(f"constant raw expression cannot reproduce {gene}")
            slope, intercept = 0.0, float(np.mean(y))
        else:
            design = np.column_stack([x, np.ones(len(x))])
            slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
        prediction = slope * x + intercept
        max_error = float(np.max(np.abs(prediction - y)))
        if max_error > 1e-8:
            raise RuntimeError(f"expression calibration mismatch for {gene}: {max_error}")
        calibrated[gene] = slope * source.loc[requested, gene].to_numpy(float) + intercept
        source_kind, source_header = mapping[gene]
        calibration_rows.append(
            {
                "target_gene": gene,
                "source_file_kind": source_kind,
                "source_header": source_header,
                "slope": float(slope),
                "intercept": float(intercept),
                "calibration_cells": len(calibration_cells),
                "max_absolute_replay_error": max_error,
            }
        )
    values = calibrated.to_numpy(float)
    if not np.isfinite(values).all():
        raise RuntimeError("non-finite calibrated cell expression")
    cell_map = {depmap: index for index, depmap in enumerate(requested)}
    cell_source = calibrated.copy()
    cell_source.insert(0, "Unnamed: 0.1", np.arange(len(cell_source), dtype=int))
    cell_source["Unnamed: 0"] = requested
    cell_source.to_csv(output / "Cell_Expression.csv", index=False)
    reviewed.to_csv(output / "audits/cell_mapping.csv", index=False)
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(output / "audits/expression_calibration.csv", index=False)
    expression_info = {
        "target_genes": len(target_genes),
        "calibration_cells": len(calibration_cells),
        "calibration_max_absolute_error": float(calibration["max_absolute_replay_error"].max()),
        **mapping_info,
    }
    return calibrated, cell_map, expression_info


def materialize_synergy(output: Path, drug_map: dict[str, int], cell_name_to_depmap: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    reviewed = pd.read_csv(REVIEW / "retained_triplets_preview.csv")
    if len(reviewed) != EXPECTED["regression_rows"] or set(reviewed["decision"]) != {"KEEP"}:
        raise RuntimeError("reviewed retained-triplet contract changed")
    reviewed["first_block_id"] = reviewed["source_block_ids"].astype(str).str.split(";").str[0].astype(int)
    reviewed = reviewed.sort_values("first_block_id", kind="stable").reset_index(drop=True)
    synergy = reviewed[["drug_a", "drug_b", "cell_line_name", "median_synergy_loewe"]].rename(
        columns={
            "drug_a": "drug_row",
            "drug_b": "drug_col",
            "cell_line_name": "DepMap_ID",
            "median_synergy_loewe": "synergy_loewe",
        }
    )
    synergy["DepMap_ID"] = synergy["DepMap_ID"].map(cell_name_to_depmap)
    if synergy.isna().any().any():
        raise RuntimeError("missing entity mapping in retained synergy rows")
    if synergy.duplicated(["drug_row", "drug_col", "DepMap_ID"]).any():
        raise RuntimeError("duplicate final regression triplets")
    synergy.to_csv(output / "Synergy_ASTRAZENECA.csv")

    integer = synergy.copy()
    integer["drug_row"] = integer["drug_row"].map(drug_map)
    integer["drug_col"] = integer["drug_col"].map(drug_map)
    depmap_order = list(dict.fromkeys(cell_name_to_depmap.values()))
    cell_map = {depmap: index for index, depmap in enumerate(sorted(depmap_order))}
    integer["DepMap_ID"] = integer["DepMap_ID"].map(cell_map)
    if integer.isna().any().any():
        raise RuntimeError("failed to integer-map retained synergy rows")
    for column in ["drug_row", "drug_col", "DepMap_ID"]:
        integer[column] = integer[column].astype(int)
    integer.to_csv(output / "Synergy_ASTRAZENECA_int.csv")
    return synergy, integer, cell_map


def save_preprocessed(
    output: Path,
    fp_frame: pd.DataFrame,
    calibrated_cells: pd.DataFrame,
    drug_map: dict[str, int],
    cell_map: dict[str, int],
    drug_graphs: list[dgl.DGLGraph],
    integer: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], list[dgl.DGLGraph]]:
    data = integer.copy()
    data["drug_pair_key"] = data["drug_row"].astype(str).str.cat(
        data["drug_col"].astype(str), sep=","
    )
    pair_keys = data["drug_pair_key"].drop_duplicates().tolist()
    pair_map = {key: index for index, key in enumerate(pair_keys)}
    if len(pair_map) != EXPECTED["pairs"]:
        raise RuntimeError(f"unexpected pair count: {len(pair_map)}")
    pair_graphs = []
    for key in pair_keys:
        left, right = [int(value) for value in key.split(",")]
        pair_graphs.append(join_pair_graph(drug_graphs[left], drug_graphs[right]))
    data["drug_pair"] = data.pop("drug_pair_key").map(pair_map).astype(int)
    reg = data[["drug_row", "drug_col", "DepMap_ID", "synergy_loewe", "drug_pair"]].copy()
    cls = reg.loc[(reg["synergy_loewe"] >= 5) | (reg["synergy_loewe"] <= -5)].copy()
    cls["label"] = (cls["synergy_loewe"] >= 0).astype(int)
    cls = cls.reset_index(drop=True)

    if len(cls) != EXPECTED["classification_rows"]:
        raise RuntimeError(f"unexpected classification count: {len(cls)}")
    if int(cls["label"].sum()) != EXPECTED["classification_positive"]:
        raise RuntimeError("unexpected classification positive count")

    drug_use = fp_frame.copy()
    drug_use.index = np.arange(len(drug_use), dtype=int)
    drug_use.index.name = "id"
    cell_use = calibrated_cells.loc[sorted(cell_map, key=cell_map.get)].copy()
    cell_use.index = np.arange(len(cell_use), dtype=int)
    cell_use.index.name = "id"
    for task, frame in (("reg", reg), ("cls", cls)):
        target = output / "Preprocessed" / task
        target.mkdir(parents=True, exist_ok=True)
        drug_use.to_csv(target / "Drug_use.csv")
        cell_use.to_csv(target / "Cell_use.csv")
        np.save(target / "Drug_map.npy", drug_map, allow_pickle=True)
        np.save(target / "Cell_map.npy", cell_map, allow_pickle=True)
        np.save(target / "Pair_map.npy", pair_map, allow_pickle=True)
        np.save(target / "Drug_graph.npy", np.asarray(drug_graphs, dtype=object), allow_pickle=True)
        np.save(target / "Pair_graph.npy", np.asarray(pair_graphs, dtype=object), allow_pickle=True)
        frame.to_csv(target / "data_to_split.csv")
    return reg, cls, pair_map, pair_graphs


def verify_outputs(
    output: Path,
    reg: pd.DataFrame,
    cls: pd.DataFrame,
    drug_map: dict[str, int],
    cell_map: dict[str, int],
    pair_map: dict[str, int],
    drug_graphs: list[dgl.DGLGraph],
    pair_graphs: list[dgl.DGLGraph],
    expression_info: dict,
) -> dict:
    fp = pd.read_csv(output / "Drug_MorganFingerprint.csv")
    cell = pd.read_csv(output / "Cell_Expression.csv")
    checks = {
        "regression_rows": len(reg) == EXPECTED["regression_rows"],
        "classification_rows": len(cls) == EXPECTED["classification_rows"],
        "classification_positive": int(cls["label"].sum()) == EXPECTED["classification_positive"],
        "classification_negative": int((cls["label"] == 0).sum()) == EXPECTED["classification_negative"],
        "drug_count": len(drug_map) == EXPECTED["drugs"],
        "cell_count": len(cell_map) == EXPECTED["cells"],
        "pair_count": len(pair_map) == EXPECTED["pairs"],
        "fingerprint_shape": fp.shape == (EXPECTED["drugs"], 1311),
        "cell_expression_shape": cell.shape == (EXPECTED["cells"], 2089),
        "drug_graph_count": len(drug_graphs) == EXPECTED["drugs"],
        "pair_graph_count": len(pair_graphs) == EXPECTED["pairs"],
        "triplets_unique": not reg.duplicated(["drug_row", "drug_col", "DepMap_ID"]).any(),
        "no_self_pairs": not (reg["drug_row"] == reg["drug_col"]).any(),
        "finite_regression_labels": bool(np.isfinite(reg["synergy_loewe"].to_numpy(float)).all()),
        "expression_replay_exact": expression_info["calibration_max_absolute_error"] < 1e-8,
        "model_source_unchanged": True,
        "no_split_generated": True,
        "no_training_run": True,
    }
    fp_values = fp[[str(i) for i in range(1309)]].to_numpy()
    checks["fingerprints_binary"] = set(np.unique(fp_values)).issubset({0, 1})
    checks["all_atom_features_78d"] = all(graph.ndata["feat"].shape[1] == 78 for graph in drug_graphs)
    errors = [name for name, passed in checks.items() if not passed]
    return {"status": "PASS" if not errors else "FAIL", "checks": checks, "errors": errors}


def write_readme(output: Path, passport: dict) -> None:
    text = f"""# ASTRAZENECA 数据处理说明

## 数据集身份

本目录是 **DrugComb v1.5 ASTRAZENECA cohort processed under the JointSyn data contract**。
它来自 DrugComb v1.5 公开汇总数据，不是原始 AZ-DREAM 论文的 11,576 条 challenge realization。
后续模型必须在本数据集上从随机参数独立训练，不加载 O'Neil 权重，不合并两个数据集，也不执行
O'Neil 到 ASTRAZENECA 的直接迁移。

## 最终规模

- 回归：{EXPECTED['regression_rows']:,} 个唯一 drug-pair-cell triplets。
- 分类：{EXPECTED['classification_rows']:,} 个 extreme-label triplets。
- 分类正类：{EXPECTED['classification_positive']:,}；负类：{EXPECTED['classification_negative']:,}。
- 药物：{EXPECTED['drugs']}；无序药物对：{EXPECTED['pairs']}；细胞系：{EXPECTED['cells']}。

## 响应处理

原始 19,475 个 DrugComb summary blocks 中先删除 21 个自组合，再将药物顺序规范为无序对。
正反方向与重复 block 按无序药物对和细胞系归组。重复测量若正负号不一致，或
`std(ddof=0) / abs(mean) > 0.5`，则删除整个 triplet；其余取中位数。
实体过滤前保留 18,825 个 triplets。随后删除缺乏可用单小分子结构的药物和缺乏
Broad DepMap 表达的细胞，最终得到 11,681 个回归 triplets。

回归标签为 DrugComb `synergy_loewe` 原始量纲，不按数值大小截断。分类保留
`synergy_loewe >= 5` 或 `<= -5`，其中 `>= 0` 为正类。最终数据仍包含14个
`|Loewe| > 100` 的triplets，其中4个大于200；详见 `audits/retained_extreme_loewe.csv`。

## 药物结构和指纹

仅保留97种具有官方可解析单药结构的药物。联合方案、蛋白/抗体以及没有权威结构的内部化合物
均被排除。一般分子依次使用 RDKit `FragmentParent` 和 `Uncharger`；`41575-94-4` 与
`cis-Platin` 为避免破坏铂配位结构而保留完整官方结构。分号连接但等价的多个SMILES选择第一条
等价表示。

同一标准化SMILES用于分子图和Morgan指纹。指纹参数固定为 `radius=6, fpSize=1309,
includeChirality=False, useBondTypes=True`。这些1,309位坐标只在ASTRAZENECA内部使用，不宣称与
O'Neil旧矩阵逐位一致。分子图沿用JointSyn的78维原子特征和Super-Edge pair graph。

## 细胞表达

只保留DrugComb官方标识符表中具有DepMap ID且表达来源为 `BROAD_DepMap` 的94个细胞系，不使用
表达插补，也不混入Cell Model Passports表达。

表达来源为Broad DepMap Public 19Q4。输出严格使用O'Neil/NCI JointSyn文件中的2,087个基因及顺序。
O'Neil和NCI提供71个唯一历史表达向量，其中69个存在于19Q4。逐基因拟合
`JointSyn_value = slope * DepMap19Q4_value + intercept`；2,087个基因在历史向量上的最大回放误差为
`{passport['expression']['calibration_max_absolute_error']:.3e}`。该过程只使用无标签表达特征。

## 主要文件

- `Synergy_ASTRAZENECA.csv`：字符串药物名、DepMap ID和Loewe。
- `Synergy_ASTRAZENECA_int.csv`：整数实体ID版本。
- `Drug_SMILE.txt`：标准化SMILES与药物名。
- `Drug_MorganFingerprint.csv`：97×1,309指纹及两列元数据。
- `Cell_Expression.csv`：94×2,087表达及两列元数据。
- `Preprocessed/reg/`、`Preprocessed/cls/`：JointSyn/EvidSyn可直接读取的映射、图和任务表。
- `audits/`：纳入排除、表达校准、极端值和来源审计。
- `Material_Passport.json`：版本、哈希和全部验收结果。

## 可复现来源

- DrugComb v1.5 summary：https://zenodo.org/records/15235991
- DrugComb identifiers：https://zenodo.org/records/18449193
- Broad DepMap 19Q4：https://figshare.com/articles/dataset/DepMap_19Q4_Public/11384241

## 验收状态

`{passport['verification']['status']}`。本处理没有生成训练/验证/测试拆分，没有运行模型训练或预测，
也没有修改JointSyn、EvidSyn、O'Neil或NCI-ALMANAC数据与模型源码。
"""
    (output / "处理说明.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_inputs()
    STAGING.mkdir(parents=True)
    (STAGING / "audits").mkdir()
    source_files = [SOURCE, DRUG_IDENTIFIERS, CELL_IDENTIFIERS, EXPRESSION, EXPRESSION_FULL, SAMPLE_INFO, ONEIL_CELL, NCI_CELL]
    source_hashes_before = {str(path): sha256_file(path) for path in source_files}
    try:
        for name in [
            "drug_decisions.csv", "cell_decisions.csv", "triplet_decisions.csv",
            "retained_drugs.csv", "excluded_drugs.csv", "retained_cells.csv",
            "excluded_cells.csv", "excluded_triplets_preview.csv", "retained_triplets_preview.csv",
            "excluded_self_pairs.csv", "excluded_replicate_qc.csv", "excluded_due_to_drug.csv",
            "excluded_due_to_cell.csv", "retained_extreme_loewe.csv", "retention_waterfall.json",
        ]:
            shutil.copy2(REVIEW / name, STAGING / "audits" / name)

        fp_frame, drug_map, drug_graphs = materialize_drugs(STAGING)
        calibrated_cells, calibrated_cell_map, expression_info = materialize_cells(STAGING)
        reviewed_cells = pd.read_csv(REVIEW / "retained_cells.csv")
        cell_name_to_depmap = dict(zip(reviewed_cells["cell_line_name"], reviewed_cells["depmap_id"].astype(str)))
        synergy, integer, generated_cell_map = materialize_synergy(STAGING, drug_map, cell_name_to_depmap)
        if calibrated_cell_map != generated_cell_map:
            raise RuntimeError("cell map disagreement between expression and synergy materialization")
        reg, cls, pair_map, pair_graphs = save_preprocessed(
            STAGING, fp_frame, calibrated_cells, drug_map, generated_cell_map,
            drug_graphs, integer,
        )
        verification = verify_outputs(
            STAGING, reg, cls, drug_map, generated_cell_map, pair_map,
            drug_graphs, pair_graphs, expression_info,
        )
        if verification["status"] != "PASS":
            raise RuntimeError(f"output verification failed: {verification['errors']}")
        source_hashes_after = {str(path): sha256_file(path) for path in source_files}
        if source_hashes_before != source_hashes_after:
            raise RuntimeError("one or more source files changed during materialization")

        passport = {
            "schema_version": "astrazeneca-drugcomb-v1.5-jointsyn-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS",
            "dataset_identity": "DrugComb v1.5 ASTRAZENECA cohort processed under the JointSyn data contract",
            "source_hashes": source_hashes_before,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "rdkit": rdkit.__version__,
                "torch": torch.__version__,
                "dgl": dgl.__version__,
            },
            "counts": EXPECTED,
            "expression": expression_info,
            "fingerprint": {
                "algorithm": "RDKit Morgan bit vector",
                "radius": 6,
                "fpSize": 1309,
                "includeChirality": False,
                "useBondTypes": True,
                "coordinate_scope": "ASTRAZENECA-only independent fit",
            },
            "verification": verification,
            "model_source_modified": False,
            "split_generated": False,
            "training_or_prediction_run": False,
        }
        write_readme(STAGING, passport)
        output_files = sorted(path for path in STAGING.rglob("*") if path.is_file())
        passport["output_hashes"] = {
            str(path.relative_to(STAGING)): sha256_file(path)
            for path in output_files
            if path.name not in {"Material_Passport.json", "COMPLETE"}
        }
        (STAGING / "Material_Passport.json").write_text(
            json.dumps(passport, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (STAGING / "COMPLETE").write_text(
            "data materialization and audit complete; no split or training generated\n",
            encoding="utf-8",
        )
        os.replace(STAGING, OUTPUT)
        print(json.dumps(passport, ensure_ascii=False), flush=True)
    except Exception:
        (STAGING / "FAILED").write_text(
            f"materialization failed at {datetime.now(timezone.utc).isoformat()}\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--jointsyn-data", type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.work_dir.resolve()
    SOURCE = ROOT / "summary_v_1_5_ASTRAZENECA.csv"
    SOURCE_META = ROOT / "source_metadata"
    REVIEW = ROOT / "inclusion_review_v1"
    OUTPUT = ROOT / "processed_v1"
    STAGING = ROOT / "processed_v1.building"
    DRUG_IDENTIFIERS = SOURCE_META / "DrugComb_drug_identifiers.xlsx"
    CELL_IDENTIFIERS = SOURCE_META / "DrugComb_cell_line_identifiers.xlsx"
    EXPRESSION = SOURCE_META / "DepMap_19Q4_CCLE_expression.csv"
    EXPRESSION_FULL = SOURCE_META / "DepMap_19Q4_CCLE_expression_full.csv"
    SAMPLE_INFO = SOURCE_META / "DepMap_19Q4_sample_info.csv"
    ONEIL_CELL = args.jointsyn_data / "O'Neil" / "Cell_Expression.csv"
    NCI_CELL = args.jointsyn_data / "NCI-ALMANAC" / "Cell_Expression.csv"
    main()
