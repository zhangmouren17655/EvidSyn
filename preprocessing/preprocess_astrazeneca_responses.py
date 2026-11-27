#!/usr/bin/env python3
"""Create a versioned JointSyn dataset with a fixed absolute Loewe cutoff.
No model imports, training, split generation, or experiment-result reads.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import numpy as np
import pandas as pd

RESPONSE_FILES = ['Synergy_ASTRAZENECA.csv', 'Synergy_ASTRAZENECA_int.csv',
                  'Preprocessed/reg/data_to_split.csv', 'Preprocessed/cls/data_to_split.csv']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip').drop(columns='Unnamed: 0', errors='ignore')


def keep_loewe(values, max_abs=200.0):
    """Keep finite values in the inclusive interval [-max_abs, +max_abs]."""
    if not math.isfinite(max_abs) or max_abs <= 0:
        raise ValueError('max_abs must be finite and strictly positive')
    y = np.asarray(values, dtype=np.float64)
    return np.isfinite(y) & (np.abs(y) <= max_abs)


def classification(reg):
    cls = reg.loc[reg.synergy_loewe.abs() >= 5].copy().reset_index(drop=True)
    cls['label'] = (cls.synergy_loewe >= 0).astype(int)
    return cls


def triplet_keys(frame, a, b, cell):
    return [(min(str(x), str(y)), max(str(x), str(y)), str(z))
            for x, y, z in frame[[a, b, cell]].itertuples(index=False, name=None)]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def build(source, output, max_abs):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError('output must be a new directory outside the input dataset')
    staging = output.with_name(output.name + '.building')
    if output.exists() or staging.exists():
        raise FileExistsError(f'refusing overwrite: {output} or {staging}')
    parent_passport = json.loads((source / 'Material_Passport.json').read_text())
    if parent_passport.get('status') != 'PASS' or not (source / 'COMPLETE').is_file():
        raise ValueError('input dataset must have PASS passport and COMPLETE marker')
    # Verify all frozen bytes before propagating any feature/graph cache.
    changed = [name for name, digest in parent_passport['output_hashes'].items()
               if sha(source / name) != digest]
    if changed:
        raise ValueError(f'input passport mismatch: {changed}')
    parent_hashes = {str(p.relative_to(source)): sha(p) for p in source.rglob('*') if p.is_file()}
    reg = read_csv(source / RESPONSE_FILES[2])
    named = read_csv(source / RESPONSE_FILES[0])
    integer = read_csv(source / RESPONSE_FILES[1])
    old_cls = read_csv(source / RESPONSE_FILES[3])
    pd.testing.assert_frame_equal(reg.drop(columns='drug_pair'), integer, check_exact=True)
    np.testing.assert_array_equal(named.synergy_loewe, reg.synergy_loewe)
    pd.testing.assert_frame_equal(old_cls, classification(reg), check_exact=True)
    keep = keep_loewe(reg.synergy_loewe, max_abs)
    retained = reg.loc[keep].reset_index(drop=True)
    cls = classification(retained)
    if retained.empty or set(cls.label) != {0, 1}:
        raise ValueError('filter leaves no regression rows or loses a classification class')
    if retained.duplicated(['drug_row', 'drug_col', 'DepMap_ID']).any():
        raise ValueError('duplicate retained triplets')
    cells = read_csv(source / 'audits/cell_mapping.csv')
    cell_names = cells.set_index('depmap_id').cell_line_name
    lookup = named.copy()
    lookup['cell_line_name'] = lookup.DepMap_ID.map(cell_names)
    if lookup.cell_line_name.isna().any():
        raise ValueError('missing cell provenance')
    removed_keys = {
        k for k, retained_flag in zip(triplet_keys(lookup, 'drug_row', 'drug_col', 'cell_line_name'), keep) if not retained_flag}
    decisions = read_csv(source / 'audits/triplet_decisions.csv')
    decision_keys = triplet_keys(decisions, 'drug_a', 'drug_b', 'cell_line_name')
    excluded_mask = np.array([k in removed_keys and d == 'KEEP' for k, d in zip(decision_keys, decisions.decision)])
    if excluded_mask.sum() != (~keep).sum():
        raise ValueError('excluded triplets do not match source-block provenance one to one')
    policy = {
        'label': 'synergy_loewe', 'max_abs_loewe': max_abs,
        'keep_rule': 'isfinite(synergy_loewe) and abs(synergy_loewe) <= max_abs_loewe',
        'boundary_inclusive': True, 'unit': 'aggregated unique unordered-drug-pair/cell triplet',
        'stage': 'after existing replicate/entity QC; before task derivation and train/val/test splits',
        'classification_rule': 'abs(Loewe) >= 5; label = int(Loewe >= 0)',
        'action': 'exclude entire triplet from both tasks; no clipping or label replacement',
        'entity_policy': 'preserve input ID catalogue, feature columns and graphs',
        'decision_provenance': 'user-authorized dataset revision following initial-result audit; not preregistered',
        'threshold_scope': 'operational inclusion rule for this dataset version; not a universal Loewe validity bound',
        'experiment_results_read': False,
    }
    shutil.copytree(source, staging)
    history = staging / 'provenance' / source.name
    history.mkdir(parents=True, exist_ok=True)
    for name in ['Material_Passport.json', 'COMPLETE', '处理说明.md', 'audits/model_load_smoke.json']:
        p = staging / name
        if p.exists():
            target = history / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), target)
    for name, frame in [(RESPONSE_FILES[0], named.loc[keep].reset_index(drop=True)),
                        (RESPONSE_FILES[1], retained.drop(columns='drug_pair')),
                        (RESPONSE_FILES[2], retained), (RESPONSE_FILES[3], cls)]:
        frame.to_csv(staging / name, index=True)
    excluded = decisions.loc[excluded_mask].copy()
    excluded['previous_decision'] = excluded.decision
    excluded['decision'] = 'EXCLUDE'
    excluded['reason_codes'] = np.where(np.isfinite(excluded.median_synergy_loewe), 'loewe_abs_gt_threshold', 'nonfinite_loewe')
    excluded['max_abs_loewe'] = max_abs
    excluded.to_csv(staging / 'audits/excluded_extreme_loewe.csv', index=False)
    decisions.loc[excluded_mask, 'decision'] = 'EXCLUDE'
    decisions.loc[excluded_mask, 'reason_codes'] = excluded.reason_codes
    decisions.to_csv(staging / 'audits/triplet_decisions.csv', index=False)
    kept_decisions = decisions.loc[decisions.decision == 'KEEP']
    if len(kept_decisions) != len(retained):
        raise ValueError('retention audit count mismatch')
    kept_decisions.to_csv(staging / 'audits/retained_triplets_preview.csv', index=False)
    decisions.loc[decisions.decision != 'KEEP'].to_csv(staging / 'audits/excluded_triplets_preview.csv', index=False)
    kept_decisions.loc[kept_decisions.median_synergy_loewe.abs() > 100].to_csv(staging / 'audits/retained_extreme_loewe.csv', index=False)
    row_map = reg.copy()
    row_map.insert(0, 'parent_regression_row', np.arange(len(reg)))
    row_map['retained'] = keep
    row_map['new_regression_row'] = pd.array([pd.NA] * len(reg), dtype='Int64')
    row_map.loc[keep, 'new_regression_row'] = np.arange(len(retained))
    row_map.to_csv(staging / 'audits/response_row_mapping.csv', index=False)
    counts = dict(parent_passport['counts'])
    counts.update(regression_rows=len(retained), classification_rows=len(cls),
                  classification_positive=int(cls.label.sum()), classification_negative=int((cls.label == 0).sum()))
    observed = {'drugs': len(set(retained.drug_row) | set(retained.drug_col)),
                'cells': int(retained.DepMap_ID.nunique()), 'pairs': int(retained.drug_pair.nunique())}
    waterfall = json.loads((source / 'audits/retention_waterfall.json').read_text())
    waterfall.update(before_extreme_filter_regression_triplets=len(reg),
                     extreme_response_triplets_removed=int((~keep).sum()), max_abs_loewe=max_abs,
                     final_regression_triplets=len(retained), final_classification_triplets=len(cls),
                     final_classification_positive=counts['classification_positive'],
                     final_classification_negative=counts['classification_negative'],
                     final_used_drugs=observed['drugs'], final_used_cells=observed['cells'], final_used_pairs=observed['pairs'],
                     loewe_abs_gt_100_final=int((retained.synergy_loewe.abs() > 100).sum()),
                     loewe_abs_gt_200_final=int((retained.synergy_loewe.abs() > 200).sum()))
    write_json(staging / 'audits/retention_waterfall.json', waterfall)
    write_json(staging / 'preprocessing_policy.json', policy)
    (staging / 'scripts').mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), staging / 'scripts' / Path(__file__).name)
    # Read serialized deliverables back independently of the write operations.
    new_reg = read_csv(staging / RESPONSE_FILES[2])
    new_cls = read_csv(staging / RESPONSE_FILES[3])
    pd.testing.assert_frame_equal(new_reg, retained, check_exact=True)
    pd.testing.assert_frame_equal(new_cls, classification(new_reg), check_exact=True)
    pd.testing.assert_frame_equal(read_csv(staging / RESPONSE_FILES[1]), new_reg.drop(columns='drug_pair'), check_exact=True)
    pd.testing.assert_frame_equal(read_csv(staging / RESPONSE_FILES[0]), named.loc[keep].reset_index(drop=True), check_exact=True)
    immutable = [k for k in parent_hashes if (k.startswith('Preprocessed/') and k not in RESPONSE_FILES)
                 or k in ('Drug_SMILE.txt', 'Drug_MorganFingerprint.csv', 'Cell_Expression.csv')]
    checks = {
        'all_parent_frozen_hashes_match': True,
        'response_tables_consistent_exact_readback': True,
        'classification_rederived_from_filtered_regression': True,
        'retained_labels_finite_and_in_range': bool(keep_loewe(new_reg.synergy_loewe, max_abs).all()),
        'unchanged_retained_values_and_ids': True,
        'removed_triplets_absent_in_both_tasks': not bool(set(triplet_keys(new_cls, 'drug_row', 'drug_col', 'DepMap_ID')) & set(triplet_keys(reg.loc[~keep], 'drug_row', 'drug_col', 'DepMap_ID'))),
        'source_block_provenance_complete': len(excluded) == int((~keep).sum()),
        'feature_graph_map_hashes_unchanged': all(sha(staging / k) == parent_hashes[k] for k in immutable),
        'original_dataset_all_bytes_unchanged': all(sha(source / k) == h for k, h in parent_hashes.items()),
        'unique_regression_triplets': not new_reg.duplicated(['drug_row', 'drug_col', 'DepMap_ID']).any(),
        'audit_retention_counts_match': len(kept_decisions) == len(new_reg),
        'no_model_or_split_generation': True,
    }
    if not all(checks.values()):
        raise ValueError(f'validation failed: {checks}')
    verification = {'status': 'PASS', 'checks': {k: bool(v) for k, v in checks.items()},
                    'scope': 'response filtering, source provenance, unchanged feature/graph/map bytes; no new model forward',
                    'immutable_feature_files': immutable}
    write_json(staging / 'audits/extreme_filter_validation.json', verification)
    documentation = f'''# ASTRAZENECA 极端响应过滤版处理说明

本版本从 `{source}` 派生，保留原有重复测量、药物结构与细胞表达筛选规则，再对聚合后的唯一triplet执行极端响应过滤。

## 过滤规则

保留有限数值且 `abs(synergy_loewe) <= {max_abs:g}` 的triplets，边界±{max_abs:g}保留。非有限值和越界值整条剔除，不截断或替换标签。
过滤发生于训练/验证/测试划分前，分类从过滤后的回归表重新生成：`|Loewe| >= 5`，非负为正类。
该阈值是用户在初次结果审计后决定增加的本版本纳入规则，不是预注册规则，也不宣称为Loewe的普适物理界限。

## 最终规模

- 回归：{len(reg):,} → **{len(retained):,}**，剔除{int((~keep).sum())}条。
- 分类：{len(old_cls):,} → **{len(cls):,}**；正类{counts['classification_positive']:,}，负类{counts['classification_negative']:,}。
- 实际出现药物{observed['drugs']}种、细胞{observed['cells']}种、药物对{observed['pairs']}种。
- 输入实体目录维持药物{counts['drugs']}种、细胞{counts['cells']}种、药物对{counts['pairs']}种。ID与特征顺序保持不变。
- 保留标签范围：[{retained.synergy_loewe.min():.8f}, {retained.synergy_loewe.max():.8f}]；仍有{waterfall['loewe_abs_gt_100_final']}条绝对值大于100但未超过本阈值。

## 输出与复现

`Synergy_ASTRAZENECA*.csv`、`Preprocessed/reg/data_to_split.csv`、`Preprocessed/cls/data_to_split.csv`已同步。
指纹、表达、图与实体映射按原字节复制，模型源码无需修改。原始数据和原实验结果未覆盖。
剔除明细及原始block ID见 `audits/excluded_extreme_loewe.csv`；新旧行映射见 `audits/response_row_mapping.csv`。
本版本没有生成新划分、证据缓存、checkpoint或实验结果；后续训练须读取本目录、重新生成划分及响应证据，不能混用旧标签缓存/模型结果。

```bash
python {Path(__file__).resolve()} \\
  --input {source} \\
  --output {output} \\
  --max-abs-loewe {max_abs:g}
```

输出目录已存在时拒绝覆盖；复现请换用新的输出路径。脚本只需Python、NumPy与pandas，不依赖Codex、网络或GPU。
`Material_Passport.json`记录父版本、规则、软件版本、脚本和输出哈希；本轮检查见 `audits/extreme_filter_validation.json`。
原版说明、护照和模型smoke结果放在 `provenance/{source.name}/`，仅作为历史记录，不冒充本版本新运行的测试。
'''
    (staging / '处理说明.md').write_text(documentation, encoding='utf-8')
    passport = {
        'schema_version': 'astrazeneca-jointsyn-extreme-filter-v2',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'PASS',
        'dataset_identity': parent_passport['dataset_identity'] + f'; abs-Loewe <= {max_abs:g}',
        'parent_dataset': str(source), 'parent_passport_sha256': sha(source / 'Material_Passport.json'),
        'source_hashes': parent_passport['source_hashes'], 'parent_dataset_hashes': parent_hashes,
        'counts': counts, 'observed_entity_counts': observed, 'preprocessing_policy': policy,
        'fingerprint': parent_passport['fingerprint'], 'expression': parent_passport['expression'],
        'software': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
        'inherited_feature_software': parent_passport.get('software'),
        'script_sha256': sha(Path(__file__)), 'verification': verification,
        'model_source_modified': False, 'split_generated': False, 'training_or_prediction_run': False,
        'output_hashes': {str(p.relative_to(staging)): sha(p) for p in sorted(staging.rglob('*')) if p.is_file()},
    }
    write_json(staging / 'Material_Passport.json', passport)
    (staging / 'COMPLETE').write_text(sha(staging / 'Material_Passport.json') + '\n')
    staging.rename(output)
    return {'output': str(output), 'status': 'PASS', 'removed': int((~keep).sum()), 'counts': counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-abs-loewe', type=float, default=200.0)
    args = parser.parse_args()
    print(json.dumps(build(args.input, args.output, args.max_abs_loewe), ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
