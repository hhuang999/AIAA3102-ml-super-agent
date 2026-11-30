"""Format adaptation only: do not choose algorithms or use final labels to select them."""
from __future__ import annotations

import os
import random
import shutil
import re
from pathlib import Path

from .scan import IMAGE_SUFFIXES
from ..common import digest, inside_file, read_csv, read_json, write_csv, write_json


VALIDATION_POLICY = {
    'name': 'core_default',
    'status': 'provisional_pending_team_discussion',
    'adapter_resplits': False,
    'labeled_validation_visible_to_core': True,
    'note': '课程 train/val 均作为开发数据交给 Core，Adapter 保留原划分且不另切验证集；'
            'Core 默认自行安排内部验证，也可能将 val 并入开发训练数据。此为暂定默认，交付后须讨论。',
}
BOUNDARY = {
    'mode': 'separate_paths_on_assignment1_server',
    'status': 'provisional_pending_deployment_discussion',
    'os_enforced': False,
    'note': 'Core 只接收 task_dir；测试标签保存在其外的 Adapter 私有目录。当前同账号路径分离不是操作系统访问隔离。',
}


def _class(value, allowed):
    label = str(value)
    if label not in {str(c) for c in allowed}:
        raise ValueError(f'Class {label!r} outside declared classes')
    return label


def _read_split(source, fmt, config, features, target, allowed, ignored, split, trusted, id_column):
    """Return feature rows, optional truth, source IDs, and files to fingerprint."""
    if fmt == 'images':
        rel = Path(config['features'])
        directory = source / rel
        if rel.is_absolute() or len(rel.parts) != 1 or directory.is_symlink() or not directory.is_dir():
            raise ValueError('Expected a local image split directory')
        files = sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        files = [inside_file(source, p.relative_to(source)) for p in files]
        # Avoid leaking class order through the validation row index.
        random.Random(42).shuffle(files)
        relative = [p.relative_to(directory) for p in files]
        depths = {len(p.parts) for p in relative}
        if depths == {2}:
            labels = [_class(p.parts[0], allowed) for p in relative]
        elif depths == {1} and split == 'test':
            labels = None
        else:
            raise ValueError('Expected one class directory per class or a flat, unlabeled test directory')
        return [[p] for p in files], labels, [p.as_posix() for p in relative], files

    path = inside_file(source, config['features'])
    if fmt == 'csv':
        columns, rows = read_csv(path)
        labeled = target in columns
        if sorted(columns) != sorted([*features, *ignored] + ([target] if labeled else [])):
            raise ValueError('CSV input columns differ from declared features, target and ignored columns')
        id_column = id_column or next((c for c in ignored if c.casefold() == 'id'), None)
        ids = [r[id_column] for r in rows] if id_column else None
        if ids is not None and ('' in ids or len(set(ids)) != len(ids)):
            raise ValueError('Empty or repeated source IDs')
        return ([[r[k] for k in features] for r in rows],
                [_class(r[target], allowed) for r in rows] if labeled else None, ids, [path])

    if fmt != 'npy':
        raise ValueError('Supported input formats: csv, npy, images')
    import numpy as np
    x = np.load(path, allow_pickle=trusted)
    if x.ndim != 2 or x.shape[1] != len(features):
        raise ValueError('Feature shape differs from declared contract')
    def scalar(value):
        if value is None or isinstance(value, (float, np.floating)) and np.isnan(value):
            return ''
        if not isinstance(value, (str, int, float, bool, np.generic)):
            raise ValueError('Only scalar features are supported')
        return str(value)
    paths, labels = [path], None
    if config.get('labels'):
        yp = inside_file(source, config['labels'])
        y = np.load(yp, allow_pickle=False)
        if y.ndim != 1 or len(y) != len(x):
            raise ValueError('Feature/label shapes do not match')
        labels = [_class(v, allowed) for v in y]
        paths.append(yp)
    return [[scalar(v) for v in row] for row in x], labels, None, paths


def _ordered_blocks(rows, features, kind, column, fraction, seed):
    if column not in features:
        return None
    values = [row[features.index(column)] for row in rows]
    if '' in values or len(set(values)) < 2:
        return None
    groups = sorted(set(values))
    if kind == 'time':
        try:
            from decimal import Decimal, InvalidOperation
            times = {v: Decimal(v) for v in groups}
            if not all(t.is_finite() for t in times.values()):
                return None
        except InvalidOperation:
            from datetime import datetime
            try:
                times = {v: datetime.fromisoformat(v) for v in groups}
            except ValueError:
                return None
        try:
            groups.sort(key=times.get)
        except TypeError:
            return None
        # Distinct textual representations of the same instant must stay together.
        buckets = list(dict.fromkeys(times[v] for v in groups))
        if len(buckets) < 2:
            return None
        cut = set(buckets[-min(len(buckets)-1, max(1, round(len(buckets)*fraction))):])
        held = {v for v in groups if times[v] in cut}
    else:
        random.Random(seed).shuffle(groups)
        held = set(groups[:min(len(groups)-1, max(1, round(len(groups)*fraction)))])
    return [[i for i, v in enumerate(values) if v not in held], [i for i, v in enumerate(values) if v in held]]


def _holdout(data, seed, blocks=None):
    rows, labels, ids = data
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    rng, held = random.Random(seed), set()
    for indices in groups.values():
        rng.shuffle(indices)
        if len(indices) > 1:
            held.update(indices[:max(1, len(indices) // 5)])
    if blocks is None and not held:
        raise ValueError('Too few training examples for a validation holdout')
    def subset(indices):
        return ([rows[i] for i in indices], [labels[i] for i in indices],
                [ids[i] for i in indices] if ids is not None else None)
    indices = blocks if blocks is not None else ([i for i in range(len(rows)) if i not in held], sorted(held))
    return tuple(subset(block) for block in indices)


def prepare_task(spec_path, source_dir, task_dir, private_dir):
    spec = read_json(spec_path)
    version = spec.get('interface_version', '1.1')
    metric = spec.get('metric')
    if version not in ('0.1', '1.1') or metric not in ('accuracy', 'macro_f1', 'log_loss') or version == '0.1' and metric != 'accuracy':
        raise ValueError('Unsupported Core interface or classification metric')
    sample_name = 'sample_predictions.csv' if version == '1.1' else 'sample_submission.csv'
    if spec.get('validation_policy', 'core_default') != 'core_default':
        raise ValueError('Unsupported validation policy')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', spec['task_id']):
        raise ValueError('Unsafe task_id')
    features, target = spec['feature_columns'], spec['target']
    if not features or len(features) != len(set(features)) or target in features or 'id' in [target, *features]:
        raise ValueError('Feature/target/ID names must be distinct')
    ignored = spec.get('ignore_columns', [])
    if not isinstance(ignored, list) or not all(isinstance(c, str) for c in ignored) or len(ignored) != len(set(ignored)) or set(ignored) & {target, *features}:
        raise ValueError('ignore_columns must be distinct column names outside the features and target')
    allowed = spec['classes']
    if (not isinstance(allowed, list) or len(allowed) < 2 or len(allowed) != len(set(map(str, allowed)))
            or any(type(v) not in (int, str) or str(v) == '' for v in allowed)):
        raise ValueError('Declare at least two distinct nonempty class labels')
    classes = list(map(str, allowed))
    if metric == 'log_loss' and 'id' in classes:
        raise ValueError('Probability columns conflict with the ID column')
    if type(spec.get('trusted_pickle', False)) is not bool:
        raise ValueError('trusted_pickle must be an explicit boolean')
    choice = spec.get('final_choice', 'final' if version == '1.1' else 'best')
    if choice not in (('final',) if version == '1.1' else ('best', 'ensemble')):
        raise ValueError('Invalid final choice')
    source = Path(source_dir).resolve(strict=True)
    task, private = Path(task_dir).resolve(), Path(private_dir).resolve()
    if task.exists() or private.exists() or task.is_relative_to(private) or private.is_relative_to(task):
        raise ValueError('Task and private directories must be new and disjoint')
    if task.is_relative_to(source) or private.is_relative_to(source) or source.is_relative_to(task):
        raise ValueError('Source data and generated outputs must be separate')
    fmt, split_data, input_hashes = spec['input_format'], {}, {}
    for split in ('train', 'val', 'test'):
        if split == 'val' and split not in spec['splits']:
            continue
        rows, labels, ids, paths = _read_split(source, fmt, spec['splits'][split], features, target, allowed,
                                               ignored, split, spec.get('trusted_pickle', False), spec.get('id_column'))
        if not rows or split != 'test' and labels is None:
            raise ValueError(f'Empty split or missing required labels: {split}')
        split_data[split] = rows, labels, ids
        input_hashes.update({p.relative_to(source).as_posix(): digest(p) for p in paths})
    resplit = 'val' not in split_data
    kind, seed = spec.get('split_kind', 'random'), spec.get('seed', 42)
    if resplit:
        blocks = None
        if kind != 'random':
            blocks = _ordered_blocks(split_data['train'][0], features, kind, spec.get('split_column'), 0.2, seed)
            if blocks is None:
                raise ValueError('A grouped/chronological holdout needs the declared group/time column')
        split_data['train'], split_data['val'] = _holdout(split_data['train'], seed, blocks)
        if set(split_data['train'][1]) != set(classes):
            raise ValueError('The training holdout removes a declared class')
    data = task / 'data'
    data.mkdir(parents=True)
    private.mkdir(parents=True, mode=0o700)
    test_ids, bindings = [], {}
    for split, (rows, labels, ids) in split_data.items():
        records, mapping = [], []
        for index, row in enumerate(rows):
            ident = ids[index] if ids is not None and fmt != 'images' else f'{split}_{index:08d}'
            if fmt == 'images':
                original = row[0]
                relative = Path('assets') / split / (ident + original.suffix.lower())
                destination = data / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(original, destination)
                except OSError:
                    shutil.copyfile(original, destination)
                row = [relative.as_posix()]
                mapping.append({'id': ident, 'source': ids[index]})
            rec = {'id': ident, **dict(zip(features, row))}
            if split != 'test':
                rec[target] = labels[index]
            else:
                test_ids.append(ident)
            records.append(rec)
        if mapping:
            write_csv(private / f'{split}_source_ids.csv', ['id', 'source'], mapping)
        write_csv(data / f'{split}.csv', ['id', *features] + ([target] if split != 'test' else []), records)
        bindings['validation' if split == 'val' else split] = {
            'format': 'csv', 'path': f'{split}.csv', 'id': 'id', 'features': features,
            **({'label': target} if split == 'train' else {}),
            **({'file_features': ['file']} if fmt == 'images' else {})}
    labels = split_data['test'][1]
    if labels is not None:
        write_csv(private / 'test_labels.csv', ['id', target], [{'id': i, target: v} for i, v in zip(test_ids, labels)])
        (private / 'test_labels.csv').chmod(0o600)
    probability = metric == 'log_loss'
    columns = classes if probability else [target]
    sample = [{'id': i, **{c: 1 / len(classes) if probability else classes[0] for c in columns}} for i in test_ids]
    write_csv(data / sample_name, ['id', *columns], sample)
    # Bind external IDs/order in private metadata; image paths can contain the true class.
    templates = [source / name for name in ('sample_submission.csv', 'sample_predictions.csv') if (source / name).is_file()]
    if len(templates) > 1:
        raise ValueError('Ambiguous submission templates')
    mapping_sha = None
    if fmt == 'images' or templates:
        original_ids = split_data['test'][2] or test_ids
        external = sorted(original_ids) if fmt == 'images' else list(original_ids)
        source_columns = ['id', *columns]
        if templates:
            template = inside_file(source, templates[0].name)
            input_hashes[template.name] = digest(template)
            source_columns, source_rows = read_csv(template)
            if len(source_columns) != len(columns) + 1 or probability and source_columns[1:] != classes:
                raise ValueError('Submission columns disagree with the declared prediction encoding')
            external = [r[source_columns[0]] for r in source_rows]
            if fmt == 'images':
                # Match explicit source names, basenames, or stems only when unique.
                for names in (original_ids, [Path(i).name for i in original_ids], [Path(i).stem for i in original_ids]):
                    if len(set(names)) == len(names) and set(names) == set(external):
                        original_ids = names
                        break
            elif split_data['test'][2] is None and len(external) == len(test_ids):
                original_ids = external
        if (not all(external) or len(set(external)) != len(test_ids) or len(external) != len(test_ids)
                or set(original_ids) != set(external)):
            raise ValueError('Cannot uniquely align the submission template to test features')
        by_source = dict(zip(original_ids, test_ids))
        write_json(private / 'submission_map.json', {'model_columns': ['id', *columns], 'source_columns': source_columns,
                                                    'rows': [[by_source[o], o] for o in external]})
        mapping_sha = digest(private / 'submission_map.json')
    if version == '1.1':
        import yaml
        contract = {'version': 1, 'course_contract': True, 'metric': metric, 'classes': classes, 'sample': sample_name,
                    'encoding': 'probability' if probability else 'label', 'modality': spec['modality'],
                    'validation': {'format': 'csv', 'path': 'val.csv', 'id': 'id', 'label': target},
                    'inference_inputs': ['val.csv', 'test.csv', sample_name] + (['assets/val', 'assets/test'] if fmt == 'images' else []),
                    'input_bindings': bindings, 'split_kind': spec.get('split_kind', 'random')}
        if kind in ('group', 'time'):
            rows, _, val_ids = split_data['val']
            blocks = _ordered_blocks(rows, features, kind, spec.get('split_column'), 0.5, seed)
            if blocks:
                ids = val_ids if val_ids is not None and fmt != 'images' else [f'val_{i:08d}' for i in range(len(rows))]
                contract['validation_blocks'] = [[ids[i] for i in block] for block in blocks]
        (task / 'task.yaml').write_text(yaml.safe_dump(contract, sort_keys=False, allow_unicode=True), encoding='utf-8')
    desc = (f"# Classification task\n\n{spec['objective']}\n\nClasses: {classes}. Target: {target}.\n"
            f"Features: {', '.join(features)}. Ignore IDs as features.\n"
            "Fit models and preprocessing on train.csv; use only training-internal splits for early stopping. "
            "Produce validation and test predictions in the sample format.\n"
            f"Metric: {metric}; {'lower' if probability else 'higher'} is better. "
            f"Preserve all test IDs in {sample_name} order.\n")
    desc += ('Read ./data; save ./out/predictions.csv and ./out/val_predictions.csv.\n' if version == '1.1'
             else 'Read ./input; save submission/submission.csv.\n')
    (task / 'description.md').write_text(desc, encoding='utf-8', newline='\n')
    public_hashes = {p.relative_to(task).as_posix(): digest(p) for p in sorted(task.rglob('*'), key=lambda p: p.relative_to(task).as_posix()) if p.is_file()}
    validation_policy = VALIDATION_POLICY if version == '0.1' else {
        'name': 'course_holdout', 'adapter_resplits': resplit, 'labeled_validation_visible_to_core': True,
        'source': ('stratified' if kind == 'random' else kind) + '_from_train' if resplit else 'designated_validation', 'candidate_validation_view': 'features_only'}
    manifest = {
        'schema_version': '0.1', 'core_interface_version': version, 'prediction_template': 'data/' + sample_name,
        'task': {'task_id': spec['task_id'], 'modality': spec['modality'], 'target': target, 'classes': allowed,
                 'feature_columns': features, 'metric': {'name': metric, 'higher_is_better': not probability},
                 'rows': {s: len(rows) for s, (rows, _, _) in split_data.items()}},
        'policy': {'validation': validation_policy, 'test_label_boundary': BOUNDARY, 'final_choice': choice,
                   'delivery_mode': 'full_script', 'cost_control_owner': 'external_team_module'},
        'source_hashes': input_hashes, 'spec_sha256': digest(spec_path), 'public_hashes': public_hashes,
        'private_labels_sha256': digest(private / 'test_labels.csv') if labels is not None else None,
        'submission_map_sha256': mapping_sha, 'formal_evaluation_eligible': False}
    write_json(private / 'manifest.json', manifest)
    return manifest


def verify_inputs(task_dir, private_dir):
    task, private = Path(task_dir).resolve(strict=True), Path(private_dir).resolve(strict=True)
    if private.is_relative_to(task) or task.is_relative_to(private):
        raise ValueError('Private and public directories overlap')
    m = read_json(private / 'manifest.json')
    paths = [p for p in task.rglob('*') if p.is_file() or p.is_symlink()]
    if any(p.is_symlink() for p in task.rglob('*')):
        raise ValueError('Public task contains a symlink')
    if set(m['public_hashes']) != {p.relative_to(task).as_posix() for p in paths}:
        raise ValueError('Public task files changed')
    if any(digest(inside_file(task, p)) != sha for p, sha in m['public_hashes'].items()):
        raise ValueError('Public task hash mismatch')
    if m.get('submission_map_sha256') is not None and digest(inside_file(private, 'submission_map.json')) != m['submission_map_sha256']:
        raise ValueError('Private submission mapping changed')
    if m.get('private_labels_sha256') is not None and digest(inside_file(private, 'test_labels.csv')) != m['private_labels_sha256']:
        raise ValueError('Private label hash mismatch')
    return m
