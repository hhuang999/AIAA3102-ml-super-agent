from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError(f'Nonfinite JSON value: {value}')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=invalid)


from contextlib import contextmanager


@contextmanager
def job_lock(path):
    """Nonblocking, process-scoped exclusion. The kernel releases the lock after a crash."""
    with Path(path).open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("Another writer is active for this run") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Another writer is active for this run") from exc
        yield stream


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError('Missing or duplicate CSV columns')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Malformed CSV row')
    return fields, rows


def write_csv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)


def inside_file(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('File must be a relative path without parent traversal')
    path = root / rel
    if any(p.is_symlink() for p in (path, *path.parents) if p != root and p.is_relative_to(root)):
        raise ValueError('Symlinks are not accepted')
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing or out-of-bound file: {relative}')
    return path


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def class_label(value, classes):
    # Old integer specs accepted 1.0 as 1. String domains keep exact spellings.
    if str(value) in {str(c) for c in classes}:
        return str(value)
    if all(type(c) is int for c in classes):
        try:
            number = float(value)
            if number.is_integer() and int(number) in classes:
                return str(int(number))
        except (ValueError, TypeError, OverflowError):
            pass
    raise ValueError(f'Predicted class {value!r} is outside the declared class domain')


def valid_score(value, metric):
    return finite_number(value) and value >= 0 and (metric == 'log_loss' or value <= 1)


def evaluate_rows(predictions, labels, classes, metric):
    if metric == 'log_loss':
        index = {str(c): i for i, c in enumerate(classes)}
        return -sum(math.log(max(1e-15, predictions[i][index[y]])) for i, y in labels.items()) / len(labels)
    correct = sum(predictions[i] == y for i, y in labels.items())
    if metric == 'accuracy':
        return correct / len(labels)
    if metric == 'macro_f1':
        scores = []
        for label in map(str, classes):
            true_pos = sum(predictions[i] == y == label for i, y in labels.items())
            denominator = sum(y == label for y in labels.values()) + sum(y == label for y in predictions.values())
            scores.append(2 * true_pos / denominator if denominator else 0.0)
        return sum(scores) / len(scores)
    raise ValueError(f'Unknown classification metric: {metric}')


def validate_predictions(path, sample_path, target, classes):
    columns, rows = read_csv(path)
    sample_columns, sample = read_csv(sample_path)
    probability = sample_columns == ['id', *map(str, classes)]
    if columns != sample_columns or not (probability or columns == ['id', target]):
        raise ValueError('Prediction columns/order differ from prediction template')
    ids = [r['id'] for r in rows]
    expected = [r['id'] for r in sample]
    if any(not i for i in ids) or len(ids) != len(set(ids)) or len(expected) != len(set(expected)):
        raise ValueError('Empty or duplicate IDs')
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError('Prediction IDs do not exactly cover final inputs')
    result = {}
    for row in rows:
        if probability:
            values = tuple(float(row[c]) for c in sample_columns[1:])
            if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values) or abs(sum(values) - 1) > 1e-5:
                raise ValueError('Invalid probability row')
            result[row['id']] = values
        else:
            result[row['id']] = class_label(row[target], classes)
    return result
