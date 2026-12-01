"""Small paid course-UI run and independent package reload (Linux server/WSL)."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.reader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True, help='A new, dedicated directory')
    parser.add_argument('--max-steps', type=int, default=2, help='Candidate limit for the synthetic task')
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error('--max-steps must be positive')
    workspace = args.workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[3]
    raw = workspace / 'synthetic'
    raw.mkdir()
    x, y = make_classification(n_samples=768, n_features=8, n_informative=6, n_classes=3,
                               n_clusters_per_class=1, weights=[.62, .26, .12], random_state=1201)
    table = pd.DataFrame(x, columns=[f'x{i}' for i in range(x.shape[1])])
    table['label'] = y
    for split, part in [('train', table.iloc[:480]), ('val', table.iloc[480:640]), ('test', table.iloc[640:])]:
        part.to_csv(raw / f'{split}.csv', index=False)
    (raw / 'README.md').write_text('Predict the class label from eight measurements. '
                                   'The designated evaluation metric is macro F1.', encoding='utf-8')
    env = dict(os.environ, SUPERAGENT_PYTHON=sys.executable)
    started = time.monotonic()
    with (workspace / 'course_ui.log').open('w') as log:
        subprocess.run(['bash', 'adapter/scripts/course_ui.sh', '--folder', str(raw), '--workspace',
                        str(workspace / 'jobs'), '--core-config', 'core/configs/course_final_19cny.yaml',
                        '--yes', '--max-steps', str(args.max_steps), '--time-limit-secs', '420', '--parallel', '1',
                        '--num-cpus', '4'], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.monotonic() - started
    job, = (workspace / 'jobs' / raw.name).iterdir()
    run = job / 'run'
    outcome = json.loads((run / 'adapter/outcome.json').read_text())
    status = json.loads((run / 'core/status.json').read_text())
    assert outcome['core']['state'] == 'success' and 1 <= status['num_nodes'] <= args.max_steps
    assert outcome['evaluation']['metric'] == 'f1_macro'
    inputs = workspace / 'inputs'
    inputs.mkdir()
    for name in ('val_features.csv', 'test.csv', 'sample_predictions.csv'):
        shutil.copyfile(job / 'task' / 'data' / name, inputs / name)
    package = workspace / 'delivery'
    shutil.copytree(run / 'delivery', package)
    expected = read_rows(package / 'predictions.csv')
    ids = [r[0] for r in read_rows(inputs / 'sample_predictions.csv')[1:]]
    assert [r[0] for r in expected[1:]] == ids and len(set(ids)) == len(ids) == 128
    score = f1_score(y[640:], [int(r[1]) for r in expected[1:]], average='macro')
    assert abs(score - outcome['evaluation']['test_score']) < 1e-12
    accounting = json.loads((run / 'core/logs/accounting.json').read_text())
    assert 0 < accounting['known_cost'] <= accounting['known_cost'] + accounting['risk_reserve'] <= 19
    # Move both sources made by this check. The model receives only package files and fresh input copies.
    raw.rename(workspace / 'raw.offline')
    job.rename(workspace / 'job.offline')
    assert not raw.exists() and not run.exists()
    output = workspace / 'reloaded'
    inference_env = env.copy()
    inference_env.pop('PYTHONPATH', None)
    subprocess.run([sys.executable, str(package / 'predict.py'), '--data-dir', str(inputs),
                    '--output-dir', str(output)], cwd=workspace, env=inference_env, check=True)
    replay = output / 'predictions.csv'
    assert read_rows(replay) == expected
    summary = {'course_ui_seconds': round(elapsed, 2), 'num_nodes': status['num_nodes'],
               'ok_nodes': status['num_ok_nodes'], 'final_kind': status['final_kind'],
               'validation_score': status['final_validation_score'], 'synthetic_test_macro_f1': score,
               'sample_ids_in_order': len(ids), 'all_predictions_match': True,
               'frozen_sha256': hashlib.sha256((package / 'predictions.csv').read_bytes()).hexdigest(),
               'reloaded_sha256': hashlib.sha256(replay.read_bytes()).hexdigest(),
               'known_cost_cny': accounting['known_cost'], 'risk_reserve_cny': accounting['risk_reserve']}
    (workspace / 'acceptance.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
