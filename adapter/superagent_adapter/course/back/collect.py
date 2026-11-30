"""Validate and seal the preselected Core output before any final-label evaluation."""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from contextlib import closing
from ..common import job_lock

from ..common import class_label, evaluate_rows, valid_score, digest, finite_number, inside_file, read_csv, read_json, validate_predictions, write_json
from ..front.prepare import verify_inputs
from .consistency import check_summary
from .core11 import collect_core11
from .. import submission



def _copy_tree(source, destination):
    source = Path(source)
    if source.is_symlink() or not source.is_dir():
        raise ValueError('Artifact source must be a real directory')
    for p in source.rglob('*'):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError('Artifact contains a symlink or special file')
    shutil.copytree(source, destination)


def _validate_ensemble(core, task, target, classes):
    """Local v0.1 fixture schema; validate against the peer's first real sample later."""
    members = read_json(inside_file(core, 'ensemble/members.json'))
    if isinstance(members, dict):
        members = members.get('members')
    if not isinstance(members, list) or len(members) < 2:
        raise ValueError('Ensemble members must be a list of at least two nodes')
    script = inside_file(core, 'ensemble/ensemble.py').read_text(encoding='utf-8')
    if not script.strip():
        raise ValueError('Ensemble reconstruction script is empty')
    indexed = {}
    top = core / 'top_solution'
    if top.is_symlink() or not top.is_dir():
        raise ValueError('Ensemble member solution directory is missing')
    for directory in top.iterdir():
        if directory.is_symlink():
            raise ValueError('Ensemble member directory is a link')
        if directory.is_dir():
            node = inside_file(directory, 'node_id.txt').read_text(encoding='utf-8').strip()
            if not node or node in indexed:
                raise ValueError('Duplicate or missing top-solution node ID')
            indexed[node] = directory
    seen, weight_total = set(), 0.
    for member in members:
        if not isinstance(member, dict) or not isinstance(member.get('node_id'), str):
            raise ValueError('Each ensemble member must declare node_id')
        node = member['node_id']
        weight, score = member.get('weight'), member.get('validation_score')
        if node in seen or node not in indexed or not finite_number(weight) or weight < 0:
            raise ValueError('Invalid/duplicate/unavailable ensemble member or weight')
        if not finite_number(score) or not 0 <= score <= 1:
            raise ValueError('Invalid ensemble member validation accuracy')
        directory = indexed[node]
        actual = float(inside_file(directory, 'metric.txt').read_text(encoding='utf-8').strip())
        if not math.isfinite(actual) or abs(actual-score) > 1e-12:
            raise ValueError('Ensemble member score does not match its solution')
        if not inside_file(directory, 'solution.py').read_text(encoding='utf-8').strip():
            raise ValueError('Missing ensemble member full solution')
        validate_predictions(inside_file(directory, 'submission.csv'), task/'data/sample_submission.csv', target, classes)
        seen.add(node)
        weight_total += weight
    if not math.isfinite(weight_total) or weight_total <= 0:
        raise ValueError('Ensemble total weight must be positive and finite')


def _restore_delivery(run, private):
    directory = run / 'delivery'
    evidence = read_json(inside_file(directory, '.collection-receipt.json'))
    if (evidence['provenance']['task_manifest_sha256'] != digest(private / 'manifest.json')
            or evidence['provenance']['launch_sha256'] != digest(run / 'adapter/launch.json')):
        raise ValueError('Collected outputs belong to a different launch or task')
    sealed = evidence['collection']['files_sha256']
    for name, checksum in sealed.items():
        if digest(inside_file(directory, name)) != checksum:
            raise ValueError('Sealed delivery artifact changed')
    collection_path = run / 'adapter/collection.json'
    evidence_path = run / 'adapter/evidence.json'
    if not collection_path.exists():
        write_json(collection_path, evidence['collection'])
    elif read_json(collection_path) != evidence['collection']:
        raise ValueError('Collection record changed after sealing')
    if evidence_path.exists():
        existing = read_json(evidence_path)
        if existing['collection'] != evidence['collection'] or existing['provenance'] != evidence['provenance']:
            raise ValueError('Evidence differs from sealed delivery')
        return existing
    write_json(evidence_path, evidence)
    return evidence


def _published_core(core):
    """Follow only the Core-owned, one-hop pointer to a complete version of this run."""
    final = core / 'final'
    if not final.is_symlink():
        return core, {}, None
    target = Path(os.readlink(final))
    if (len(target.parts) != 3 or target.parts[0] != 'submissions' or target.parts[2] != 'final'
            or not target.parts[1].startswith('version-')):
        raise ValueError('Invalid course publication pointer')
    if any(p.is_symlink() for p in (core / 'submissions', final.resolve().parent, core / target.parent, core / target)):
        raise ValueError('Linked component inside course version')
    bundle = core / target.parent
    sealed = read_json(inside_file(bundle, 'manifest.json'))
    actual = set()
    for path in bundle.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('Unexpected linked or special file in course publication')
        if path.is_file() and path != bundle / 'manifest.json':
            actual.add(path.relative_to(bundle).as_posix())
    if actual != set(sealed):
        raise ValueError('Course publication file list differs from its manifest')
    for name, checksum in sealed.items():
        if digest(inside_file(bundle, name)) != checksum:
            raise ValueError('Course publication changed after commit')
    return bundle, read_json(inside_file(bundle, 'status.json')), sealed


def collect_result(task_dir, private_dir, run_dir):
    run = Path(run_dir).resolve()
    with job_lock(run / 'adapter/collection.guard'):
        if (run / 'delivery').exists():
            if read_json(Path(private_dir) / 'manifest.json').get('core_interface_version', '0.1') != '1.1':
                raise ValueError('Collected legacy outputs are immutable; use a new run')
            return _restore_delivery(run, Path(private_dir))
        with tempfile.TemporaryDirectory(prefix='.collection-', dir=run) as temporary:
            destination = Path(temporary) / 'delivery'
            return _collect_result(task_dir, private_dir, run, destination)


def _collect_result(task_dir, private_dir, run_dir, destination):
    task, private, run = Path(task_dir).resolve(), Path(private_dir).resolve(), Path(run_dir).resolve()
    m = verify_inputs(task, private)
    launch = read_json(run / 'adapter/launch.json')
    if launch['task_manifest_sha256'] != digest(private / 'manifest.json') or launch['final_choice'] != m['policy']['final_choice']:
        raise ValueError('Launch contract changed after Core started')
    if launch['state'] == 'running':
        if not launch.get('writer_guard') or not (run / 'adapter/writer.guard').is_file():
            raise ValueError('Cannot finalize while the Core process is running')
        with job_lock(run / 'adapter/writer.guard'):
            if os.name != 'nt' and launch.get('pid'):
                try:
                    os.killpg(launch['pid'], 0)
                except ProcessLookupError:
                    pass
                else:
                    raise ValueError('Core process group is still running')
            elif os.name == 'nt':
                raise ValueError('Cannot verify interrupted Core process group on this platform')
            launch.update(state='interrupted', interrupted=True, returncode=-1)
            write_json(run / 'adapter/launch.json', launch)
    runtime = None
    if launch.get('runtime_sha256'):
        runtime_path = inside_file(run / 'adapter', 'runtime.json')
        if digest(runtime_path) != launch['runtime_sha256']:
            raise ValueError('Runtime snapshot changed after launch')
        runtime = read_json(runtime_path)
    destination.mkdir()
    core = run / 'core'
    result_core, snapshot, sealed_files = _published_core(core)
    issues, status, summary = [], None, {}
    supported = False
    try:
        if snapshot:
            status = read_json(inside_file(core, 'status.json')) if (core / 'status.json').is_file() else {'status': 'running'}
            status.update(snapshot)
        else:
            status = read_json(inside_file(core, 'status.json'))
        if not isinstance(status, dict) or status.get('interface_version') != m.get('core_interface_version', '0.1'):
            raise ValueError('Unsupported/missing Core interface version')
        if status.get('status') not in ('running', 'success', 'no_valid_solution', 'failed'):
            raise ValueError('Unknown Core status')
        if status.get('higher_is_better') is not m['task']['metric']['higher_is_better']:
            raise ValueError('Core metric direction differs from task contract')
        score_key = 'best_score' if status['interface_version'] == '1.1' else 'best_metric'
        if status.get(score_key) is not None and not finite_number(status[score_key]):
            raise ValueError('Invalid Core validation metric')
        supported = True
    except (ValueError, OSError, TypeError) as exc:
        issues.append(f'Core status unavailable or invalid: {exc}')
        status = None
    try:
        summary = read_json(inside_file(core, 'report/run_summary.json'))
        if not isinstance(summary, dict):
            raise ValueError('Core summary must be an object')
    except (ValueError, OSError, TypeError) as exc:
        summary = {}
        issues.append(f'Core report summary unavailable: {exc}')
    valid, artifacts, solution_mode = False, False, 'full_script'
    selected_result = None
    partial = launch['returncode'] != 0 or (status or {}).get('status') != 'success'
    choice = launch['final_choice']
    try:
        if not supported:
            raise ValueError('Do not accept artifacts under an invalid interface/status')
        if status['status'] == 'no_valid_solution':
            raise ValueError('Core declared no valid solution')
        if status['interface_version'] == '1.1':
            selected_result, artifacts, solution_mode = collect_core11(
                result_core, destination, status, partial, task / m['prediction_template'],
                m['task']['target'], m['task']['classes'], m['task']['metric']['name'], sealed_files=sealed_files)
            if selected_result['source'] == 'best_partial':
                issues.append('Finalization incomplete; preserved the validated best single solution as a partial result')
            if not artifacts:
                issues.append('No saved model artifacts; full member scripts are required, inference-only is unverified')
        else:
            if not status.get('best_node_id') or not finite_number(status.get('best_metric')):
                raise ValueError('No identified, validated best node')
            if not 0 <= status['best_metric'] <= 1:
                raise ValueError('Accuracy must lie in [0, 1]')
            node = inside_file(core, 'best_solution/node_id.txt').read_text(encoding='utf-8').strip()
            score = float(inside_file(core, 'best_solution/metric.txt').read_text(encoding='utf-8').strip())
            if node != str(status['best_node_id']) or not math.isfinite(score) or abs(score-status['best_metric']) > 1e-12:
                raise ValueError('Best node/metric files disagree with status')
            solution = inside_file(core, 'best_solution/solution.py')
            if not solution.read_text(encoding='utf-8').strip():
                raise ValueError('Empty full solution script')
            prediction = 'best_submission/submission.csv' if choice == 'best' else 'ensemble/submission.csv'
            pp = inside_file(core, prediction)
            validate_predictions(pp, task / 'data/sample_submission.csv', m['task']['target'], m['task']['classes'])
            if choice == 'ensemble':
                if status.get('ensemble_available') is not True:
                    raise ValueError('Preselected ensemble unavailable; do not switch based on test results')
                _validate_ensemble(core, task, m['task']['target'], m['task']['classes'])
                _copy_tree(core / 'ensemble', destination / 'ensemble')
                _copy_tree(core / 'top_solution', destination / 'top_solution')
                solution_mode = 'full_member_scripts_plus_ensemble'
            _copy_tree(core / 'best_solution', destination / 'best_solution')
            shutil.copyfile(pp, destination / 'predictions.csv')
            model_dir = destination / 'best_solution/artifacts'
            artifacts = model_dir.is_dir() and any(p.is_file() for p in model_dir.rglob('*'))
            if bool(status.get('best_has_artifacts')) != artifacts:
                issues.append('Core artifact-presence flag disagrees with the collected files')
            if not artifacts:
                issues.append('No saved model artifacts; delivery uses the full training/prediction script per interface default')
        if m.get('submission_map_sha256'):
            external = destination / 'predictions.csv'
            internal = destination / 'model_predictions.csv'
            external.replace(internal)
            shutil.copyfile(inside_file(private, 'submission_map.json'), destination / 'submission_map.json')
            shutil.copyfile(submission.__file__, destination / 'restore_submission.py')
            submission.restore(internal, external, read_json(destination / 'submission_map.json'))
        valid = True
    except (ValueError, FileNotFoundError, TypeError) as exc:
        issues.append(f'Selected solution unavailable: {exc}')
    partial = launch['returncode'] != 0 or (status or {}).get('status') != 'success'
    if partial:
        issues.append('Core did not finish with normal success; any valid output is a partial result')
    # These fixed schema sections are the only Core prose sent to the report builder.
    summary_keys = ('task','run','best','score_timeline','branches','actions','key_events','top_solutions','ensemble','final','control','diagnostics','failures','resources')
    summary = {k:summary[k] for k in summary_keys if k in summary}
    consistency = check_summary(status, summary, selected_result)
    if consistency['status'] == 'conflict':
        issues.append('Core summary conflicts with verified best node/metric; exclude it from report conclusions')
    for name in ('logs', 'report'):
        if (core / name).exists():
            try:
                _copy_tree(core / name, destination / ('core_' + name))
            except (ValueError, OSError) as exc:
                issues.append(f'Could not preserve Core {name}: {exc}')
    front_calls = private.parent / 'front/logs/llm_calls.jsonl'
    if front_calls.is_file() and not front_calls.is_symlink():
        (destination / 'front_logs').mkdir()
        shutil.copyfile(front_calls, destination / 'front_logs/llm_calls.jsonl')
    ledger_path = private.parent / 'operations.sqlite'
    if ledger_path.is_file():
        with closing(sqlite3.connect(ledger_path.as_uri() + '?mode=ro', uri=True)) as source:
            with closing(sqlite3.connect(destination / 'operations.sqlite')) as backup:
                source.backup(backup)
        from superagent.billing import UsageLedger
        from superagent.llm.ledger import Ledger
        logs = destination / 'core_logs'
        logs.mkdir(exist_ok=True)
        UsageLedger(logs, task=m['task']['task_id'], source=Ledger(destination / 'operations.sqlite'))
    sealed = {p.relative_to(destination).as_posix():digest(p) for p in destination.rglob('*') if p.is_file()}
    collection = {'valid_solution': valid, 'partial': partial, 'issues': issues,
                  'final_choice':choice, 'selected_result':selected_result, 'saved_model_artifacts_present':artifacts,
                  'solution_mode':solution_mode,
                  'inference_only_verified':bool(valid and (selected_result or {}).get('members_reloaded_and_verified')),
                  'full_script_replay_verified':False, 'combination_replay_verified':False, 'core_returncode':launch['returncode'],
                  'execution_kind':launch['execution_kind'], 'files_sha256':sealed}
    evidence = {'schema_version':'0.1', 'task':m['task'], 'policy':m['policy'], 'core_status':status,
                'core_summary':summary, 'collection':collection, 'consistency':consistency,
                'evaluation':{'status':'not_requested' if valid else 'unavailable','test_accuracy':None},
                'provenance':{'task_manifest_sha256':digest(private/'manifest.json'),
                              'launch_sha256':digest(run/'adapter/launch.json'),
                              'runtime_sha256':launch.get('runtime_sha256'), 'runtime_snapshot':runtime,
                              'execution_kind':launch['execution_kind'], 'formal_evaluation_eligible':False}}
    write_json(destination / '.collection-receipt.json', evidence)
    destination.rename(run / 'delivery')
    write_json(run / 'adapter/collection.json', collection)
    write_json(run / 'adapter/evidence.json', evidence)
    return evidence


def evaluate_final(task_dir, private_dir, run_dir):
    """Commit a score once, or recover its evidence update without scoring again."""
    task, private, run = Path(task_dir).resolve(), Path(private_dir).resolve(), Path(run_dir).resolve()
    if (run / 'core/final').is_symlink():
        with job_lock(run / 'adapter/evaluation.guard'):
            return _evaluate_final_locked(task, private, run)
    lock = run / 'adapter/final-evaluation.lock'
    try:
        handle = lock.open('x', encoding='utf-8')
    except FileExistsError:
        raise ValueError('Final evaluation lock exists; another evaluator or an interrupted process must be checked first') from None
    try:
        with handle:
            handle.write(f'pid={os.getpid()}\n')
            handle.flush()
            return _evaluate_final_locked(task, private, run)
    finally:
        lock.unlink()


def _evaluate_final_locked(task, private, run):
    m = verify_inputs(task, private)
    if m.get('private_labels_sha256') is None:
        raise ValueError('This task has no final test labels')
    metric = m['task']['metric']['name']
    evidence = read_json(run / 'adapter/evidence.json')
    if evidence['evaluation']['status'] != 'not_requested':
        raise ValueError('Final score is already recorded; do not silently reevaluate')
    if not evidence['collection']['valid_solution']:
        raise ValueError('No verified selected prediction to evaluate')
    if evidence['provenance']['task_manifest_sha256'] != digest(private / 'manifest.json'):
        raise ValueError('Task manifest changed after collection')
    collection_path = inside_file(run / 'adapter', 'collection.json')
    if read_json(collection_path) != evidence['collection']:
        raise ValueError('Collection record differs from the evaluation evidence')
    for rel, sha in evidence['collection']['files_sha256'].items():
        if digest(inside_file(run / 'delivery', rel)) != sha:
            raise ValueError('Sealed delivery artifact changed')
    source_name = 'model_predictions.csv' if m.get('submission_map_sha256') else 'predictions.csv'
    predictions = validate_predictions(run/'delivery'/source_name, task/m.get('prediction_template', 'data/sample_submission.csv'), m['task']['target'], m['task']['classes'])
    binding = {'selected_before_scoring':True, 'final_choice':evidence['collection']['final_choice'],
               'predictions_sha256':digest(run/'delivery/predictions.csv'),
               'task_manifest_sha256':digest(private/'manifest.json'),
               'collection_sha256':digest(collection_path),
               'execution_kind':evidence['provenance']['execution_kind'], 'rows':len(predictions)}
    marker = run / 'adapter/final-evaluation.json'
    if marker.exists() or marker.is_symlink():
        evaluation = read_json(inside_file(run / 'adapter', 'final-evaluation.json'))
        if (not isinstance(evaluation, dict) or evaluation.get('status') != 'evaluated'
                or any(evaluation.get(k) != v for k, v in binding.items())
                or evaluation.get('selected_before_scoring') is not True
                or type(evaluation.get('rows')) is not int or evaluation['rows'] <= 0
                or evaluation.get('metric', 'accuracy') != metric
                or not valid_score(evaluation.get('test_score', evaluation.get('test_accuracy')), metric)
                or (metric == 'accuracy' and (type(evaluation.get('correct')) is not int
                    or not 0 <= evaluation['correct'] <= evaluation['rows']
                    or not valid_score(evaluation.get('test_accuracy'), metric)
                    or abs(evaluation['test_accuracy'] - evaluation['correct']/evaluation['rows']) > 1e-12
                    or evaluation.get('test_score', evaluation['test_accuracy']) != evaluation['test_accuracy']))):
            raise ValueError('Committed evaluation record is invalid or belongs to different evidence')
        # The score was committed before the evidence write failed. Reuse it verbatim.
        evidence['evaluation'] = evaluation
        write_json(run / 'adapter/evidence.json', evidence)
        return evidence
    fields, labels = read_csv(private / 'test_labels.csv')
    target = m['task']['target']
    if fields != ['id', target] or len(labels) != len(predictions) or len({r['id'] for r in labels}) != len(labels):
        raise ValueError('Private labels are not uniquely aligned')
    if set(predictions) != {r['id'] for r in labels}:
        raise ValueError('Final label IDs differ from predictions')
    classes = m['task']['classes']
    truth = {r['id']: class_label(r[target], classes) for r in labels}
    score = evaluate_rows(predictions, truth, classes, metric)
    evaluation = {'status': 'evaluated', 'metric': metric, 'test_score': score, **binding}
    if metric == 'accuracy':
        evaluation.update(test_accuracy=score, correct=sum(predictions[i] == y for i, y in truth.items()))
    evidence['evaluation'] = evaluation
    write_json(marker, evaluation)
    write_json(run / 'adapter/evidence.json', evidence)
    return evidence
