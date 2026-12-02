"""Interactive page: folder scan, spec writing, and one offline run from folder to file list."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from superagent_adapter.course import interactive
from superagent_adapter.course.common import read_json, write_csv
from superagent_adapter.course.front.prepare import prepare_task
from superagent_adapter.course.front.scan import scan_folder, split_of
from superagent_adapter.course.front.spec_writer import build_spec, heuristic_draft, llm_draft, llm_prompt
from superagent_adapter.course.runner import launch_core
from .test_core11 import FIXTURE11, offline_environment


def csv_folder(root, *, with_id=False):
    root.mkdir(parents=True)
    for split in ('train', 'val', 'test'):
        rows = [{'label': i % 2, 'score': (i // 2) % 2, 'text': f'{split} row {i}'} for i in range(12)]
        fields = ['label', 'score', 'text']
        if with_id:
            fields = ['id', *fields]
            rows = [{'id': f'r{i}', **r} for i, r in enumerate(rows)]
        write_csv(root / f'{split}.csv', fields, rows)
    (root / 'README.md').write_text('Predict the label of each row (1 or 0).\n', encoding='utf-8')
    return root


def npy_folder(root):
    root.mkdir(parents=True)
    for split in ('train', 'val', 'test'):
        x = np.array([['a', 1], ['b', 2], ['c', 3], ['d', 4]], dtype=object)
        np.save(root / f'C_{split}.npy', x)
        np.save(root / f'y_{split}.npy', np.array([0, 1, 0, 1]))
    (root / 'Readme.md').write_text('Use `train`, `val` and `test`. Columns are `colour`, `size`.\n', encoding='utf-8')
    return root


def test_split_names():
    assert split_of('C_train.npy') == 'train'
    assert split_of('y_val.npy') == 'val'
    assert split_of('validation.csv') == 'val'
    assert split_of('test.csv') == 'test'
    assert split_of('train_val.csv') is None
    assert split_of('README.md') is None


def test_scan_reads_no_test_labels(tmp_path):
    csv_profile = scan_folder(csv_folder(tmp_path / 'csv'))
    test_csv = next(f for f in csv_profile['files'] if f['name'] == 'test.csv')
    assert 'sample_rows' not in test_csv and 'low_cardinality_values' not in test_csv
    assert test_csv['rows'] == 12
    npy_profile = scan_folder(npy_folder(tmp_path / 'npy'), trusted_pickle=True)
    test_y = next(f for f in npy_profile['files'] if f['name'] == 'y_test.npy')
    assert 'values' not in test_y
    assert next(f for f in npy_profile['files'] if f['name'] == 'y_train.npy')['values'] == {'0': 2, '1': 2}


def test_record_sidecars_never_reach_spec_prompt_or_core_inputs(tmp_path):
    from superagent.contract import load_spec

    folder = csv_folder(tmp_path / 'raw')
    marker = 'NONPUBLIC_ROW_8349'
    (folder / '00_y_val.txt').write_text(marker, encoding='utf-8')
    (folder / 'test_labels.json').write_text(json.dumps({'description': marker}), encoding='utf-8')
    (folder / 'train_answers.md').write_text(marker, encoding='utf-8')
    (folder / 'test.txt').write_text(marker, encoding='utf-8')
    (folder / 'info.json').write_text(json.dumps({'num_classes': 2, 'test_labels': [marker],
                                                 'records': [{'label': marker}]}), encoding='utf-8')
    (folder / 'test_instructions.txt').write_text('Primary metric: balanced accuracy.', encoding='utf-8')
    profile = scan_folder(folder)
    assert 'test_labels.json' in {file['name'] for file in profile['files']}
    assert json.loads(profile['docs']['info.json']) == {'num_classes': 2}
    draft = heuristic_draft(profile)
    prompt = llm_prompt(profile, draft)
    assert marker not in prompt and 'Primary metric: balanced accuracy.' in prompt
    spec, problems = build_spec(draft, profile)
    assert not problems and spec['metric'] == 'balanced_accuracy'
    (tmp_path / 'spec.json').write_text(json.dumps(spec), encoding='utf-8')
    task = tmp_path / 'task'
    prepare_task(tmp_path / 'spec.json', folder, task, tmp_path / 'private')
    contract = load_spec(task, task / 'data')
    assert marker not in contract.prompt
    for path in task.rglob('*'):
        if path.is_file():
            assert marker.encode() not in path.read_bytes(), path


def test_rule_spec_for_csv_with_id_column_prepares(tmp_path):
    folder = csv_folder(tmp_path / 'raw', with_id=True)
    profile = scan_folder(folder)
    spec, problems = build_spec(heuristic_draft(profile), profile)
    assert problems == []
    assert spec['target'] == 'label'
    assert spec['ignore_columns'] == ['id']
    assert spec['feature_columns'] == ['score', 'text']
    assert spec['classes'] == [0, 1]
    (tmp_path / 'spec.json').write_text(json.dumps(spec), encoding='utf-8')
    manifest = prepare_task(tmp_path / 'spec.json', folder, tmp_path / 'task', tmp_path / 'private')
    assert manifest['task']['rows'] == {'train': 12, 'val': 12, 'test': 12}
    header = (tmp_path / 'task/data/test.csv').read_text(encoding='utf-8').splitlines()[0]
    assert header == 'id,score,text'


def test_rule_spec_for_npy_uses_documented_names(tmp_path):
    profile = scan_folder(npy_folder(tmp_path / 'npy'), trusted_pickle=True)
    spec, problems = build_spec(heuristic_draft(profile), profile)
    assert problems == []
    assert spec['feature_columns'] == ['colour', 'size']
    assert spec['splits']['train'] == {'features': 'C_train.npy', 'labels': 'y_train.npy'}
    assert spec['trusted_pickle'] is True


@pytest.mark.parametrize('kind', ['csv', 'npy'])
@pytest.mark.parametrize('bad_label', [None, '1.5', 'NaN', ''])
def test_confirmed_high_cardinality_target_uses_only_its_development_file(tmp_path, monkeypatch, kind, bad_label):
    from superagent_adapter.course.front import spec_writer

    raw = tmp_path / 'raw'
    raw.mkdir()
    many = list(range(50, -1, -1))
    invalid = bad_label is not None
    expected_split = 'val' if invalid else 'train'
    values = {'train': [0, 1] if invalid else many, 'val': [*many, bad_label] if invalid else [53, 0, 52],
              'test': [0, 1]}
    for split, labels in values.items():
        if kind == 'csv':
            write_csv(raw / f'{split}.csv', ['x', 'label'],
                      [{'x': i, 'label': y} for i, y in enumerate(labels)])
        else:
            np.save(raw / f'x_{split}.npy', np.arange(len(labels)).reshape(-1, 1))
            np.save(raw / f'y_{split}.npy', np.array(labels))
    profile = scan_folder(raw)
    seen = []
    read = spec_writer._read_label_values

    def record(folder, filename, column):
        seen.append((filename, column))
        return read(folder, filename, column)

    monkeypatch.setattr(spec_writer, '_read_label_values', record)
    spec, problems = build_spec(heuristic_draft(profile), profile)
    assert seen == ([(f'{expected_split}.csv', 'label')] if kind == 'csv' else [(f'y_{expected_split}.npy', None)])
    if invalid:
        assert any('不是整数' in p for p in problems)
    else:
        assert not problems and spec['classes'] == [*range(51), 52, 53]


def test_small_profile_can_be_validated_without_the_source_folder(tmp_path):
    profile = scan_folder(csv_folder(tmp_path / 'raw'))
    del profile['folder']
    spec, problems = build_spec(heuristic_draft(profile), profile)
    assert not problems and spec['classes'] == [0, 1]


def test_trusted_object_features_do_not_enable_pickled_label_arrays(tmp_path):
    raw = npy_folder(tmp_path / 'raw')
    np.save(raw / 'y_train.npy', np.array([*range(51), 'bad'], dtype=object))
    profile = scan_folder(raw, trusted_pickle=True)
    _, problems = build_spec(heuristic_draft(profile), profile)
    assert any('y_train.npy' in p and '--trust-pickle' in p for p in problems)


def test_documented_macro_f1_uses_task_owned_labels(tmp_path):
    import pandas as pd
    from superagent.contract import load_spec
    from sklearn.metrics import f1_score

    folder = csv_folder(tmp_path / 'raw')
    (folder / 'README.md').write_text('Report macro F1.', encoding='utf-8')
    profile = scan_folder(folder)
    spec, problems = build_spec(heuristic_draft(profile), profile)
    assert not problems and spec['metric'] == 'f1_macro'
    (tmp_path / 'spec.json').write_text(json.dumps(spec), encoding='utf-8')
    task = tmp_path / 'task'
    prepare_task(tmp_path / 'spec.json', folder, task, tmp_path / 'private')
    contract = load_spec(task, task / 'data')
    assert list(pd.read_csv(task / 'data/val_features.csv')) == ['id', 'score', 'text']
    assert not (task / 'data/val.csv').exists()
    assert 'validation_labels.csv' not in contract.prompt
    for filename, ids in [('val_predictions.csv', contract.truth.index), ('predictions.csv', contract.test_ids)]:
        pd.DataFrame({'id': ids, 'label': '0'}).to_csv(tmp_path / filename, index=False)
    assert contract.grade(tmp_path) == pytest.approx(f1_score(contract.truth, ['0'] * 12, average='macro'))
    assert contract.grade(tmp_path) != .5


def test_primary_metric_controls_rule_model_and_candidate_ranking(tmp_path):
    import pandas as pd
    from superagent.contract import load_spec

    folder = csv_folder(tmp_path / 'raw')
    (folder / 'README.md').write_text('**Primary metric:** macro-averaged F1-score. '
                                      'Report accuracy as a secondary diagnostic.', encoding='utf-8')
    labels = [0] * 8 + [1] * 2
    write_csv(folder / 'val.csv', ['label', 'score', 'text'],
              [{'label': label, 'score': i, 'text': str(i)} for i, label in enumerate(labels)])
    profile = scan_folder(folder)
    rules = heuristic_draft(profile)
    model = llm_draft(profile, lambda *_: {'metric': 'accuracy'})
    assert rules['metric'] == model['metric'] == 'f1_macro'
    _, invalid = build_spec({**rules, 'metric': 'accuracy'}, profile)
    assert any('指标' in problem for problem in invalid)
    spec, problems = build_spec(model, profile)
    assert not problems
    (tmp_path / 'spec.json').write_text(json.dumps(spec), encoding='utf-8')
    task = tmp_path / 'task'
    prepare_task(tmp_path / 'spec.json', folder, task, tmp_path / 'private')
    contract = load_spec(task, task / 'data')
    pd.DataFrame({'id': contract.test_ids, 'label': 0}).to_csv(tmp_path / 'predictions.csv', index=False)
    scores = []
    for preds in ([0] * 10, [0] * 5 + [1] * 5):
        pd.DataFrame({'id': contract.truth.index, 'label': preds}).to_csv(tmp_path / 'val_predictions.csv', index=False)
        scores.append(contract.grade(tmp_path))
    assert scores == pytest.approx([.4444444444, .6703296703])  # Accuracy would rank these 0.8 > 0.7.


@pytest.mark.parametrize('primary', [
    {'README.md': 'Primary metric: ROC AUC; accuracy is reported for context.'},
    {'README.md': 'Primary metric: macro F1.', 'info.json': '{"primary_metric":"accuracy"}'},
    {'README.md': 'Primary metric: macro F1 and accuracy.'},
])
def test_unknown_or_conflicting_primary_cannot_be_overridden(tmp_path, primary):
    profile = scan_folder(csv_folder(tmp_path / 'raw'))
    profile['docs'] = primary
    draft = llm_draft(profile, lambda *_: {'metric': 'accuracy'})
    for metric in (draft['metric'], 'accuracy', 'f1_macro'):
        _, problems = build_spec({**draft, 'metric': metric}, profile)
        assert any('指标' in problem for problem in problems)


@pytest.mark.parametrize('docs', [
    {'README.md': 'Report accuracy. F1-score (weighted) is the primary metric.'},
    {'README.md': '- Official scoring metric: weighted F1 on the held-out test set (higher is better); '
                  'diagnostic: accuracy.'},
    {'info.json': '{"primary_metric":"f1_weighted","secondary_metric":"accuracy"}'},
])
def test_secondary_metric_can_precede_or_follow_the_declared_primary(tmp_path, docs):
    profile = scan_folder(csv_folder(tmp_path / 'raw'))
    profile['docs'] = docs
    assert heuristic_draft(profile)['metric'] == 'f1_weighted'


def test_historical_metric_mention_does_not_override_the_spec_writer(tmp_path):
    profile = scan_folder(csv_folder(tmp_path / 'raw'))
    profile['docs'] = {'README.md': 'The old task used accuracy as its primary metric. Report macro F1 here.'}
    draft = llm_draft(profile, lambda *_: {'metric': 'f1_macro'})
    assert build_spec(draft, profile)[1] == []


def test_rejects_unsupported_metric_and_swapped_test_split(tmp_path):
    folder = csv_folder(tmp_path / 'raw')
    (folder / 'README.md').write_text('Use ROC AUC.', encoding='utf-8')
    profile = scan_folder(folder)
    draft = heuristic_draft(profile)
    draft.update(metric='accuracy', train_file='test.csv', test_file='train.csv')
    _, problems = build_spec(draft, profile)
    assert any('指标' in p for p in problems)
    assert any('其他划分' in p for p in problems)


@pytest.mark.parametrize('kind', ['csv', 'npy'])
def test_unlabeled_test_keeps_all_ids_without_local_grade(tmp_path, kind):
    if kind == 'csv':
        folder = csv_folder(tmp_path / 'raw')
        write_csv(folder / 'test.csv', ['score', 'text'], [{'score': 8, 'text': 'new input'}])
    else:
        folder = npy_folder(tmp_path / 'raw')
        (folder / 'y_test.npy').unlink()
    profile = scan_folder(folder, trusted_pickle=True)
    spec, problems = build_spec(heuristic_draft(profile), profile)
    assert not problems
    (tmp_path / 'spec.json').write_text(json.dumps(spec), encoding='utf-8')
    manifest = prepare_task(tmp_path / 'spec.json', folder, tmp_path / 'task', tmp_path / 'private')
    assert manifest['private_labels_sha256'] is None
    assert not (tmp_path / 'private/test_labels.csv').exists()
    expected = manifest['task']['rows']['test']
    assert len((tmp_path / 'task/data/sample_predictions.csv').read_text().splitlines()) == expected + 1


def test_model_answer_is_checked_against_the_folder(tmp_path):
    profile = scan_folder(csv_folder(tmp_path / 'raw'))
    seen = {}

    def ask(system, user, schema):
        seen['user'] = user
        return {'task_id': 'my task!', 'modality': 'text', 'input_format': 'csv', 'train_file': 'train.csv',
                'val_file': 'val.csv', 'test_file': 'missing.csv', 'target': 'label',
                'feature_columns': ['score', 'text'], 'ignore_columns': [], 'objective': 'Predict label.'}

    draft = llm_draft(profile, ask)
    assert draft['task_id'] == 'my_task'
    assert 'test row' not in seen['user']
    spec, problems = build_spec(draft, profile)
    assert any('missing.csv' in p for p in problems)


@pytest.mark.parametrize('typed, expected', [
    ("'/tmp/my data/'", '/tmp/my data'),
    ('/tmp/my\\ data', '/tmp/my data'),
    ('file:///tmp/x', '/tmp/x'),
    ('  /tmp/x  ', '/tmp/x'),
])
def test_dragged_paths(typed, expected):
    assert interactive.clean_path(typed) == Path(expected)


def test_offline_run_from_folder_to_file_list(tmp_path):
    folder = csv_folder(tmp_path / 'raw')
    said = []

    def fixture_launcher(task, private, run, *, config=None, seed=42, extra_args=()):
        return launch_core(task, private, run, seed=seed, extra_args=extra_args,
                           command_prefix=[sys.executable, str(FIXTURE11), '--mode', 'single'],
                           execution_kind='fixture')

    with offline_environment():
        code = interactive.main(['--folder', str(folder), '--workspace', str(tmp_path / 'ws'), '--yes', '--no-llm'],
                                ask=lambda prompt: pytest.fail(f'unexpected prompt: {prompt}'),
                                say=said.append, launcher=fixture_launcher)
    text = '\n'.join(said)
    assert code == 0, text
    run = next((tmp_path / 'ws' / 'raw').iterdir()) / 'run'
    outcome = read_json(run / 'adapter/outcome.json')
    assert outcome['evaluation']['status'] == 'evaluated'
    assert '测试集 accuracy' in text
    assert outcome['files']['predictions_csv'] in text
    assert str(run / 'adapter/core.stdout.log') in text


def test_resolve_resources_defaults_and_clamping():
    parser = interactive.build_parser()
    defaults = interactive.core_defaults(None)

    extra, chosen = interactive.resolve_resources(parser.parse_args([]), defaults, detected_gpus=8, detected_cpus=112)
    assert chosen['num_gpus'] == 4 and chosen['parallel'] == 4 and chosen['num_cpus'] == 16
    assert extra == []

    extra2, chosen2 = interactive.resolve_resources(parser.parse_args([]), defaults, detected_gpus=2, detected_cpus=16)
    assert chosen2['num_gpus'] == 2 and chosen2['parallel'] == 2 and chosen2['num_cpus'] == 16
    assert extra2 == ['--num-gpus', '2', '--parallel', '2']

    extra3, chosen3 = interactive.resolve_resources(
        parser.parse_args(['--num-gpus', '2']), defaults, detected_gpus=8, detected_cpus=112,
    )
    assert chosen3['num_gpus'] == 2 and chosen3['parallel'] == 2 and chosen3['num_cpus'] == 16
    assert extra3 == ['--num-gpus', '2', '--parallel', '2']

    extra4, chosen4 = interactive.resolve_resources(
        parser.parse_args(['--num-gpus', '0']), defaults, detected_gpus=8, detected_cpus=112,
    )
    assert chosen4['num_gpus'] == 0 and chosen4['parallel'] == 4 and chosen4['num_cpus'] == 16


def test_interactive_default_flow_skips_resource_prompts(tmp_path):
    course = interactive.course_config(interactive.build_parser().parse_args([]).core_config)
    assert course['control']['adaptive']['search_until_budget']
    assert not course['control']['cost_cap']['stop_on_warning']
    folder = csv_folder(tmp_path / 'raw')
    prompts, said = [], []

    def ask_enter(prompt):
        prompts.append(prompt)
        return ''

    def fixture_launcher(task, private, run, *, config=None, seed=42, extra_args=()):
        return launch_core(task, private, run, seed=seed, extra_args=extra_args,
                           command_prefix=[sys.executable, str(FIXTURE11), '--mode', 'single'],
                           execution_kind='fixture')

    with offline_environment():
        code = interactive.main(['--folder', str(folder), '--workspace', str(tmp_path / 'ws'), '--no-llm'],
                                ask=ask_enter, say=said.append, launcher=fixture_launcher)
    assert code == 0, '\n'.join(said)
    joined_prompts = '\n'.join(prompts)
    for unwanted in ('GPU', '并行', 'CPU', '总时间', '最多方案节点'):
        assert unwanted not in joined_prompts
    assert any('确认开始运行' in p for p in prompts)
    text = '\n'.join(said)
    assert '硬上限 ¥19 CNY' in text


@pytest.mark.parametrize('choices', [('n',), ('c', '', '', '', '', '', 'n')])
def test_cancel_before_launch(tmp_path, choices):
    folder = csv_folder(tmp_path / 'raw')
    answers = iter(('', *choices))  # Accept the spec, then cancel at either start prompt.
    messages = []
    with offline_environment():
        code = interactive.main(
            ['--folder', str(folder), '--workspace', str(tmp_path / 'ws'), '--no-llm'],
            ask=lambda _: next(answers), say=messages.append,
            launcher=lambda *a, **kw: pytest.fail('cancelled run reached the launcher'),
        )
    assert code == 0
    assert any('没有启动' in message and '--run-dir' in message for message in messages)


def test_interactive_customize_resources_on_c(tmp_path):
    folder = csv_folder(tmp_path / 'raw')
    answers = iter(['', 'c', '1000', '10', '2', '8', '2', '', ''])
    prompts, seen_extra = [], []

    def ask(prompt):
        prompts.append(prompt)
        return next(answers)

    def fixture_launcher(task, private, run, *, config=None, seed=42, extra_args=()):
        seen_extra.extend(extra_args)
        # Fixture script does not parse Core resource flags; run fixture without forwarding them.
        return launch_core(task, private, run, seed=seed,
                           command_prefix=[sys.executable, str(FIXTURE11), '--mode', 'single'],
                           execution_kind='fixture')

    with offline_environment():
        code = interactive.main(['--folder', str(folder), '--workspace', str(tmp_path / 'ws'), '--no-llm'],
                                ask=ask, say=lambda _m: None, launcher=fixture_launcher)
    assert code == 0
    assert seen_extra == ['--time-limit-secs', '1000', '--max-steps', '10', '--num-gpus', '2', '--num-cpus', '8', '--parallel', '2']
