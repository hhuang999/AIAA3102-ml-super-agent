# SuperAgent

SuperAgent is an autonomous agent that develops classification models. Given a task directory (a task
description, training data and unlabeled test data), it writes complete modelling scripts, runs them, reads
the results, decides what to try next, and returns the best solution together with a full record of every
decision. It handles binary and multi-class classification on tabular, text and image data.

The repository has two independent projects:

| Project | Purpose |
|---|---|
| [`core/`](core/) | The agent (`superagent`): search, code generation, execution, assessment, resource control, final result |
| [`adapter/`](adapter/) | Connects the agent to task sources and evaluation (`superagent_adapter`): task directories, runs, grading, batch runs, cost recomputation, run analysis, Colab launchers |

The adapter uses the agent only through its command line.

## Course run

From the repository root, use the existing Linux server Python, API environment and pretrained cache.
For a fresh environment use Python 3.12 or later, install the root `requirements.txt`, and install
the host's bubblewrap executable. Set `SUPERAGENT_PYTHON` to the environment's interpreter.

```bash
bash adapter/scripts/course_ui.sh --folder "$DATASET" --workspace "$RUNS" \
  --core-config core/configs/course_final_19cny.yaml --yes --no-evaluate
```

On the course server, `adapter/scripts/course_release.sh` binds the launch to a clean
checkout under its full commit SHA and checks the deployment's input hashes.
It records the launch in the task's run directory and uses a user systemd scope
to bound the entry process and its children to 24 hours. Core gets 23.5 hours,
including its own 15-minute publication reserve. The wrapper creates a separate
short temporary path for each task and checks that worker sockets can use it.

The course profile charges RMB 1 per million input tokens and RMB 4 per million output tokens.
RMB 18.05 triggers a warning. After sustained validation stagnation the next available search
slot can test a different model family or source of signal. Near RMB 19, the scheduler tries
affordable work serially. Each send and retry must reserve its prompt and a useful output
allowance in the same task ledger. Unsettled sends retain their reservations. Training and
publication have a wall-clock guard, with 15 minutes reserved for finalization on a full run.
Audit the whole task with `python -m superagent_adapter.cli cost --course --core-output "$JOB/run/core"`
using `PYTHONPATH=core:adapter`. The Core ledger already includes the spec writer.

For structured data the agent can try
histogram boosting and, when categorical features and CatBoost are available, an
equal average of CatBoost and ExtraTrees probabilities. For binary comparisons of two
text fields it can learn signed lexical features and training-only adjustments for
recurring items. On small binary datasets where items occur in both text fields,
a GPU worker can fine-tune a cached joint encoder for up to four epochs. It tests
whether reversing input order improves prediction on disjoint groups of training
items, then includes the held groups in subsequent training. The classifier,
tokenizer and selected inference rule travel together in the frozen package.
Other pretrained drafts use the task description, training data and available resources.

Core scores candidates on the supplied validation IDs and verifies saved-model inference.
For hard-label course submissions each validation half ranks candidates and picks two
peers for its highest-ranked model. Their majority vote must improve over the single-model
rule by more than a paired standard error plus the configured margin on the opposite halves
and clear the margin on full validation with retained weights. Each run collects its frozen model under
`run/delivery/`. See the [course adapter instructions](adapter/README.md#interactive-page)
for package inference and the paid smoke check.

To verify a completed course run on Linux, set `JOB` to its timestamped directory.
The isolated replay takes only the package code, weights and declared inference inputs.
It checks the schema, labels, ID order, every prediction and the original CSV bytes.
Pass `--gpu "$GPU_UUID"` when the frozen predictor needs CUDA.

```bash
export PYTHONPATH="$PWD/core:$PWD/adapter${PYTHONPATH:+:$PYTHONPATH}"
"$SUPERAGENT_PYTHON" core/tests/acceptance/replay_course_package.py "$JOB" --workspace "$NEW_REPLAY"
"$SUPERAGENT_PYTHON" core/tests/acceptance/replay_course_budget.py "$JOB"
"$SUPERAGENT_PYTHON" core/tests/acceptance/course_budget_probe.py --workspace "$NEW_BUDGET_PROBE"
```

The last command makes one small paid Flash call. It seeds a separate ledger with a
synthetic opening balance, then checks four concurrent workers and a retry after a lost response.
For a frozen submission with sealed course labels, run the course evaluator once after replay:

```bash
"$SUPERAGENT_PYTHON" -m superagent_adapter.cli course evaluate-final \
  --task-dir "$JOB/task" --private-dir "$JOB/private" --run-dir "$JOB/run"
```

## Follow one course run

All output paths below are relative to the timestamped job directory. The CLI prints this
directory after scanning the input. The search validation score and the sealed test score are
written by different stages.

| Question | Start reading here | Evidence from a completed job |
|---|---|---|
| Which options and resources reached Core? | [Course UI](adapter/superagent_adapter/course/interactive.py), [Core launcher](adapter/superagent_adapter/course/runner.py) | `run/core/logs/config_used.yaml` |
| Which data and metric were declared? | [Spec writer](adapter/superagent_adapter/course/front/spec_writer.py), [task preparation](adapter/superagent_adapter/course/front/prepare.py) | `spec.json`, `task/task.yaml`, `private/manifest.json` |
| Why was a candidate trained, continued or skipped? | [Search](core/superagent/search.py), [adaptive controller](core/superagent/control/adaptive.py), [training executor](core/superagent/executor.py) | `run/core/logs/control.jsonl`, `run/core/logs/search_tree.json`, `run/core/runs/` |
| Who authorized a paid call or retry? | [Gateway](core/superagent/llm/gateway.py), [reservation and settlement](core/superagent/llm/ledger.py) | `run/core/logs/operations.sqlite` includes carried front-end usage |
| Which weights and predictions were selected? | [Validation and final selection](core/superagent/final.py), [collection](adapter/superagent_adapter/course/back/collect.py) | `run/delivery/final/source.json`, `run/delivery/predictions.csv` |
| Can the package reproduce the predictions? When are labels opened? | [Isolated replay](core/tests/acceptance/replay_course_package.py), then `evaluate_final` in the collection module | `verification.json` in the new replay workspace; `run/adapter/final-evaluation.json` after scoring |

## Modules

| Module | Role |
|---|---|
| `core/superagent/run.py` | Command line, startup, finalize |
| `core/superagent/search.py`, `selection.py`, `scheduling.py`, `chain.py` | Search loop, node selection, operator choice, plateaus, synthesis trigger, chains and rewards |
| `core/superagent/operators.py`, `planner.py`, `codegen.py`, `patching.py`, `prompts/` | The six operators, structured plans, code generation, patches, prompt wording |
| `core/superagent/review.py`, `executor.py`, `assessment.py`, `checks.py` | Pre-run review, script execution with smoke runs, result assessment |
| `core/superagent/metrics.py`, `final.py`, `ensemble.py` | Validation files, metric identification, validated primary result, ensembles |
| `core/superagent/control/` | Controller: script time budgets, step admission, cost cap, GPU memory hints, control log |
| `core/superagent/experience.py`, `bookkeeping.py`, `report.py` | Experience store, best/top/status files, run summary and diagnostics |
| `core/superagent/llm/` | LLM gateway: retries, structured output, call log, cost |
| `adapter/superagent_adapter/common/` | Task directory and isolation check, Core command line, submissions, cost recomputation |
| `adapter/superagent_adapter/mlebench/` | Grading with the MLE-bench grader |
| `adapter/superagent_adapter/batch.py`, `analysis.py`, `cli.py` | Batch runs, run analysis, command line |
| `adapter/launchers/colab/` | Running on Google Colab |

## Quick start

```bash
cd core && pip install -r requirements.txt && pip install -e .
```

```bash
python examples/make_example_tasks.py --out example_tasks
```

```bash
python -m superagent.run --task-dir example_tasks/tabular/task --output-dir outputs/tabular --time-limit-secs 1800 --higher-is-better true
```

The LLM key is read from the environment or a `.env` file in the start directory (see `core/.env.example`).
See [`core/README.md`](core/README.md) and [`adapter/README.md`](adapter/README.md) for details.

## License

MIT, see [LICENSE](LICENSE).
