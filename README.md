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

## Course server

Use the existing server environment and repository `.env`. Run the original launcher from the repository root:

```bash
bash adapter/scripts/course_ui.sh --folder "$TASK_DIR" --core-config "$PWD/core/configs/course_final_19cny.yaml" --seed 42 --yes
```

For trusted object NPY input, the existing `--trust-pickle` option is supported. The course builds the first model locally. Paid candidate code requires a working isolation probe; check `command -v bwrap` on the server and inspect `run/core/logs/course_mode.json` (`isolated`, `local_only`) to confirm which path actually ran. The shared job ledger covers the optional Front call and every Core request. The course profile permits ordinary search to ¥14 and reserves the next ¥5 for evidence-backed changes or one eligible rescue, with a ¥20 total cap. Set `control.cost_cap.ordinary_limit` to 19 for the planned control experiment.

Every fourth adaptive decision gives eligible exploration actions priority. The course runs at most one paid plateau experiment (`retrospect` or `borrow`) per branch at a time. After an unsuccessful charged attempt, that branch still competes on ordinary turns. A new branch best or a verified equal-weight blend that improves on the champion in both validation blocks restores exploration priority. For a same-budget comparison, set `control.adaptive.limit_plateau_priority: false`. A guarded plateau search offers `retrospect` only with a usable trajectory and `borrow` only with another successful branch. After ordinary admission fails, a plateau node with a concrete validated follow-up can still compete for a directed `refine`. Each parent gets one completed directed trial. A temporary deferral can resume its stored work, and a verified child can qualify with its own follow-up. Directed trials use patches to the admitted components.

Collect the submitted predictions, member code and weights from `run/delivery/`. Each final member supports `--predict-only --model-dir ... --data-dir ... --output-dir ...`. In that mode supply the task's public validation and test features, sample template and referenced assets. Run `final/combine.py` on regenerated member predictions. If the task uses external IDs, the package includes the mapping and `restore_submission.py` for recreating the submitted CSV. The clean-entry regression is `pytest -q adapter/tests/course/test_server_entry.py` on Linux.

## Data flow

```
external task (e.g. an MLE-bench competition)
   │  adapter: prepare            public files → task directory; isolation check against the answers
   ▼
task_dir/ ─ description.md, data/ (training data, unlabeled test data, sample_predictions.csv)
   │  adapter: run  →  python -m superagent.run --task-dir ... --output-dir ...
   ▼
core
   ├─ startup     prepare data, clean the description, metric direction, data preview, method catalog,
   │              hardware detection, controller
   ├─ search      worker threads share one search tree; each step:
   │                select a node (tree_walk / elite_pick / synthesis trigger) → choose an operator
   │                (draft, refine, repair, retrospect, borrow, synthesis) → step limits from the controller
   │                → plan and code (LLM) → code review → smoke run → full run → assessment
   │                (score marker, prediction format and content, validation files, leak check)
   │                → per-step reward → bookkeeping
   └─ finalize    ensembles of top predictions → metric identified from validation files →
                  primary result chosen on validation data → report with diagnostics → status
   ▼
output_dir/ ─ final/ (primary result), best/, top/, ensemble/, logs/, report/, status.json, runs/
   │  adapter: grade / analyze / cost
   ▼
scores against held-out answers, run analysis, recomputed cost
```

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
