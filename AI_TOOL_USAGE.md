# AI tool usage

Group hxz · Hongbo HUANG, Zhengang XIA, Yuming ZHANG

OpenAI Codex assisted with implementation, review, regression tests, training-only comparisons, deployment and frozen-package verification. The development records describe which validation evidence informed each change. The model and training data used for a course submission are identified in that run's delivery package and report.

At runtime SuperAgent can call DeepSeek Flash to interpret the task, propose experiments, generate candidate code and review changes. Its scheduler, evaluator and publication code train and select candidates using the permitted data. Test labels are held by the course adapter for evaluation after predictions are frozen. The consolidated request ledger includes the specification stage, search, retries and unresolved charges. Third-party pretrained prediction models, where selected, are recorded with the frozen candidate.
