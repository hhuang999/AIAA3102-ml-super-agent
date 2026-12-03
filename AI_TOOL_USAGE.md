# AI Tool Usage Statement

**Course:** AIAA 3102 — Final Project (General Algorithm SuperAgent)  
**Group:** Group hxz · Hongbo HUANG, Zhengang XIA, Yuming ZHANG  
**Archive:** 4090 Frozen Backup Submission (`2026-12-02`)

## 1. AI Tools Used During Development
AI coding assistants (including OpenAI Codex, Claude, and Gemini/Antigravity) were used during system development for architecture discussion, code implementation, bug diagnosis, unit/regression test authoring, environment compatibility fixes (sandbox isolation, PyTorch/Transformers dtype handling, disk retention, prediction-clone deduplication), and verification packaging. All code changes were reviewed, tested (`401 passed, 1 skipped` non-LLM core test suite), and validated by group members, who take full responsibility for the submitted system and results.

## 2. AI Models Used at Runtime by SuperAgent
During autonomous task execution (zero human intervention):
- **LLM Backbone:** `deepseek-v4.1-flash` (DeepSeek V4.1 Flash, released prior to October 21, 2026), accessed via OpenAI-compatible API endpoint (`amr-link.open-design.ai/v1`; fully switchable to official `api.deepseek.com` via `core/configs/course_final_19cny.yaml`). Used for task specification parsing (`front/logs/llm_calls.jsonl`), experiment planning, solution code generation, code review, log reading, and patch/repair generation (`core_logs/llm_calls.jsonl`).
- **Local Pretrained Embedding Model (Experience Store):** `Qwen/Qwen3-Embedding-0.6B` (run locally on CPU for retrieval of prior experiment records; zero external API cost).
- **Pretrained Modeling Backbones (Selected Autonomously by SuperAgent):** Where chosen by the agent from the verified local method catalog (e.g., `microsoft/deberta-v3-base`, `FacebookAI/xlm-roberta-base`, `answerdotai/ModernBERT-base`), weights were loaded offline inside the execution environment and frozen into each task's `final/members/.../artifacts/` directory.

## 3. Compliance & Accounting
- All reported results in this archive were generated autonomously by the exact same frozen `4090` SuperAgent codebase packaged under `superagent/`.
- Sealed test labels (`private/test_labels.csv`) were never visible during training, validation, hyperparameter tuning, or final solution selection; they were evaluated only once after `final/predictions.csv` was frozen.
- All LLM requests (including specification parsing, search steps, retries, and network-failed attempts) are recorded verbatim in `logs/front_logs/llm_calls.jsonl` and `logs/core_logs/llm_calls.jsonl`. Undiscounted costs calculated strictly at official Flash standard pricing (`1.0 CNY / 1M` input tokens with **no cache discount**, `4.0 CNY / 1M` output tokens including reasoning tokens) are **¥16.1166** (`headlines_ctr_clean`) and **¥17.4033** (`in_vehicle_coupon_recommendation`), both within the **¥20.00** per-task budget cap.
