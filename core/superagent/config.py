"""Configuration loading, merging and validation.

The built-in defaults live in ``resources/default_config.yaml``. A user file only
lists the keys it overrides. Command-line arguments and environment variables
take precedence over both.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

from .errors import ConfigError

RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
DEFAULT_CONFIG_PATH = RESOURCE_DIR / "default_config.yaml"
COURSE_FLASH_MODELS = {
    "deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1017",
    "deepseek-v4-flash", "deepseek-v4-flash-vision-exp",
}

# Keys whose values must come from a fixed set.
ENUM_KEYS: dict[tuple[str, ...], tuple[str, ...]] = {
    ("llm", "generation", "thinking"): ("enabled", "disabled"),
    ("llm", "judgement", "thinking"): ("enabled", "disabled"),
    ("llm", "generation", "reasoning_effort"): ("low", "high", "max"),
    ("llm", "judgement", "reasoning_effort"): ("low", "high", "max"),
    ("experience", "vector", "device"): ("cuda", "cpu"),
    ("experience", "vector", "backend"): ("local",),
    ("pretrained", "mode"): ("catalog", "open", "off"),
    ("control", "time_allocation", "mode"): ("off", "observe", "enforce"),
    ("search", "reward_mode"): ("per_step", "chain_end"),
    ("control", "cost_cap", "mode"): ("off", "observe", "enforce"),
    ("control", "resources", "mode"): ("off", "observe", "enforce"),
}

# Keys holding filesystem paths, resolved against the current directory.
PATH_KEYS: tuple[tuple[str, ...], ...] = (("pretrained", "local_dir"),)

# Command-line option name -> configuration key path.
CLI_TO_CONFIG: dict[str, tuple[str, ...]] = {
    "time_limit_secs": ("run", "time_limit_seconds"),
    "max_steps": ("run", "max_steps"),
    "seed": ("run", "seed"),
    "num_gpus": ("resources", "num_gpus"),
    "num_cpus": ("resources", "num_cpus"),
    "parallel": ("resources", "parallel"),
    "keep_artifacts_top_k": ("execution", "keep_artifacts_top_k"),
    "pretrained_mode": ("pretrained", "mode"),
}

ENV_TO_CONFIG: dict[str, tuple[str, ...]] = {
    "SUPERAGENT_LLM_BASE_URL": ("llm", "base_url"),
    "SUPERAGENT_PRETRAIN_DIR": ("pretrained", "local_dir"),
}

POSITIVE_INT_KEYS: tuple[tuple[str, ...], ...] = (
    ("resources", "parallel"),
    ("resources", "num_cpus"),
    ("run", "max_steps"),
)


def load_defaults() -> dict[str, Any]:
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _type_name(value: Any) -> str:
    return type(value).__name__


def _check_value(path: tuple[str, ...], value: Any, default: Any) -> None:
    key = ".".join(path)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"config key '{key}' must be a boolean, got {_type_name(value)}")
    elif isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"config key '{key}' must be an integer, got {_type_name(value)}")
    elif isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"config key '{key}' must be a number, got {_type_name(value)}")
    elif isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"config key '{key}' must be a string, got {_type_name(value)}")
    elif isinstance(default, list):
        if not isinstance(value, list):
            raise ConfigError(f"config key '{key}' must be a list, got {_type_name(value)}")
        if default:
            proto = default[0]
            for i, item in enumerate(value):
                _check_value(path + (f"[{i}]",), item, proto)
        if len(default) == 2 and all(isinstance(d, (int, float)) for d in default) and len(value) != 2:
            raise ConfigError(f"config key '{key}' must be a list of two numbers")
    elif isinstance(default, dict):
        if not isinstance(value, dict):
            raise ConfigError(f"config key '{key}' must be a mapping, got {_type_name(value)}")
    enum = ENUM_KEYS.get(path)
    if enum is not None and value not in enum:
        raise ConfigError(f"config key '{key}' must be one of {list(enum)}, got {value!r}")


def _merge(base: dict[str, Any], override: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
    for k, v in override.items():
        path = prefix + (str(k),)
        # Optional role fields inherit their group settings until explicitly set.
        if k not in base and len(prefix) == 3 and prefix[:2] == ("llm", "role_policy"):
            if k in ("thinking", "reasoning_effort", "model"):
                base[k] = ""
            elif k == "temperature":
                base[k] = 0.0
            elif k == "recovery_max_output_tokens":
                base[k] = 0
        if k not in base:
            raise ConfigError(f"unknown config key '{'.'.join(path)}'")
        default = base[k]
        _check_value(path, v, default)
        if isinstance(default, dict):
            _merge(base[k], v, path)
        elif isinstance(default, float) and not isinstance(v, bool):
            base[k] = float(v)
        else:
            base[k] = copy.deepcopy(v)


def get_path(cfg: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = cfg
    for p in path:
        cur = cur[p]
    return cur


def set_path(cfg: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cur = cfg
    for p in path[:-1]:
        cur = cur[p]
    default = cur[path[-1]]
    _check_value(path, value, default)
    if isinstance(default, float) and not isinstance(value, bool):
        value = float(value)
    cur[path[-1]] = value


def build_config(
    user_config_path: str | os.PathLike[str] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Return the effective configuration. Raises :class:`ConfigError` on any problem."""
    cfg = load_defaults()
    user = {}
    if user_config_path is not None:
        p = Path(user_config_path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        try:
            with open(p, encoding="utf-8") as fh:
                user = yaml.safe_load(fh) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"config file is not valid YAML: {exc}") from exc
        if not isinstance(user, dict):
            raise ConfigError("config file must contain a mapping at the top level")
        _merge(cfg, user, ())
    env = os.environ if environ is None else environ
    for var, path in ENV_TO_CONFIG.items():
        val = env.get(var)
        if val:
            set_path(cfg, path, val)
    for name, value in (cli_overrides or {}).items():
        if value is None:
            continue
        path = CLI_TO_CONFIG.get(name)
        if path is None:
            raise ConfigError(f"unknown option '{name}'")
        set_path(cfg, path, value)
    runner = cfg["verification"]["runner"]
    if runner not in ("legacy", "bubblewrap") or cfg["verification"]["timeout_seconds"] <= 0:
        raise ConfigError("verification requires legacy/bubblewrap and a positive timeout_seconds")
    if runner == "bubblewrap":
        import math
        from urllib.parse import urlsplit

        if (
            (cli_overrides or {}).get("time_limit_secs") is not None
            or "time_limit_seconds" in user.get("run", {})
            or "time_allocation" in user.get("control", {})
            or "cost_cap" in user.get("control", {})
            or "time_allocation" in user
        ):
            raise ConfigError("single-model runs use run.max_steps and external stop signals; remove task deadlines, time_allocation and cost caps")
        cfg["ensemble"]["enabled"] = False
        cfg["operators"]["synthesis"]["enabled"] = False
        cfg["final"]["allow_ensemble"] = False
        cfg["final"]["enabled"] = True
        cfg["review"]["enabled"] = True
        cfg["review"]["mode"] = "always"
        url = urlsplit(cfg["llm"]["base_url"])
        if cfg["llm"]["base_url"].rstrip("/") not in ("https://api.deepseek.com", "https://api.deepseek.com/v1") and (
            url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username or url.password
        ):
            raise ConfigError("single-model llm.base_url requires official DeepSeek HTTPS or a local fixture")
        if any(cfg["llm"][group]["model"] != "deepseek-flash" for group in ("generation", "judgement")):
            raise ConfigError("single-model runs use deepseek-flash")
        limits = cfg["llm"]["request_limits"]
        if any(not math.isfinite(n) or n <= 0 for n in limits.values()) or cfg["llm"]["max_in_flight"] < 0:
            raise ConfigError("llm request limits must be finite and positive; max_in_flight must be nonnegative")
        if min(limits[key] for key in ("short_attempt_seconds", "plan_review_attempt_seconds", "code_attempt_seconds")) < limits["connect_seconds"]:
            raise ConfigError("llm absolute attempt limits must cover connect_seconds")
    if cfg["experience"]["planning"] not in ("single","two_stage","evidence") or not -1<=cfg["experience"]["min_similarity"]<=1:
        raise ConfigError("invalid experience planning mode or cosine threshold")
    if cfg["review"]["mode"] not in ("always","risk"):
        raise ConfigError("invalid review mode")
    if cfg["review"]["sensitive_effort"] not in ("off","low","high","max"):
        raise ConfigError("invalid review.sensitive_effort")
    adaptive=cfg["control"]["adaptive"]
    if not 0 <= adaptive["patience_fraction"] <= 1:
        raise ConfigError("control.adaptive.patience_fraction must be between 0 and 1")
    if not 0<adaptive["admission_quantile"]<=1 or min(adaptive["explore_every"],adaptive["initial_script_seconds"],adaptive["initial_other_seconds"])<1 or adaptive["max_rung"]<0 or adaptive["initial_operation_cost"]<0:
        raise ConfigError("invalid control.adaptive quantile, exploration interval or time limits")
    for role, policy in cfg["llm"]["role_policy"].items():
        initial = policy["max_output_tokens"]
        if initial < 1 or policy.get("recovery_max_output_tokens", initial) < initial:
            raise ConfigError(f"invalid initial or recovery output limit for {role}")
        if "reasoning_effort" in policy and policy["reasoning_effort"] not in ("low","high","max"):
            raise ConfigError(f"invalid reasoning effort for {role}")
        if "thinking" in policy and policy["thinking"] not in ("enabled","disabled"):
            raise ConfigError(f"invalid thinking mode for {role}")
        if "model" in policy and not str(policy["model"]).strip():
            raise ConfigError(f"invalid model for {role}")
        if "temperature" in policy and (policy["temperature"] < 0 or policy["temperature"] > 2):
            raise ConfigError(f"invalid temperature for {role}")
    if cfg["llm"]["operation_extra_sends"]<0:
        raise ConfigError("operation_extra_sends must be nonnegative")
    if cfg["llm"]["operation_rate_limit_retries"] < 0 or cfg["llm"]["max_context_tokens"] < 1:
        raise ConfigError("operation_rate_limit_retries must be nonnegative and max_context_tokens must be positive")
    for path in POSITIVE_INT_KEYS:
        if get_path(cfg, path) < 1:
            raise ConfigError(f"config key '{'.'.join(path)}' must be at least 1")
    if get_path(cfg, ("resources", "num_gpus")) < 0:
        raise ConfigError("config key 'resources.num_gpus' must not be negative")
    base = Path(cwd) if cwd is not None else Path.cwd()
    for path in PATH_KEYS:
        val = get_path(cfg, path)
        if val:
            pv = Path(os.path.expanduser(val))
            if not pv.is_absolute():
                pv = (base / pv).resolve()
            cur = cfg
            for p in path[:-1]:
                cur = cur[p]
            cur[path[-1]] = str(pv)
    if cfg["llm"]["course_tariff"]:
        apply_course_budget(cfg)
    return cfg


def dump_config(cfg: Mapping[str, Any]) -> str:
    """YAML text of the effective configuration. It never contains the API key."""
    return yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True)


def apply_course_budget(cfg: dict[str, Any]) -> None:
    """Use one task-wide RMB 19 ceiling and the course's undiscounted prices."""
    llm = cfg["llm"]
    cap = cfg["control"]["cost_cap"]
    if llm["currency"] != "CNY" or cap["currency"] != "CNY" or cap["rate_to_cap_currency"] != 1:
        raise ConfigError("course runs require token prices and the cost cap in CNY")
    limit = cap["limit"]
    if not math.isfinite(limit):
        raise ConfigError("course cost limit must be finite")
    cap["limit"] = min(19.0, limit) if limit > 0 else 19.0
    cap["mode"] = "enforce"
    llm["course_tariff"] = True
    # Agent-side embedding tokens would also need a course price and ledger.
    # Keywords can retrieve past experiments without another model call.
    cfg["experience"]["vector"]["enabled"] = False
    routes = {name: llm[name]["model"] for name in ("generation", "judgement")}
    routes.update({name: policy["model"] for name, policy in llm["role_policy"].items() if "model" in policy})
    for name, model in routes.items():
        if model.lower() not in COURSE_FLASH_MODELS:
            raise ConfigError(f"course price card unavailable for {name} model {model!r}")
    for name in ("generation", "judgement"):
        llm[name].update(input_price_per_million=1.0, cached_input_price_per_million=1.0,
                         output_price_per_million=4.0)
