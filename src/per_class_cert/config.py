"""Load and validate the frozen protocol configuration (tacl-r1.1).

Loads and validates the frozen protocol YAML. Loading is
strict: unknown keys anywhere in the documented sections raise ``ValueError``,
and every numeric field is type-checked (booleans are not accepted as ints).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

_TOP_KEYS = {
    "protocol_version",
    "data_split_version",
    "core_ids",
    "source_split",
    "roles",
    "n",
    "low_resource",
    "certification",
    "decision",
    "randomization",
    "auxiliary",
}
_ROLE_KEYS = {
    "group_hash",
    "pilot_fraction",
    "target_boundary",
    "min_distinct_groups",
    "max_inference_inventory",
    "eligible_min_classes",
    "eligible_min_share",
}
_N_KEYS = {"pilot", "pilot_secondary", "target", "reserve_base", "reserve_max"}
_LOW_KEYS = {
    "pilot",
    "target",
    "reserve_base",
    "reserve_max",
    "main_extra_per_class",
    "extra_per_class_grid",
}
_CERT_KEYS = {
    "method",
    "tau",
    "tau_value",
    "zero_hit_alpha",
    "family_alpha",
    "per_class_alpha",
}
_DECISION_KEYS = {
    "cost_unit",
    "extra_per_eligible_class",
    "main_extra_budget",
    "b_max_per_eligible_class",
    "primary_prediction",
    "inverse_targets_full_K",
}
_RAND_KEYS = {
    "root_seed",
    "primary_index",
    "paired_repeats",
    "repeated_pilot",
    "repeated_d_replan",
}
_AUX_KEYS = {
    "inverse_targets_eligible_K",
    "sensitivity_tau",
    "sensitivity_scope",
}

_TAU_RE = re.compile(r"^1\s*-\s*([0-9.]+)\s*\^\s*\(\s*1\s*/\s*([0-9]+)\s*\)$")


def _check_keys(section: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ValueError(f"unknown keys in {where}: {unknown}")


def _require_int(section: Mapping[str, Any], key: str, where: str) -> int:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}.{key} must be an int, got {value!r}")
    return value


def _require_float(section: Mapping[str, Any], key: str, where: str) -> float:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where}.{key} must be finite, got {value!r}")
    return value


def _require_str(section: Mapping[str, Any], key: str, where: str) -> str:
    value = section[key]
    if not isinstance(value, str):
        raise ValueError(f"{where}.{key} must be a string, got {value!r}")
    return value


def _require_int_list(section: Mapping[str, Any], key: str, where: str) -> tuple[int, ...]:
    value = section[key]
    if not isinstance(value, list):
        raise ValueError(f"{where}.{key} must be a list, got {value!r}")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{where}.{key} must contain ints, got {item!r}")
        out.append(item)
    return tuple(out)


def _require_float_list(section: Mapping[str, Any], key: str, where: str) -> tuple[float, ...]:
    value = section[key]
    if not isinstance(value, list):
        raise ValueError(f"{where}.{key} must be a list, got {value!r}")
    return tuple(_require_float({"x": item}, "x", where) for item in value)


@dataclass(frozen=True)
class ProtocolConfig:
    """Frozen protocol values used by the numerical core."""

    protocol_version: str
    data_split_version: str
    tau: float
    root_seed: int
    pilot_n: int
    pilot_secondary_n: int
    target_ns: tuple[int, ...]
    reserve_base: int
    reserve_max: int
    low_resource: Mapping[str, Any]
    min_distinct_groups: Mapping[str, int]
    max_inference_inventory: Mapping[str, int]
    family_alpha: float
    zero_hit_alpha: float
    primary_index: int
    core_ids: tuple[str, ...]
    b_max_per_eligible_class: int
    extra_per_eligible_class: tuple[int, ...]

    def per_class_alpha(self, full_k: int) -> float:
        """Per-class one-sided level for one formal list (M or D)."""
        if isinstance(full_k, bool) or not isinstance(full_k, int):
            raise ValueError(f"full_k must be an int, got {full_k!r}")
        if full_k <= 0:
            raise ValueError(f"full_k must be positive, got {full_k!r}")
        # Two formal lists share the .05 family level: .025 / K_full.
        return (self.family_alpha / 2.0) / full_k


def load_protocol(path: str | Path) -> ProtocolConfig:
    """Load, validate and return the frozen protocol configuration."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML document must be a mapping")

    _check_keys(data, _TOP_KEYS, "protocol")
    for key in _TOP_KEYS - {"protocol_version", "data_split_version", "core_ids", "source_split"}:
        if key not in data:
            raise ValueError(f"missing required section: {key}")

    protocol_version = _require_str(data, "protocol_version", "protocol")
    data_split_version = _require_str(data, "data_split_version", "protocol")
    core_ids = data["core_ids"]
    if not isinstance(core_ids, list) or not all(isinstance(x, str) for x in core_ids):
        raise ValueError("protocol.core_ids must be a list of strings")
    _require_str(data, "source_split", "protocol")

    roles = data["roles"]
    _check_keys(roles, _ROLE_KEYS, "roles")
    _require_str(roles, "group_hash", "roles")
    _require_float(roles, "pilot_fraction", "roles")
    _require_float(roles, "target_boundary", "roles")
    min_groups = roles["min_distinct_groups"]
    if not isinstance(min_groups, dict):
        raise ValueError("roles.min_distinct_groups must be a mapping")
    _check_keys(min_groups, {"pilot", "target", "reserve"}, "roles.min_distinct_groups")
    min_distinct_groups = {
        role: _require_int(min_groups, role, "roles.min_distinct_groups")
        for role in ("pilot", "target", "reserve")
    }
    max_inv = roles["max_inference_inventory"]
    if not isinstance(max_inv, dict):
        raise ValueError("roles.max_inference_inventory must be a mapping")
    _check_keys(max_inv, {"pilot", "target", "reserve"}, "roles.max_inference_inventory")
    max_inference_inventory = {
        role: _require_int(max_inv, role, "roles.max_inference_inventory")
        for role in ("pilot", "target", "reserve")
    }
    _require_int(roles, "eligible_min_classes", "roles")
    _require_float(roles, "eligible_min_share", "roles")

    n = data["n"]
    _check_keys(n, _N_KEYS, "n")
    pilot_n = _require_int(n, "pilot", "n")
    pilot_secondary_n = _require_int(n, "pilot_secondary", "n")
    target_ns = _require_int_list(n, "target", "n")
    reserve_base = _require_int(n, "reserve_base", "n")
    reserve_max = _require_int(n, "reserve_max", "n")

    low = data["low_resource"]
    _check_keys(low, _LOW_KEYS, "low_resource")
    low_resource = {
        "pilot": _require_int(low, "pilot", "low_resource"),
        "target": _require_int_list(low, "target", "low_resource"),
        "reserve_base": _require_int(low, "reserve_base", "low_resource"),
        "reserve_max": _require_int(low, "reserve_max", "low_resource"),
        "main_extra_per_class": _require_int(
            low, "main_extra_per_class", "low_resource"
        ),
        "extra_per_class_grid": _require_int_list(
            low, "extra_per_class_grid", "low_resource"
        ),
    }

    cert = data["certification"]
    _check_keys(cert, _CERT_KEYS, "certification")
    _require_str(cert, "method", "certification")
    tau_expr = _require_str(cert, "tau", "certification")
    tau_value = _require_float(cert, "tau_value", "certification")
    zero_hit_alpha = _require_float(cert, "zero_hit_alpha", "certification")
    family_alpha = _require_float(cert, "family_alpha", "certification")
    _require_str(cert, "per_class_alpha", "certification")
    match = _TAU_RE.match(tau_expr)
    if not match:
        raise ValueError(f"certification.tau has unsupported form: {tau_expr!r}")
    alpha0, n_denom = float(match.group(1)), int(match.group(2))
    if not (0.0 < alpha0 < 1.0) or n_denom <= 0:
        raise ValueError(f"certification.tau out of range: {tau_expr!r}")
    tau_computed = 1.0 - alpha0 ** (1.0 / n_denom)
    if abs(tau_computed - tau_value) > 1e-9:
        raise ValueError(
            "certification.tau_value "
            f"({tau_value!r}) does not match computed tau ({tau_computed!r})"
        )
    if not (0.0 < zero_hit_alpha < 1.0) or not (0.0 < family_alpha < 1.0):
        raise ValueError("certification alpha levels must lie in (0, 1)")

    decision = data["decision"]
    _check_keys(decision, _DECISION_KEYS, "decision")
    _require_str(decision, "cost_unit", "decision")
    extra_per_eligible_class = _require_int_list(
        decision, "extra_per_eligible_class", "decision"
    )
    _require_str(decision, "main_extra_budget", "decision")
    b_max = _require_int(decision, "b_max_per_eligible_class", "decision")
    _require_str(decision, "primary_prediction", "decision")
    _require_float_list(decision, "inverse_targets_full_K", "decision")

    rnd = data["randomization"]
    _check_keys(rnd, _RAND_KEYS, "randomization")
    root_seed = _require_int(rnd, "root_seed", "randomization")
    primary_index = _require_int(rnd, "primary_index", "randomization")
    _require_int(rnd, "paired_repeats", "randomization")
    _require_int(rnd, "repeated_pilot", "randomization")
    _require_int(rnd, "repeated_d_replan", "randomization")

    aux = data["auxiliary"]
    _check_keys(aux, _AUX_KEYS, "auxiliary")
    _require_float_list(aux, "inverse_targets_eligible_K", "auxiliary")
    _require_float(aux, "sensitivity_tau", "auxiliary")
    _require_str(aux, "sensitivity_scope", "auxiliary")

    return ProtocolConfig(
        protocol_version=protocol_version,
        data_split_version=data_split_version,
        tau=tau_computed,
        root_seed=root_seed,
        pilot_n=pilot_n,
        pilot_secondary_n=pilot_secondary_n,
        target_ns=target_ns,
        reserve_base=reserve_base,
        reserve_max=reserve_max,
        low_resource=low_resource,
        min_distinct_groups=min_distinct_groups,
        max_inference_inventory=max_inference_inventory,
        family_alpha=family_alpha,
        zero_hit_alpha=zero_hit_alpha,
        primary_index=primary_index,
        core_ids=tuple(core_ids),
        b_max_per_eligible_class=b_max,
        extra_per_eligible_class=extra_per_eligible_class,
    )
