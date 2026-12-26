"""Exact binomial certification core (05 certification, 06 M01, 07 section 2).

Definitions:

* ``tau = u(24; .05) = 1 - .05^(1/24)`` (frozen benchmark, never tuned).
* ``u(m; alpha0) = 1 - alpha0^(1/m)`` is the zero-hit upper bound.
* ``k*(n, tau, alpha)`` is the smallest integer ``k`` with
  ``P[Bin(n, tau) >= k] <= alpha``; if no ``k <= n`` works, ``n + 1``.
* ``g_n(r) = P[Bin(n, r) >= k*(n)]`` is the certification power.
* CP lower is the one-sided Clopper-Pearson bound; ``c = 0`` gives ``0``.

Upper tails are computed with ``scipy.stats.binom.sf(k - 1, n, p)`` exactly as
the protocol specifies.
"""
from __future__ import annotations

import math

from scipy.stats import beta as beta_dist
from scipy.stats import binom

DEFAULT_ALPHA0 = 0.05
DEFAULT_TAU_N = 24

__all__ = [
    "DEFAULT_ALPHA0",
    "DEFAULT_TAU_N",
    "tau",
    "k_star",
    "power",
    "cp_lower",
    "zero_hit_upper",
    "certify",
]


def _require_fraction(value: float, name: str) -> float:
    value = float(value)
    if not (0.0 < value < 1.0):
        raise ValueError(f"{name} must lie in (0, 1), got {value!r}")
    return value


def tau(alpha0: float = DEFAULT_ALPHA0, n: int = DEFAULT_TAU_N) -> float:
    """Zero-hit upper bound ``u(n; alpha0) = 1 - alpha0^(1/n)``.

    The protocol freezes ``tau = u(24; .05)``; parameters exist only so tests
    and explicit sensitivity analyses can evaluate the same formula at other
    settings (the appendix tau=.30 sensitivity is a separate, approval-gated
    run).
    """
    alpha0 = _require_fraction(alpha0, "alpha0")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive int, got {n!r}")
    return 1.0 - alpha0 ** (1.0 / n)


def k_star(n: int, tau: float, alpha: float) -> int:
    """Smallest ``k`` with ``binom.sf(k-1; n, tau) <= alpha``; else ``n + 1``."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    tau = float(tau)
    if not (0.0 <= tau <= 1.0) or math.isnan(tau):
        raise ValueError(f"tau must lie in [0, 1], got {tau!r}")
    alpha = _require_fraction(alpha, "alpha")
    if n == 0:
        return 1
    for k in range(1, n + 2):
        if binom.sf(k - 1, n, tau) <= alpha:
            return k
    return n + 1


def power(n: int, r: float, k: int) -> float:
    """``g_n(r) = P[Bin(n, r) >= k]`` (``k`` is the certification threshold)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    r = float(r)
    if not (0.0 <= r <= 1.0) or math.isnan(r):
        raise ValueError(f"r must lie in [0, 1], got {r!r}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    if k > n:
        return 0.0
    return float(binom.sf(k - 1, n, r))


def cp_lower(c: int, m: int, alpha: float) -> float:
    """One-sided Clopper-Pearson lower confidence bound at level ``1-alpha``.

    ``c = 0`` maps to ``0`` exactly (protocol requirement).  For ``c >= 1`` the
    bound is ``Beta(alpha; c, m-c+1).ppf``.
    """
    if isinstance(m, bool) or not isinstance(m, int) or m < 0:
        raise ValueError(f"m must be a non-negative int, got {m!r}")
    if isinstance(c, bool) or not isinstance(c, int) or c < 0 or c > m:
        raise ValueError(f"c must be an int in [0, m={m}], got {c!r}")
    alpha = _require_fraction(alpha, "alpha")
    if c == 0:
        return 0.0
    return float(beta_dist.ppf(alpha, c, m - c + 1))


def zero_hit_upper(m: int, alpha0: float = DEFAULT_ALPHA0) -> float:
    """Zero-hit upper bound ``u(m; alpha0) = 1 - alpha0^(1/m)``.

    ``m = 0`` carries no evidence; the limiting value is ``1.0`` (never NaN).
    """
    if isinstance(m, bool) or not isinstance(m, int) or m < 0:
        raise ValueError(f"m must be a non-negative int, got {m!r}")
    alpha0 = _require_fraction(alpha0, "alpha0")
    if m == 0:
        return 1.0
    return 1.0 - alpha0 ** (1.0 / m)


def certify(c: int, m: int, tau: float, alpha: float) -> bool:
    """Observed certification indicator ``I[c >= k*(m, tau, alpha)]``."""
    if isinstance(m, bool) or not isinstance(m, int) or m < 0:
        raise ValueError(f"m must be a non-negative int, got {m!r}")
    if isinstance(c, bool) or not isinstance(c, int) or c < 0 or c > m:
        raise ValueError(f"c must be an int in [0, m={m}], got {c!r}")
    return c >= k_star(m, tau, alpha)
