"""Three-tier target predictions and one-draw prediction intervals (06 E01, 07).

Definitions (06 E01 table, 07 section 4):

* tier1_mean:          per eligible class ``g_target(theta)``, 0 if ineligible.
* tier2_beta:          moment-matched Beta from ``theta`` and the noise-corrected
                       between-class variance, mixed with the binomial tail.
* tier3_plugin:        per eligible class ``g_target(c_j / m_j)``.
* tier3_jeffreys:      per eligible class ``∫ g_target(r) Beta(r; c+.5, m-c+.5) dr``.

The returned arrays have one entry per class in the frozen full label
universe ``K_full`` (ineligible classes carry probability 0).  The panel
estimate in class units is ``K_full * mean(array)``; for tier1 this equals
``K_e * g_target(theta) / K_full``.

* ``prediction_interval``: independent Bernoulli sum for the panel, with the
  discrete 5%/95% quantiles defined as the smallest integer whose CDF is at
  least the requested probability (exact DP convolution, no Monte Carlo).
* ``stability_quantiles``: quantiles of repeated-pilot point estimates
  (conditional pilot stability, not a population confidence interval).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta as beta_dist

from .binomial import k_star, power, tau

FAMILY_ALPHA = 0.05  # two formal lists share the .05 family level
_QUAD_EPSABS = 1e-12
_QUAD_EPSREL = 1e-12


def _per_class_alpha(k_full: int) -> float:
    if isinstance(k_full, bool) or not isinstance(k_full, int) or k_full <= 0:
        raise ValueError(f"K_full must be a positive int, got {k_full!r}")
    return (FAMILY_ALPHA / 2.0) / k_full


def _validate_target_n(target_n: int) -> int:
    if isinstance(target_n, bool) or not isinstance(target_n, int) or target_n < 0:
        raise ValueError(f"target_n must be a non-negative int, got {target_n!r}")
    return target_n


@dataclass(frozen=True)
class PilotSummary:
    """Pilot measurements over the full frozen label universe.

    ``c`` and ``m`` are integer arrays of length ``K_full``.  ``eligible`` is
    the common stage-eligibility mask; every evaluable class must have ``m > 0``.
    """

    c: np.ndarray
    m: np.ndarray
    eligible: np.ndarray

    def __post_init__(self) -> None:
        c = np.asarray(self.c)
        m = np.asarray(self.m)
        eligible = np.asarray(self.eligible)
        if c.ndim != 1 or m.ndim != 1 or eligible.ndim != 1:
            raise ValueError("c, m and eligible must be one-dimensional")
        if not (len(c) == len(m) == len(eligible)):
            raise ValueError("c, m and eligible must have the same length")
        for name, arr in (("c", c), ("m", m)):
            if not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"{name} must contain integers, got {arr.dtype}")
        if np.any(c < 0):
            raise ValueError("c must be non-negative")
        if np.any(m < 0):
            raise ValueError("m must be non-negative")
        if np.any(c > m):
            raise ValueError("c must not exceed m")
        if not np.issubdtype(eligible.dtype, np.bool_):
            eligible = eligible.astype(bool)
        if np.any(eligible & (m <= 0)):
            raise ValueError("eligibility mask marks a class with m=0 as evaluable")
        object.__setattr__(self, "c", c.astype(np.int64, copy=True))
        object.__setattr__(self, "m", m.astype(np.int64, copy=True))
        object.__setattr__(self, "eligible", eligible.copy())

    @property
    def K_full(self) -> int:
        return int(self.c.shape[0])

    @property
    def K_e(self) -> int:
        return int(np.count_nonzero(self.eligible))

    def rates(self) -> np.ndarray:
        """Pilot rates ``c/m`` for evaluable classes only."""
        if self.K_e == 0:
            raise ValueError("no evaluable classes")
        m_e = self.m[self.eligible]
        if np.any(m_e <= 0):
            raise ValueError("evaluable class has m=0; rate is undefined")
        return self.c[self.eligible] / m_e

    @property
    def theta(self) -> float:
        """Equal-weight mean pilot recall over evaluable classes."""
        return float(np.mean(self.rates()))

    def per_class_alpha(self) -> float:
        return _per_class_alpha(self.K_full)


@dataclass(frozen=True)
class FitInfo:
    """Fit state for tier2; ``status`` is ``ok`` or ``undefined_beta``."""

    status: str
    reason: str | None = None
    theta: float | None = None
    v_obs: float | None = None
    noise: float | None = None
    v: float | None = None
    phi: float | None = None
    a: float | None = None
    b: float | None = None

    @property
    def defined(self) -> bool:
        return self.status == "ok"


def beta_mixture_tail(n: int, k: int, a: float, b: float) -> float:
    """``∫_0^1 g_n(r) Beta(r; a, b) dr`` via deterministic quadrature.

    The exact compound identity is a beta-binomial upper tail; quadrature is
    used per the plan's instruction and is tested against that identity.
    """
    if k > n:
        return 0.0

    def integrand(r: float) -> float:
        return power(n, float(r), k) * float(beta_dist.pdf(r, a, b))

    value, _err = quad(
        integrand,
        0.0,
        1.0,
        epsabs=_QUAD_EPSABS,
        epsrel=_QUAD_EPSREL,
        limit=200,
    )
    if not math.isfinite(value):
        raise ValueError(f"non-finite Beta mixture integral (a={a}, b={b})")
    return min(1.0, max(0.0, float(value)))


def tier1(pilot: PilotSummary, target_n: int) -> np.ndarray:
    """Mean-rate plug-in: same ``g_target(theta)`` for every evaluable class."""
    target_n = _validate_target_n(target_n)
    theta = pilot.theta
    k = k_star(target_n, tau(), pilot.per_class_alpha())
    g = power(target_n, theta, k)
    out = np.zeros(pilot.K_full, dtype=float)
    out[pilot.eligible] = g
    return out


def tier2(pilot: PilotSummary, target_n: int) -> tuple[np.ndarray, FitInfo]:
    """Noise-corrected moment-matched Beta mixture.

    Validity requires ``0 < theta < 1``, ``0 < v < theta(1-theta)`` and every
    evaluable class ``m > 1``.  On any violation the array is all zeros and
    ``FitInfo.status == "undefined_beta"`` with a machine-readable reason; the
    zero array is a placeholder that must not be used as a prediction.
    """
    target_n = _validate_target_n(target_n)
    out = np.zeros(pilot.K_full, dtype=float)
    if pilot.K_e == 0:
        return out, FitInfo(status="undefined_beta", reason="k_e_zero")

    m_e = pilot.m[pilot.eligible]
    theta = pilot.theta
    if np.any(m_e <= 1):
        return out, FitInfo(status="undefined_beta", reason="m_le_one", theta=theta)
    if not (0.0 < theta < 1.0):
        return out, FitInfo(
            status="undefined_beta", reason="theta_boundary", theta=theta
        )

    rates = pilot.rates()
    theta = float(np.mean(rates))
    v_obs = float(np.mean((rates - theta) ** 2))
    noise = float(
        (1.0 - 1.0 / pilot.K_e) * np.mean(rates * (1.0 - rates) / (m_e - 1))
    )
    v = v_obs - noise
    if not (0.0 < v < theta * (1.0 - theta)):
        return out, FitInfo(
            status="undefined_beta",
            reason="v_out_of_range",
            theta=theta,
            v_obs=v_obs,
            noise=noise,
            v=v,
        )

    phi = theta * (1.0 - theta) / v - 1.0
    if not (math.isfinite(phi) and phi > 0.0):
        return out, FitInfo(
            status="undefined_beta",
            reason="v_out_of_range",
            theta=theta,
            v_obs=v_obs,
            noise=noise,
            v=v,
        )
    a = theta * phi
    b = (1.0 - theta) * phi
    k = k_star(target_n, tau(), pilot.per_class_alpha())
    mixed = beta_mixture_tail(target_n, k, a, b)
    out[pilot.eligible] = mixed
    return out, FitInfo(
        status="ok",
        reason=None,
        theta=theta,
        v_obs=v_obs,
        noise=noise,
        v=v,
        phi=phi,
        a=a,
        b=b,
    )


def tier3_plugin(pilot: PilotSummary, target_n: int) -> np.ndarray:
    """Per-class plug-in ``g_target(c_j / m_j)`` for evaluable classes."""
    target_n = _validate_target_n(target_n)
    out = np.zeros(pilot.K_full, dtype=float)
    k = k_star(target_n, tau(), pilot.per_class_alpha())
    for idx, rate in zip(np.flatnonzero(pilot.eligible), pilot.rates()):
        out[idx] = power(target_n, float(rate), k)
    return out


def tier3_jeffreys(pilot: PilotSummary, target_n: int) -> np.ndarray:
    """Per-class Jeffreys posterior mixture ``Beta(c+.5, m-c+.5)``."""
    target_n = _validate_target_n(target_n)
    out = np.zeros(pilot.K_full, dtype=float)
    k = k_star(target_n, tau(), pilot.per_class_alpha())
    for idx in np.flatnonzero(pilot.eligible):
        c = int(pilot.c[idx])
        m = int(pilot.m[idx])
        out[idx] = beta_mixture_tail(target_n, k, c + 0.5, m - c + 0.5)
    return out


def _bernoulli_sum_pmf(p_probs: Sequence[float]) -> np.ndarray:
    probs = []
    for p in p_probs:
        p = float(p)
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"probability must lie in [0, 1], got {p!r}")
        probs.append(p)
    dist = np.array([1.0], dtype=float)
    for p in probs:
        # Exact convolution of one more independent Bernoulli; length grows by 1.
        dist = np.convolve(dist, np.array([1.0 - p, p], dtype=float))
    total = float(dist.sum())
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("invalid Bernoulli sum distribution")
    dist /= total
    return dist


def _discrete_quantile(dist: np.ndarray, q: float) -> int:
    """Smallest integer whose CDF is at least ``q`` (0 <= q <= 1)."""
    if q <= 0.0:
        return 0
    if q >= 1.0:
        return int(len(dist) - 1)
    cdf = 0.0
    for i in range(len(dist)):
        cdf += float(dist[i])
        if cdf >= q:
            return i
    return int(len(dist) - 1)


def prediction_interval(p_probs: Sequence[float], q: float = 0.95) -> tuple[int, int]:
    """Working 90% (default) interval for the independent Bernoulli sum.

    ``q=0.95`` returns the pair ``(quantile(0.05), quantile(0.95))``.  The
    quantile definition is the smallest integer whose CDF is >= the level;
    q=0 and q=1 endpoints are handled explicitly.
    """
    q = float(q)
    if not math.isfinite(q) or not (0.0 < q <= 1.0):
        raise ValueError(f"q must lie in (0, 1], got {q!r}")
    dist = _bernoulli_sum_pmf(p_probs)
    return _discrete_quantile(dist, 1.0 - q), _discrete_quantile(dist, q)


def stability_quantiles(
    values: np.ndarray, qs: Sequence[float] = (0.025, 0.975)
) -> tuple[float, ...]:
    """Quantiles of repeated-pilot point estimates (undefined rounds excluded)."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite; report undefined rounds separately")
    qs = np.asarray(list(qs), dtype=float)
    if qs.ndim != 1 or qs.size == 0:
        raise ValueError("qs must be a non-empty sequence")
    if np.any(~np.isfinite(qs)) or np.any(qs < 0.0) or np.any(qs > 1.0):
        raise ValueError("qs must lie in [0, 1]")
    return tuple(float(v) for v in np.quantile(values, qs))
