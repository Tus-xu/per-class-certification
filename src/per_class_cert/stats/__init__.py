"""Pure numerical layer for the tacl-r1.1 statistical plan.

No I/O, network, GPU or pandas dependencies live in this package.  Definitions
follow the frozen experimental protocol for certification, coverage prediction, and DP allocation.
"""

from .binomial import certify, cp_lower, k_star, power, tau, zero_hit_upper

__all__ = [
    "certify",
    "cp_lower",
    "k_star",
    "power",
    "tau",
    "zero_hit_upper",
]
