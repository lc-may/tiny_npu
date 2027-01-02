"""Reproduce the data-independent exponential table scale for A+B."""

import numpy as np

from tools.tinynpu.v2.espdl.native import EXP_SCALE


def best_scales():
    """Minimize norm(round(scale * exp) / scale - exp) on the whole INT8 delta domain."""
    maximum = 1 << 22
    terms = np.exp(-np.arange(256, dtype=np.float64) / 8)
    # Smaller terms round to zero at every legal scale. Their contribution
    # to each loss is constant and cannot affect the minimizer.
    terms = terms[terms * maximum >= 0.5]
    best = [(float("inf"), 0)] * 2
    for begin in range(1, maximum + 1, 4096):
        scales = np.arange(begin, begin + 4096, dtype=np.float64)[:, None]
        error = np.rint(terms * scales) / scales - terms
        for i, cost in enumerate((np.abs(error).sum(axis=1), np.square(error).sum(axis=1))):
            j = int(np.argmin(cost))
            best[i] = min(best[i], (float(cost[j]), begin + j))
    return tuple(scale for _, scale in best)


if __name__ == "__main__":
    scales = best_scales()
    if scales != (EXP_SCALE, EXP_SCALE):
        raise ValueError(f"Unexpected L1 and L2 minimizing scales: {scales}")
    print("PASS common L1 and L2 minimum at", EXP_SCALE)
