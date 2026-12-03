"""False-positive rate of the two per-dataset criteria under a zero effect (external review, 2026-12-02).

`python -m afe.analysis.nb_sim` writes tidy/nb_sim.csv: per number of splits n, correlation rho between the per-split
differences and criterion, the share of simulated datasets called clearly better or worse at alpha 0.05.
- Differences: n draws from an equicorrelated normal with mean 0 (the null), sd 1 and correlation rho. rho = 0 is independent
  splits; rho = r / (1 + r), with r = n_test / n_train, is the correlation the Nadeau-Bengio correction assumes (overlapping
  training sets), under which its variance factor 1/n + r is exact.
- `bootstrap`: the percentile bootstrap of the mean over the splits used for "clearly" before (10,000 resamples, the 95% CI
  excludes zero); `nb`: `afe.analysis.stats.nb_test` with the same r, p < 0.05.
- n = 5 with r = 0.25 (exp02, exp06: 5 folds, outer train 80%), n = 10 with r = 0.294 (exp04, exp07: 10 splits, fit rows 68%).
N_SIMS datasets per setting, one random stream (seed 0) in the order of SETTINGS.
"""

import numpy as np
import pandas as pd

from afe.analysis.stats import ALPHA, nb_test
from afe.paths import RESULTS

SETTINGS = [(5, 0.25), (10, 0.294)]
N_SIMS = 5_000
N_BOOT = 10_000
CHUNK = 100


def draws(rng, n: int, rho: float, size: int) -> np.ndarray:
    """size x n equicorrelated standard normals: a shared component with variance rho plus an own one."""
    return np.sqrt(rho) * rng.standard_normal((size, 1)) + np.sqrt(1 - rho) * rng.standard_normal((size, n))


def boot_clear(rng, d: np.ndarray) -> np.ndarray:
    """Per row of d: the percentile bootstrap 95% CI of the mean excludes zero."""
    out = []
    for c in range(0, len(d), CHUNK):
        x = d[c:c + CHUNK]
        idx = rng.integers(0, x.shape[1], size=(len(x), N_BOOT, x.shape[1]))
        m = np.take_along_axis(x[:, None, :].repeat(N_BOOT, axis=1), idx, axis=2).mean(axis=2)
        lo, hi = np.quantile(m, [0.025, 0.975], axis=1)
        out.append((lo > 0) | (hi < 0))
    return np.concatenate(out)


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for n, r in SETTINGS:
        for rho in (0.0, r / (1 + r)):
            d = draws(rng, n, rho, N_SIMS)
            nb = np.array([nb_test(x, r)[1] < ALPHA for x in d])
            boot = boot_clear(rng, d)
            for crit, hits in (("bootstrap", boot), ("nb", nb)):
                rows.append({"n_splits": n, "ratio": r, "rho": round(rho, 4), "criterion": crit, "n_sims": N_SIMS,
                             "fpr": hits.mean(), "se": np.sqrt(hits.mean() * (1 - hits.mean()) / N_SIMS)})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / "tidy" / "nb_sim.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
