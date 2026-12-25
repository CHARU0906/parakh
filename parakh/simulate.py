"""Check the verdict engine on simulated junctions where the true effect is known.

    python -m parakh.simulate
"""
import json
from pathlib import Path

import numpy as np

from .verdict import near_miss_verdict

RATE, MINUTES = 0.008, 2900       # assumed: near-misses per minute walked, minutes walked per day


def trial(rng, effect, days=7, trend=1.0, spread=0.15, comparison=True):
    """One simulated trial. `trend` hits both sites (rain, holidays); `spread` is day-to-day variation."""
    rows = []
    for arm in ("treated", "comparison") if comparison else ("treated",):
        for period in ("before", "after"):
            for _ in range(days):
                x = rng.poisson(MINUTES)
                m = RATE * x * (trend if period == "after" else 1) * \
                    (effect if (arm, period) == ("treated", "after") else 1)
                rows.append(dict(arm=arm, period=period, exposure=x,
                                 events=rng.poisson(m * rng.gamma(1 / spread**2, spread**2))))
    return rows


def rates(n=2000, seed=2027, **kw):
    rng, out = np.random.default_rng(seed), {}
    for _ in range(n):
        d = near_miss_verdict(trial(rng, **kw)).decision
        out[d] = out.get(d, 0) + 1 / n
    return {k: round(v, 3) for k, v in sorted(out.items())}


def main():
    cases = {
        "No effect": dict(effect=1.0),
        "Near-misses fall 30%": dict(effect=0.7),
        "Near-misses fall 50%": dict(effect=0.5),
        "Near-misses rise 50%": dict(effect=1.5),
        "Fall 30%, 14 days each side": dict(effect=0.7, days=14),
        "Fall 30%, 31 days each side": dict(effect=0.7, days=31),
        "No effect, but rain cuts near-misses 30% everywhere": dict(effect=1.0, trend=0.7),
        "Same, WITHOUT a comparison junction": dict(effect=1.0, trend=0.7, comparison=False),
    }
    res = {name: rates(**kw) for name, kw in cases.items()}
    for name, r in res.items():
        print(f"{name:55s} {r}")
    Path("results").mkdir(exist_ok=True)
    Path("results/simulation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
