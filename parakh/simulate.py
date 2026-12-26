"""Check the verdict engine on simulated junctions where the true effect is known.

    python -m parakh.simulate
"""
import json
from pathlib import Path

import numpy as np

from .verdict import near_miss_verdict, stop_early

RATE, MINUTES = 0.008, 2900       # assumed: near-misses per minute walked, minutes walked per day


def trial(rng, effect, days=7, trend=1.0, spread=0.15, comparison=True, here=1.0, there=1.0, one_day=1.0):
    """One simulated trial. `trend` hits both sites (rain, holidays); `spread` is day-to-day variation.

    `here` and `there` are unrelated changes at only the trial or only the unchanged junction, all through
    the after period. `one_day` is one at the trial junction on the first day after (a market day).
    """
    rows = []
    for arm in ("treated", "comparison") if comparison else ("treated",):
        for period in ("before", "after"):
            local = {"treated": here, "comparison": there}[arm] if period == "after" else 1
            for day in range(days):
                x = rng.poisson(MINUTES)
                m = RATE * x * (trend if period == "after" else 1) * \
                    (effect if (arm, period) == ("treated", "after") else 1) * local * \
                    (one_day if (arm, period, day) == ("treated", "after", 0) else 1)
                rows.append(dict(arm=arm, period=period, exposure=x,
                                 events=rng.poisson(m * rng.gamma(1 / spread**2, spread**2))))
    return rows


def rates(n=2000, seed=2027, **kw):
    rng, out = np.random.default_rng(seed), {}
    for _ in range(n):
        d = near_miss_verdict(trial(rng, **kw)).decision
        out[d] = out.get(d, 0) + 1 / n
    return {k: round(v, 3) for k, v in sorted(out.items())}


def early_stops(n=2000, seed=2027, **kw):
    rng = np.random.default_rng(seed)
    days = [d for d in (stop_early(trial(rng, **kw)) for _ in range(n)) if d]
    return {"STOPPED EARLY": round(len(days) / n, 3), "typical day": float(np.median(days)) if days else None}


def main():
    cases = {
        "No effect": dict(effect=1.0),
        "Near-misses fall 30%": dict(effect=0.7),
        "Near-misses fall 50%": dict(effect=0.5),
        "Near-misses rise 50%": dict(effect=1.5),
        "Fall 30%, 14 days each side": dict(effect=0.7, days=14),
        "Fall 30%, 31 days each side": dict(effect=0.7, days=31),
        "Fall 30%, 28 days each side": dict(effect=0.7, days=28),
        "Fall 50%, 14 days each side": dict(effect=0.5, days=14),
        "Fall 50%, 28 days each side": dict(effect=0.5, days=28),
        "No effect, near-misses halve at the trial junction for one day": dict(effect=1.0, one_day=0.5),
        "No effect, unrelated 30% fall at the trial junction all week": dict(effect=1.0, here=0.7),
        "No effect, unrelated 30% rise at the unchanged junction all week": dict(effect=1.0, there=1.3),
        "No effect, but rain cuts near-misses 30% everywhere": dict(effect=1.0, trend=0.7),
        "Same, WITHOUT a comparison junction": dict(effect=1.0, trend=0.7, comparison=False),
    }
    res = {name: rates(**kw) for name, kw in cases.items()}
    for name, effect in (("No effect", 1.0), ("Near-misses rise 50%", 1.5), ("Near-misses double", 2.0)):
        res[f"Daily safety check: {name}"] = early_stops(effect=effect)
    for name, r in res.items():
        print(f"{name:55s} {r}")
    Path("results").mkdir(exist_ok=True)
    Path("results/simulation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
