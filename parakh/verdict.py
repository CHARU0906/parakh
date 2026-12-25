"""Verdict engine: did a trial fix make the junction safer?

Input is one row per time block (for example one day):
    arm      treated | comparison    (comparison = similar junction left unchanged)
    period   before | after
    events   near-misses counted in the block
    exposure how many could have happened (for example minutes people spent walking)

Effect = (after rate / before rate) at the treated site, divided by the same
ratio at the comparison site. 1.0 = no effect, 0.5 = near-misses halved.
"""
import csv
import math
from dataclasses import dataclass, asdict

from scipy import stats

WORTHWHILE = 0.80        # a fix must cut near-misses by at least 20% to be worth keeping
WORTHWHILE_SPEED = 0.95  # or mean speed by at least 5% (0.95^4 = 0.81, the power model of speed and fatal crashes)
DAY_CV = 0.03            # assumed day-to-day variation in mean speed, used only for published summaries


@dataclass
class Verdict:
    decision: str        # KEEP | CHANGE | REMOVE | NOT ENOUGH DATA
    reason: str
    ratio: float
    low: float
    high: float
    provisional: bool    # True when there was no comparison site
    more_data: float     # how many times more data is needed (0 = enough)

    def as_dict(self):
        return asdict(self)


def decide(ratio, low, high, worthwhile, provisional, more_data=0.0, what="near-misses"):
    pct = lambda r: f"{abs(1 - r) * 100:.0f}% {'fewer' if r < 1 else 'more'} {what}" if what == "near-misses" \
        else f"{abs(1 - r) * 100:.0f}% {'lower' if r < 1 else 'higher'} {what}"
    if low > 1:
        d, why = "REMOVE", f"The site got worse: {pct(ratio)}."
    elif high < 1 and ratio <= worthwhile:
        d, why = "KEEP", f"Clear improvement: {pct(ratio)}."
    elif high < 1:
        d, why = "CHANGE", f"Real but small improvement: {pct(ratio)}. Strengthen the fix and test again."
    elif low > worthwhile:
        d, why = "REMOVE", "A worthwhile improvement has been ruled out. Try a different fix."
    else:
        d, why = "NOT ENOUGH DATA", "The change could still be chance. Keep recording."
    return Verdict(d, why, ratio, low, high, provisional, more_data if d == "NOT ENOUGH DATA" else 0.0)


def near_miss_verdict(rows, worthwhile=WORTHWHILE):
    """Difference-in-differences on rates, widened when days vary more than chance alone."""
    cells = {}
    for r in rows:
        cells.setdefault((r["arm"], r["period"]), []).append((float(r["events"]), float(r["exposure"])))
    arms = ["treated"] + (["comparison"] if ("comparison", "before") in cells else [])
    log_ratio = var = chi2 = 0.0
    df = 0
    for arm in arms:
        for period in ("before", "after"):
            blocks = cells[(arm, period)]
            events, exposure = sum(e for e, _ in blocks), sum(x for _, x in blocks)
            rate = (events + 0.5) / exposure            # +0.5 keeps zero counts usable
            sign = (1 if period == "after" else -1) * (1 if arm == "treated" else -1)
            log_ratio += sign * math.log(rate)
            var += 1 / (events + 0.5)
            chi2 += sum((e - rate * x) ** 2 / (rate * x) for e, x in blocks)
            df += len(blocks) - 1
    if df < 4:
        raise ValueError("Need at least 2 time blocks per site and period, and more is better.")
    se = math.sqrt(var * max(1.0, chi2 / df))
    t = stats.t.ppf(0.975, df)
    more = ((t + 0.84) * se / abs(math.log(0.7))) ** 2   # data needed to detect a 30% drop, 80% of the time
    return decide(math.exp(log_ratio), math.exp(log_ratio - t * se), math.exp(log_ratio + t * se),
                  worthwhile, len(arms) == 1, max(more, 1.1))


def speed_verdict(before, after, worthwhile=WORTHWHILE_SPEED, day_cv=DAY_CV):
    """Verdict from published summaries: dicts with mean, p85, n (vehicles) and days."""
    var = 0.0
    for s in (before, after):
        sd = (s["p85"] - s["mean"]) / 1.036               # normal approximation
        var += (sd / s["mean"]) ** 2 / s["n"] + day_cv ** 2 / max(s["days"], 1)
    ratio, se = after["mean"] / before["mean"], math.sqrt(var)
    return decide(ratio, ratio * math.exp(-1.96 * se), ratio * math.exp(1.96 * se),
                  worthwhile, True, ((2.8 * se) / abs(math.log(worthwhile))) ** 2, what="speed")


def with_recheck(first, second):
    """Combine week 1 and week 2. A fix that wears off is not a KEEP."""
    if first.decision == "KEEP" and second.decision != "KEEP":
        return Verdict("CHANGE" if second.decision != "REMOVE" else "REMOVE",
                       "The fix worked at first and then wore off.",
                       second.ratio, second.low, second.high, second.provisional, 0.0)
    return second


def read_blocks(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
