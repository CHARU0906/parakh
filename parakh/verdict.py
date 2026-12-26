"""Verdict engine: did a trial fix make the junction safer?

Input is one row per time block (for example one day):
    arm      treated | comparison    (comparison = similar junction left unchanged)
    period   before | after | recheck   (recheck = a later week, optional)
    events   near-misses counted in the block
    exposure how many could have happened (for example minutes people spent walking)

Effect = (after rate / before rate) at the treated site, divided by the same
ratio at the comparison site. 1.0 = no effect, 0.5 = near-misses halved.

A speed trial has one row per vehicle instead: arm, period, speed.
"""
import csv
import math
from dataclasses import dataclass, asdict

from scipy import stats

WORTHWHILE = 0.80        # a fix must cut near-misses by at least 20% to be worth keeping
WORTHWHILE_SPEED = 0.95  # or mean speed by at least 5% (0.95^4 = 0.81, the power model of speed and fatal crashes)
UNPROVEN = "LOOKS BETTER, NOT PROVEN"   # the most a trial without an unchanged junction can earn
DAY_CV = 0.03            # assumed day-to-day variation in mean speed, used only for published summaries


@dataclass
class Verdict:
    decision: str        # KEEP | CHANGE | REMOVE | NOT ENOUGH DATA | LOOKS BETTER, NOT PROVEN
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
    elif high < 1 and provisional:
        d, why = UNPROVEN, f"{pct(ratio)[0].upper() + pct(ratio)[1:]}, but with no unchanged junction something else could be the cause."
    elif high < 1 and ratio <= worthwhile:
        d, why = "KEEP", f"Clear improvement: {pct(ratio)}."
    elif high < 1:
        d, why = "CHANGE", f"Real but small improvement: {pct(ratio)}. Strengthen the fix and test again."
    elif low > worthwhile:
        d, why = "REMOVE", "A worthwhile improvement has been ruled out. Try a different fix."
    else:
        d, why = "NOT ENOUGH DATA", "The change could still be chance. Keep recording."
    return Verdict(d, why, ratio, low, high, provisional, more_data if d == "NOT ENOUGH DATA" else 0.0)


def group(rows, value):
    """Rows by (arm, period), and the sites present. Every site needs both periods."""
    cells = {}
    for r in rows:
        cells.setdefault((r["arm"], r["period"]), []).append(value(r))
    arms = ["treated"] + (["comparison"] if any(a == "comparison" for a, _ in cells) else [])
    for arm in arms:
        for period in ("before", "after"):
            if (arm, period) not in cells:
                raise ValueError(f"No usable '{period}' rows for the {arm} site.")
    return cells, arms


def near_miss_verdict(rows, worthwhile=WORTHWHILE, confidence=0.95):
    """Difference-in-differences on rates, widened when days vary more than chance alone."""
    cells, arms = group([r for r in rows if float(r["exposure"]) > 0],      # nobody walked: nothing to learn
                        lambda r: (float(r["events"]), float(r["exposure"])))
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
    t = stats.t.ppf((1 + confidence) / 2, df)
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


def vehicle_speed_verdict(rows, worthwhile=WORTHWHILE_SPEED):
    """Same comparison on measured speeds, one row per vehicle (Welch's method on log speed)."""
    cells, arms = group(rows, lambda r: math.log(float(r["speed"])))
    log_ratio = var = spread = 0.0
    for arm in arms:
        for period in ("before", "after"):
            x = cells[(arm, period)]
            if len(x) < 5:
                raise ValueError(f"Need at least 5 vehicles for {arm} {period}, found {len(x)}.")
            v = stats.tvar(x) / len(x)
            log_ratio += (1 if period == "after" else -1) * (1 if arm == "treated" else -1) * sum(x) / len(x)
            var += v
            spread += v ** 2 / (len(x) - 1)
    t = stats.t.ppf(0.975, var ** 2 / spread) if spread else 0.0
    se = math.sqrt(var)
    more = ((t + 0.84) * se / abs(math.log(worthwhile))) ** 2
    return decide(math.exp(log_ratio), math.exp(log_ratio - t * se), math.exp(log_ratio + t * se),
                  worthwhile, len(arms) == 1, max(more, 1.1), what="speed")


def trial_verdict(rows):
    """Verdict for a whole trial, including the later recheck when there is one."""
    judge = vehicle_speed_verdict if "speed" in rows[0] else near_miss_verdict
    first = judge([r for r in rows if r["period"] != "recheck"])
    if not any(r["period"] == "recheck" for r in rows):
        return first
    later = [{**r, "period": "after"} for r in rows if r["period"] == "recheck"]
    return with_recheck(first, judge([r for r in rows if r["period"] == "before"] + later))


def stop_early(rows, confidence=0.99):
    """First day on which the fix is clearly making things worse, or None.

    Looking every day gives chance more goes, so this asks for 99% confidence, not 95%.
    """
    before = [r for r in rows if r["period"] == "before"]
    after = [[r for r in rows if r["period"] == "after" and r["arm"] == a] for a in ("treated", "comparison")]
    for day in range(2, len(after[0]) + 1):
        try:
            v = near_miss_verdict(before + after[0][:day] + after[1][:day], confidence=confidence)
        except ValueError:                                   # too few blocks so far
            continue
        if v.low > 1:
            return day
    return None


def with_recheck(first, second):
    """Combine week 1 and week 2. A fix that wears off is not a KEEP."""
    good = ("KEEP", UNPROVEN)
    if first.decision in good and second.decision == "NOT ENOUGH DATA":
        second.reason = "It looked good at first, but the recheck cannot confirm it yet. Keep recording."
    elif first.decision in good and second.decision not in good:
        return Verdict(second.decision,
                       "The fix worked at first and then wore off.",
                       second.ratio, second.low, second.high, second.provisional, 0.0)
    return second


def read_blocks(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
