import numpy as np
import pytest

from parakh.simulate import rates, trial
from parakh.verdict import UNPROVEN, near_miss_verdict, speed_verdict


def blocks(treated_before, treated_after, comp_before=20, comp_after=20, days=7):
    return [dict(arm=a, period=p, events=e, exposure=1000) for (a, p, e) in
            [("treated", "before", treated_before), ("treated", "after", treated_after),
             ("comparison", "before", comp_before), ("comparison", "after", comp_after)] for _ in range(days)]


def test_clear_improvement_is_kept():
    v = near_miss_verdict(blocks(30, 10))
    assert v.decision == "KEEP" and v.ratio == pytest.approx(1 / 3, abs=0.01)


def test_harm_is_removed():
    assert near_miss_verdict(blocks(20, 40)).decision == "REMOVE"


def test_small_counts_do_not_give_a_verdict():
    v = near_miss_verdict(blocks(2, 1, 2, 2))
    assert v.decision == "NOT ENOUGH DATA" and v.more_data > 1


def test_drop_that_also_happens_elsewhere_is_not_credited():
    assert near_miss_verdict(blocks(30, 15, 30, 15)).decision != "KEEP"


def test_missing_comparison_is_flagged():
    rows = [r for r in blocks(30, 10) if r["arm"] == "treated"]
    assert near_miss_verdict(rows).decision == UNPROVEN


def test_more_exposure_is_not_mistaken_for_more_danger():
    rows = blocks(20, 40)
    for r in rows:
        if r["arm"] == "treated" and r["period"] == "after":
            r["exposure"] = 2000
    assert near_miss_verdict(rows).ratio == pytest.approx(1, abs=0.01)


def test_false_keep_rate_is_low_when_nothing_changed():
    assert rates(n=1000, effect=1.0).get("KEEP", 0) < 0.04


def test_speed_drop():
    b, a = dict(mean=25, p85=30, n=10000, days=7), dict(mean=20, p85=25, n=10000, days=7)
    assert speed_verdict(b, a).decision == UNPROVEN
