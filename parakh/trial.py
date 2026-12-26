"""Turn analysed videos into one trial and a verdict. Give the --name used in parakh.analyse.

    python -m parakh.trial --speed --before lane_before --after lane_after
    python -m parakh.trial --before a1 a2 --after b1 b2 --comparison-before c1 --comparison-after d1
"""
import argparse
import csv
import json
from pathlib import Path

from .report import main as write_report
from .verdict import read_blocks

MAX_VIEW_CHANGE = 0.05   # our choice: a quarter of the 20% drop a fix must show

SLOTS = [(arm, period) for arm in ("treated", "comparison") for period in ("before", "after", "recheck")]


def collect(videos, speed=False, results="results"):
    """videos = {(arm, period): [names]}. Returns rows for the verdict engine."""
    file, fields = ("speeds.csv", ["speed"]) if speed else ("blocks.csv", ["events", "exposure"])
    rows = []
    for (arm, period), names in videos.items():
        for name in names:
            path = Path(results, name, file)
            if not path.exists():
                raise SystemExit(f"{path} not found. Run parakh.analyse with --name {name}{' and --gate' if speed else ''} first.")
            for r in read_blocks(path):
                if not speed and r["events"] == "":
                    raise SystemExit(f"The camera in '{name}' was refused, so this trial cannot be judged on near-misses.")
                rows.append(dict(arm=arm, period=period, **{f: r[f] for f in fields}))
    if not rows:
        raise SystemExit("No vehicles crossed both lines. Check the white lines in annotated.mp4.")
    return rows


def check_views(videos, results="results"):
    """If people are hidden more in one period, fewer near-misses may only mean fewer were seen."""
    for arm in ("treated", "comparison"):
        hidden = {p: sum(json.loads(Path(results, n, "summary.json").read_text())["blocked"] for n in names) / len(names)
                  for (a, p), names in videos.items() if a == arm and names}
        if hidden and max(hidden.values()) - min(hidden.values()) > MAX_VIEW_CHANGE:
            seen = ", ".join(f"{p} {h:.0%}" for p, h in hidden.items())
            raise SystemExit(f"No verdict: the view changed at the {arm} site (people hidden: {seen}). "
                             "Near-misses cannot be compared fairly. Move the camera or the cones and film again.")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--speed", action="store_true", help="judge vehicle speed instead of near-misses")
    for arm, period in SLOTS:
        a.add_argument(f"--{'comparison-' if arm == 'comparison' else ''}{period}", nargs="+", default=[],
                       dest=f"{arm}_{period}", required=(arm == "treated" and period != "recheck"))
    o = a.parse_args()
    videos = {s: getattr(o, "_".join(s)) for s in SLOTS}
    judge(videos, o.speed)


def judge(videos, speed=False, **labels):
    rows = collect(videos, speed)
    if not speed:
        check_views(videos)
    path = Path("results/my_trial.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_report(path, **labels)


if __name__ == "__main__":
    main()
