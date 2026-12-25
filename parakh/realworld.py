"""Run the verdict engine on real published trials (arXiv:2605.05402, Minneapolis).

Nine junctions, temporary curb extensions and refuges, speeds measured from CCTV
one week before and in weeks 1 and 2 after. The paper had no unchanged comparison
junctions, so every verdict here is provisional.

    python -m parakh.realworld
"""
import csv
import json
from pathlib import Path

from .verdict import speed_verdict, with_recheck

HOURS_PER_DAY = 11.5   # recorded 7:00 to 18:30


def verdicts(path="data/minneapolis_speeds.csv"):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        s = {k: dict(mean=float(r[f"{k}_mean"]), p85=float(r[f"{k}_p85"]), n=int(r[f"{k}_n"]),
                     days=float(r[f"{k}_hours"]) / HOURS_PER_DAY) for k in ("pre", "w1", "w2")}
        w1, w2 = speed_verdict(s["pre"], s["w1"]), speed_verdict(s["pre"], s["w2"])
        out.append(dict(location=r["location"], before=s["pre"]["mean"], week1=s["w1"]["mean"],
                        week2=s["w2"]["mean"], after_week1=w1.decision, final=with_recheck(w1, w2).as_dict()))
    return out


def main():
    out = verdicts()
    for v in out:
        f = v["final"]
        print(f"Location {v['location']}: {v['before']} -> {v['week1']} -> {v['week2']} mph | week 1 {v['after_week1']:15s}"
              f" | final {f['decision']:15s} {f['ratio']:.2f} [{f['low']:.2f}, {f['high']:.2f}] {f['reason']}")
    Path("results").mkdir(exist_ok=True)
    Path("results/minneapolis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
