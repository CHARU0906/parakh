"""Build the one-page report (results/report.html).

    python -m parakh.report                    example trials plus the real results
    python -m parakh.report my_trial.csv       verdict for your own trial (see data/example_trial.csv)
"""
import csv
import html
import json
import sys
from pathlib import Path

import numpy as np

from .realworld import verdicts
from .simulate import trial
from .verdict import WORTHWHILE, WORTHWHILE_SPEED, UNPROVEN, read_blocks, stop_early, trial_verdict

STYLE = {"KEEP": ("good", "✓"), "CHANGE": ("warn", "↻"), "REMOVE": ("bad", "✕"), "NOT ENOUGH DATA": ("wait", "…"), UNPROVEN: ("maybe", "?")}
EXAMPLES = [
    ("It worked", "Cones tighten the corner. Near-misses fall and the unchanged junction stays the same.",
     dict(effect=0.45), 0),
    ("It was only the rain", "The fix does nothing, but a rainy week cuts near-misses at both junctions.",
     dict(effect=1.0, trend=0.55), 0),
    ("It made things worse", "The cones hide pedestrians from turning bikes.", dict(effect=1.7), 0),
    ("Too early to say", "A fix with a modest effect, checked after only three days.", dict(effect=0.75, days=3), 0),
]


def svg_days(rows, unit="day"):
    """Daily rate (or each vehicle's speed) at both junctions, in each period."""
    speed = "speed" in rows[0]
    rows = [r for r in rows if speed or float(r["exposure"]) > 0]
    periods = [p for p in ("before", "after", "recheck") if any(r["period"] == p for r in rows)]
    pitch = 60 + 135 * len(periods)
    arms = [a for a in ("treated", "comparison") if any(r["arm"] == a for r in rows)]
    rate = lambda r: float(r["speed"]) if speed else 1000 * float(r["events"]) / float(r["exposure"])
    tip = lambda r: f'{float(r["speed"]):.1f} km/h' if speed else f'{r["events"]} near-misses in {r["exposure"]} minutes walked'
    top = max(5, np.ceil(max(rate(r) for r in rows) / 5) * 5)
    y = lambda v: 190 - 150 * v / top
    out = []
    for p, arm in enumerate(arms):
        x0 = 44 + p * pitch
        out.append(f'<text x="{x0}" y="16" class="h">{"Trial junction" if arm == "treated" else "Unchanged junction"}</text>')
        for v in np.linspace(0, top, 3):
            out.append(f'<line x1="{x0}" x2="{x0 + 135 * len(periods)}" y1="{y(v)}" y2="{y(v)}" class="grid"/>'
                       f'<text x="{x0 - 8}" y="{y(v) + 4}" class="t" text-anchor="end">{v:g}</text>')
        for q, period in enumerate(periods):
            d = [r for r in rows if r["arm"] == arm and r["period"] == period]
            if not d:
                continue
            a, w = x0 + 12 + q * 135, 111
            mean = np.mean([rate(r) for r in d]) if speed else 1000 * sum(float(r["events"]) for r in d) / sum(float(r["exposure"]) for r in d)
            for i, r in enumerate(d):
                cx = a + w * (i + 0.5) / len(d)
                out.append(f'<circle cx="{cx:.0f}" cy="{y(rate(r)):.0f}" r="5" class="{period}"><title>{period} {unit} {i + 1}: '
                           f'{tip(r)}</title></circle>')
            out.append(f'<line x1="{a}" x2="{a + w}" y1="{y(mean):.0f}" y2="{y(mean):.0f}" class="mean"/>'
                       f'<text x="{a + w / 2}" y="212" class="t" text-anchor="middle">{period}: <tspan class="b">{mean:.1f}</tspan></text>')
    return f'<svg viewBox="0 0 {60 + pitch * len(arms)} 220" role="img" aria-label="{"Speed of each vehicle" if speed else "Near-misses per 1,000 minutes walked"}">{"".join(out)}</svg>'


def svg_effect(v, target):
    """Where the true effect probably lies, against the target."""
    x = lambda r: 20 + 560 * min(max(r, 0), 2) / 2
    return f'''<svg viewBox="0 0 600 92" role="img" aria-label="Estimated effect">
<rect x="{x(0)}" y="26" width="{x(target) - x(0)}" height="26" class="zone"/>
<text x="{x(0) + 6}" y="18" class="t">worth keeping</text><text x="{x(1) + 6}" y="18" class="t">no change</text><text x="{x(2)}" y="18" class="t" text-anchor="end">worse</text>
<line x1="{x(1)}" x2="{x(1)}" y1="22" y2="60" class="axis"/>
<line x1="{x(v.low)}" x2="{x(v.high)}" y1="39" y2="39" class="ci"/><circle cx="{x(v.ratio)}" cy="39" r="7" class="pt"><title>Best estimate {v.ratio:.2f}, range {v.low:.2f} to {v.high:.2f}</title></circle>
{"".join(f'<text x="{x(t)}" y="80" class="t" text-anchor="middle">{l}</text>' for t, l in ((0.02, "-100%"), (0.5, "-50%"), (1, "0"), (1.5, "+50%"), (1.97, "+100%")))}</svg>'''


def chip(decision, provisional=False):
    c, icon = STYLE[decision]
    return f'<span class="chip {c}">{icon} {decision}{" (provisional)" if provisional and decision != UNPROVEN else ""}</span>'


def trial_card(title, text, rows, tag="", unit="day"):
    v = trial_verdict(rows)
    speed = "speed" in rows[0]
    treated = [r for r in rows if r["arm"] == "treated"]
    try:
        naive = trial_verdict(treated)
    except ValueError:                                       # enough data only with the unchanged junction
        naive = v
    simple = "KEEP" if naive.decision == UNPROVEN and naive.ratio <= (WORTHWHILE_SPEED if speed else WORTHWHILE) else naive.decision
    n = len([r for r in treated if r["period"] == "after"])
    lines = [f"<p class='why'>{html.escape(v.reason)}</p>"]
    if v.decision == "NOT ENOUGH DATA":
        lines.append(f"<p>To reliably spot a 30% drop, record about <b>{int(np.ceil(v.more_data * n))} {unit}s</b> each side, not {n}.</p>" if not speed else
                     f"<p>To reliably spot a 5% drop, time about <b>{int(np.ceil(v.more_data * n))} vehicles</b> each side, not {n}.</p>")
    stop = None if speed else stop_early(rows)
    if stop:
        lines.append(f"<p>The daily safety check would have stopped this trial after <b>{unit} {stop}</b>.</p>")
    if v.provisional and v.decision != UNPROVEN:
        lines.append("<p>No unchanged junction was measured, so weather or holidays could explain this.</p>")
    elif not v.provisional and simple != v.decision:
        lines.append(f"<p>A simple before-and-after check would have said {chip(simple)}</p>")
    return f'''<div class="card"><h3>{html.escape(title)} {tag}</h3><p class="muted">{html.escape(text)}</p>
<div class="verdict">{chip(v.decision, v.provisional)}{"".join(lines)}</div>
<h4>{"Speed of each vehicle, km/h" if speed else f"Near-misses per 1,000 minutes walked, each {unit}"}</h4>{svg_days(rows, unit)}
<h4>Change at the trial junction{"" if v.provisional else ", after allowing for the unchanged one"}</h4>{svg_effect(v, WORTHWHILE_SPEED if speed else WORTHWHILE)}
<p class="muted">Best estimate {100 * (v.ratio - 1):+.0f}%. Likely between {100 * (v.low - 1):+.0f}% and {100 * (v.high - 1):+.0f}%.</p></div>'''


def minneapolis():
    x = lambda s: 60 + 560 * (s - 10) / 20
    rows, y = [], 44
    for v in verdicts():
        f, pts = v["final"], [v["before"], v["week1"], v["week2"]]
        rows.append(f'<text x="8" y="{y + 4}" class="b2">{v["location"]}</text><line x1="{x(min(pts))}" x2="{x(max(pts))}" y1="{y}" y2="{y}" class="axis"/>'
                    + "".join(f'<circle cx="{x(s):.0f}" cy="{y}" r="6" class="{c}"><title>Junction {v["location"]}, {l}: {s} mph</title></circle>'
                              for s, c, l in zip(pts, ("before", "wk1", "after"), ("before", "week 1", "week 2")))
                    + f'<foreignObject x="640" y="{y - 16}" width="260" height="34">{chip(f["decision"])}</foreignObject>')
        y += 34
    ticks = "".join(f'<line x1="{x(s)}" x2="{x(s)}" y1="26" y2="{y - 14}" class="grid"/><text x="{x(s)}" y="18" class="t" text-anchor="middle">{s} mph</text>' for s in range(10, 31, 5))
    return f'<svg viewBox="0 0 900 {y}" role="img" aria-label="Average speed at nine junctions">{ticks}{"".join(rows)}</svg>'


def main(path=None, title="Your trial", text=None, tag="", unit="time block"):
    path = path or (sys.argv[1] if len(sys.argv) > 1 else None)
    rule = "near-misses fall by at least 20%"
    out = Path("results")
    out.mkdir(exist_ok=True)
    cards = ""
    if path:
        rows = read_blocks(path)
        try:
            cards = trial_card(title, text or str(path), rows, tag, unit)
        except ValueError as e:
            raise SystemExit(f"No verdict: {e}")
        if "speed" in rows[0]:
            rule = "average speed falls by at least 5%"
        intro = "Verdict"
    else:
        intro = "3. Is the fix working? Four example trials"
        for i, (title, text, kw, seed) in enumerate(EXAMPLES):
            rows = trial(np.random.default_rng(seed), **kw)
            cards += trial_card(title, text, rows, '<span class="sim">SIMULATED DATA</span>')
            if i == 0:
                with open("data/example_trial.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, ["arm", "period", "events", "exposure"])
                    w.writeheader()
                    w.writerows({k: r[k] for k in w.fieldnames} for r in rows)
    see = ""
    tile = lambda n, l: f'<div class="tile"><b>{n}</b><span>{l}</span></div>'
    clips = ""
    for name, title, credit in (("stmarc", "Clear view: near-misses reported", "St-Marc junction, Montreal. Video: Urban Tracker dataset (Jodoin et al., 2014)."),
                                ("cuttack", "Blocked view: camera refused", "Link Road, Cuttack. Video: Subhashish Panigrahi, CC BY-SA 3.0, boxes and blur added.")):
        s = out / name / "summary.json"
        if not s.exists():
            continue
        s = json.loads(s.read_text())
        n = s["near_misses"] if s["usable"] else f"<s>{s['near_miss_flags_before_check']}</s> none"
        video = f'<video src="{name}/annotated.mp4#t=5" controls muted></video>' if (out / name / "annotated.mp4").exists() \
            else '<p class="muted"><b>Run run_full.bat to see this clip.</b> We may not share the original video.</p>'
        note = "Each one still needs a person to check the clip." if s["usable"] else "Many of the raw flags we looked at were false, so Parakh reports nothing here."
        clips += f'''<div class="card"><h3>{title}</h3><p class="muted">{credit}</p>
{video}<div class="tiles">{tile(n, "near-misses reported")}{tile(f"{s['blocked']:.0%}", "of the time, vehicles hide people (limit 10%)")}</div>
<p class="muted">{note}</p></div>'''
    if clips and not path:
        see = f'''<section><h2>1. Can this camera be trusted?</h2>
<p class="muted">Parakh follows people, bikes and vehicles, and marks a near-miss when one crosses another's path within 1.5 seconds. First it checks that the camera can see well enough.</p>
<div class="cards">{clips}</div></section>'''
    acc = ""
    a = out / "accuracy.json"
    if a.exists() and not path:
        a = json.loads(a.read_text())
        u = [x for c in a.values() for x in c["users"].values()]
        tot = lambda k: sum(c[k] for c in a.values())
        err = [e for c in a.values() for e in c["pet_error"]]
        acc = f'''<section><h2>2. Check it against people</h2><p class="muted">Three junction videos that researchers labelled by hand (Urban Tracker). We adjusted settings on these same clips, so expect lower accuracy elsewhere.</p>
<table><tr><th>Test</th><th>Result</th></tr>
<tr><td>Road users followed for at least half their time in view</td><td>{sum(x["followed"] for x in u)} of {sum(x["labelled"] for x in u)}</td></tr>
<tr><td>True encounters found (gap under 5 seconds)</td><td>{tot("matched")} of {tot("true_encounters")}</td></tr>
<tr><td>False alarms among reported encounters</td><td>{tot("found_encounters") - tot("matched")} of {tot("found_encounters")}</td></tr>
<tr><td>True near-misses found (gap under 1.5 seconds)</td><td>{tot("matched_near")} of {tot("true_near")}, with {tot("found_near") - tot("matched_near")} false alarms</td></tr>
<tr><td>Typical (median) error in the time gap</td><td>{np.median(err):.2f} s</td></tr></table></section>'''
    real = "" if path else f'''<section><h2>4. Tested on nine real trials</h2>
<p class="muted">Temporary kerb extensions and refuges in Minneapolis, average speed from CCTV (arXiv:2605.05402). At junction 6 the fix looked good in week 1, then speeds rose above where they started. The other eight looked better, but there were no unchanged junctions, so Parakh does not call them proven.</p>
<p class="legend"><i class="before"></i>before <i class="wk1"></i>week 1 <i class="after"></i>week 2</p>{minneapolis()}</section>'''
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Parakh report</title><style>
:root{{color-scheme:light;--ink:#191919;--ink2:#5c5c5c;--line:#e7e7e7;--before:#257de0;--after:#f47230;--wk1:#9dc8f7}}
body{{font:16px/1.5 "Segoe UI",system-ui,sans-serif;color:var(--ink);background:#f6f5f1;margin:0}}main{{max-width:1120px;margin:auto;padding:36px 24px}}
h1{{font-size:44px;margin:0;line-height:1.1}}h2{{font-size:26px;margin:0 0 6px}}h3{{margin:0;font-size:20px}}h4{{margin:18px 0 4px;font-size:14px;color:var(--ink2);font-weight:600}}
section{{background:#fff;border:1px solid var(--line);border-radius:12px;padding:26px;margin:22px 0}}.lead{{font-size:20px;color:var(--ink2);margin:8px 0 0}}.muted{{color:var(--ink2);margin:4px 0 12px}}
video{{width:100%;border-radius:8px;background:#111}}.tiles{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:14px}}.tile{{background:#f6f5f1;border-radius:8px;padding:12px 16px}}.tile b{{display:block;font-size:30px}}.tile span{{color:var(--ink2)}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:18px}}.card{{border:1px solid var(--line);border-radius:10px;padding:20px}}.verdict{{background:#f6f5f1;border-radius:8px;padding:14px}}.verdict p{{margin:8px 0 0}}.why{{font-weight:600}}
.chip{{display:inline-block;border-radius:6px;padding:3px 10px;font-weight:700;font-size:14px;border:2px solid;white-space:nowrap}}.good{{color:#006c10;border-color:#0aac23;background:#eefaf0}}.warn{{color:#6b4a00;border-color:#fbb315;background:#fff8e6}}.bad{{color:#a11f20;border-color:#dc3c3d;background:#fdeeee}}.maybe{{color:#174f8f;border-color:#257de0;background:#edf5fe}}.wait{{color:#444;border-color:#8a8a8a;background:#f3f3f3}}
.sim{{font-size:11px;font-weight:700;background:#191919;color:#fff;border-radius:4px;padding:2px 7px;vertical-align:middle}}
svg{{width:100%;height:auto;display:block}}.grid{{stroke:var(--line)}}.axis{{stroke:#a9a9a9;stroke-width:1.5}}.t{{font-size:12px;fill:var(--ink2)}}.h{{font-size:13px;font-weight:600;fill:var(--ink)}}.b,.b2{{font-weight:700;fill:var(--ink)}}
.card svg{{max-width:720px}}.card svg .t,.card svg .h{{font-size:18px}}circle{{stroke:#fff;stroke-width:1.5}}circle.before,i.before{{fill:var(--before);background:var(--before)}}circle.after,i.after{{fill:var(--after);background:var(--after)}}circle.recheck{{fill:#7a3fc4}}circle.wk1,i.wk1{{fill:var(--wk1);background:var(--wk1)}}.mean{{stroke:var(--ink);stroke-width:2}}.zone{{fill:#eefaf0}}.ci{{stroke:var(--ink);stroke-width:3;stroke-linecap:round}}.pt{{fill:var(--ink)}}
.legend i{{display:inline-block;width:12px;height:12px;border-radius:50%;margin:0 4px 0 12px}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;border-bottom:1px solid var(--line);padding:9px 4px}}td:last-child{{font-weight:700}}
@media(max-width:700px){{.cards{{grid-template-columns:1fr}}.tiles{{grid-template-columns:1fr 1fr}}}}
</style><main><h1>Parakh</h1><p class="lead">Try a cheap junction fix. Measure it. Keep it only if it works.</p>
{see}{acc}<section><h2>{intro}</h2><p class="muted">A fix is kept only if {rule}, chance is an unlikely explanation, and an unchanged junction was measured too.</p><div class="cards">{cards}</div></section>{real}
</main></html>'''
    (out / ("my_trial.html" if path else "report.html")).write_text(page, encoding="utf-8")
    print("wrote", out / ("my_trial.html" if path else "report.html"))


if __name__ == "__main__":
    main()
