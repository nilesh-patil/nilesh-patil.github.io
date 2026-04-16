#!/usr/bin/env python3
"""Draw the eight measured charts of the SimuCell3D post (December 2026 rewrite) as inline,
theme-aware SVG, and write the exact plotted values beside them.

  python build_charts.py            all eight
  python build_charts.py fig-lead   only that one

Reads ../data/{perf,speed,outcomes,rawperf}.json (the report's own data files) and writes
./datapoints/<id>.csv (exact values, with a source column: json file and key path) and
./out/<id>.svg. Positions use the exact values; the words printed on a chart are rounded
the way the post rounds them. Deterministic: same JSON, same bytes.

Build codes in the data: B0 = v1.0 as tagged, B1 = patched v1.0 (v1.0 with two crash
fixes), B7 = v2.1.0, B3..B6 = the four development builds. nov8 = the November benchmark
at 8 threads, b16 = the 16-thread repeat.

Output rules (the site's parser is fragile): one element per line, explicit closing tags,
currentColor only, one accent through var(--global-accent) that always means v2.1.0, no
ids except title and desc.
"""
import csv
import json
import math
import os
import statistics
import sys
from collections import OrderedDict

from chartkit import Lin, Log, bar, cross, dot, hair, mixed, polyline, ring, tw
from kit import Svg, f, line, path, poly_d, text

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
DP = os.path.join(HERE, "datapoints")
OUT = os.path.join(HERE, "out")
W = 720
SEC = 0.65          # opacity of secondary labels
FAINT = 0.45        # opacity of the development builds
NAME = {"B0": "v1.0", "B1": "patched v1.0", "B7": "v2.1.0"}


def load(name):
    with open(os.path.join(DATA, name + ".json"), encoding="utf8") as fh:
        return json.load(fh)


PERF = load("perf")
SPEED = load("speed")
OUTC = load("outcomes")
RAW = load("rawperf")


def write_csv(fid, header, rows):
    os.makedirs(DP, exist_ok=True)
    with open(os.path.join(DP, fid + ".csv"), "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])


def th(n):
    return f"{int(round(n)):,}"


def nearest_thousand(n):
    return f"{int(round(n / 1000.0)) * 1000:,}"


def spoken_time(h):
    """Hours the way the post says them: minutes under an hour, one decimal under ten hours."""
    if h < 1:
        return f"{round(h * 60):d} min"
    if h < 10:
        return f"{h:.1f} h"
    return f"{round(h):d} h"


def half_hours(h):
    """Hours to the nearest half, the way the post says them: 12.41 is 12½, 23.77 is 24."""
    v = round(h * 2) / 2.0
    return f"{int(v)}½" if v != int(v) else f"{int(v)}"


def times(r):
    return f"{r:.1f} times"


# ---------------------------------------------------------------- the small tissues
# 16-thread runs of the shipped files (arm a, 1e-7 s). The vesicle row pools the three settings at
# which patched v1.0 finishes (epsilon 1.5, 2 and 3), as the report's cost tab does.
SMALL = [("vesicle", "vesicle of 432 cells", ("T2_eps1.5", "T2_eps2.0", "T2_eps3.0")),
         ("tube", "tube of 192 cells", ("T4_tube",)),
         ("monolayer", "monolayer vesicle", ("T3_monolayer",)),
         ("multilayer", "multilayer vesicle", ("T3_multilayer",))]


def small_tissue(key):
    """Hours (GNU time, elapsed) of every 16-thread run of one small tissue on patched v1.0 and
    v2.1.0, the mean over the runs that finished, and the ratio of the two means."""
    label, variants = next((lab, v) for k, lab, v in SMALL if k == key)
    runs = {"B1": [], "B7": []}
    for i, r in enumerate(OUTC["all_runs"]["runs"]):
        if (r["bench"] == "b16" and r["threads"] == 16 and r["arm"] == "a" and r["dt"] == 1e-07
                and r["variant"] in variants and r["build"] in runs):
            runs[r["build"]].append((i, r))
    done = {b: [r["timev_h"] for _, r in runs[b] if r["outcome"] == "clean"] for b in runs}
    assert done["B1"] and done["B7"], key
    m1, m7 = statistics.mean(done["B1"]), statistics.mean(done["B7"])
    out = dict(key=key, label=label, runs=runs, done=done, mean1=m1, mean7=m7, ratio=m1 / m7)
    if key == "vesicle":
        # the same two means are in speed.json: v2.1.0's nine runs all finished, so its cost
        # block is its mean; the ratio of the finished runs' means is stored on its own
        blk = SPEED["cost"]["blocks"]["b16|eps_matched|B7"]
        assert blk["attempted"] == blk["usable"] == len(done["B7"]) == 9 and len(done["B1"]) == 8
        assert abs(m7 - blk["value"]) < 2e-3, (m7, blk["value"])
        assert abs(out["ratio"] - SPEED["cost"]["hours_ratio_usable_only"]["b16"]) < 2e-3, out["ratio"]
    if key == "tube":
        assert all(r["final_cells"] == 192 for b in runs for _, r in runs[b])
    return out


def swarm(values, scale, centre, r=4.0, gap=0.8, step=None):
    """Positions for a column of dots that share one category: each dot keeps its exact
    value on the value axis and is pushed sideways only as far as needed. Returns the
    sideways coordinate for each value, in the order given."""
    step = step or (2 * r + gap)
    placed = []
    out = [None] * len(values)
    for i in sorted(range(len(values)), key=lambda k: values[k]):
        p = scale(values[i])
        k = 0
        while True:
            cands = [0.0] if k == 0 else [k * step / 2.0, -k * step / 2.0]
            hit = None
            for c in cands:
                if all(math.hypot(c - q[0], p - q[1]) >= 2 * r + gap - 1e-9 for q in placed):
                    hit = c
                    break
            if hit is not None:
                break
            k += 1
        placed.append((hit, p))
        out[i] = centre + hit
    return out


def stub(svg, x, y, s, size=13, anchor=None, opacity=SEC, weight=None):
    """One plain label in its own text group."""
    svg.text_group(font_size=size, opacity=opacity)
    svg.add(text(x, y, s, size=None, anchor=anchor, weight=weight))
    svg.close()


# ====================================================================== fig-lead
def fig_lead():
    recs = PERF["runs"]["records"]
    long_runs = [(i, r) for i, r in enumerate(recs) if r["dt"] == 2.5e-08 and r["kind"] in ("full", "stage1")]
    b1 = [(i, r) for i, r in long_runs if r["build"] == "B1"]
    b7 = [(i, r) for i, r in long_runs if r["build"] == "B7"]
    b0 = [(i, r) for i, r in enumerate(recs) if r["dt"] == 2.5e-08 and r["build"] == "B0"]
    assert len(b1) == 6 and len(b7) == 7 and len(b0) == 3
    assert all(r["end_class"] == "REFINER_ABORT" for _, r in b1 + b0)
    hung = [(i, r) for i, r in b7 if r["end_class"] == "HANG_D9"]
    assert len(hung) == 1
    best1 = max(b1, key=lambda t: t[1]["peak_cells"])[1]
    best7 = max(b7, key=lambda t: t[1]["peak_cells"])[1]
    ratio = best7["peak_cells"] / best1["peak_cells"]
    peak0 = max(r["peak_cells"] for _, r in b0)
    assert peak0 == 128 and all(r["peak_cells"] == 128 for _, r in b0)
    to_target = sorted(r["h"]["150k"] for _, r in b7 if r["threads"] == 16 and r["h"]["150k"])
    assert len(to_target) == 2 and round(to_target[0]) == 42 and round(to_target[1]) == 42
    stops = sorted(r["final_cells"] for _, r in b1)
    # ---- datapoints
    rows = []
    for i, r in b1 + b7:
        for k, (h, n) in enumerate(r["curve"]):
            rows.append(["curve", r["id"], r["build"], NAME[r["build"]], r["bench"], r["threads"],
                         r["contact_state"], r["end_class"], h, n, f"perf.json runs.records[{i}].curve[{k}]"])
        rows.append(["end of run", r["id"], r["build"], NAME[r["build"]], r["bench"], r["threads"],
                     r["contact_state"], r["end_class"], r["wall_h_end"], r["final_cells"],
                     f"perf.json runs.records[{i}].wall_h_end, .final_cells"])
    for i, r in b0:
        rows.append(["peak, single mark", r["id"], r["build"], NAME[r["build"]], r["bench"], r["threads"],
                     r["contact_state"], r["end_class"], r["peak_cells_h"], r["peak_cells"],
                     f"perf.json runs.records[{i}].peak_cells_h, .peak_cells"])
    rows.append(["ratio on the chart, how far", f"{best7['id']} / {best1['id']}", "B7/B1", "", "", "", "", "",
                 "", repr(ratio), "perf.json runs.records peak_cells of the two runs (same values in "
                 "headline.largest_tissue.records)"])
    write_csv("fig-lead", ["role", "run", "build", "name", "benchmark", "threads", "output_path_state",
                           "end_class", "hours", "cells", "source"], rows)
    # ---- drawing
    xl, xr, ytop, ybot = 76, 628, 46, 352
    X = Lin(0, 48, xl, xr)
    Y = Lin(0, 160000, ybot, ytop)
    yax = ybot + 8
    H = yax + 54
    svg = Svg("fig-lead", W, H, "The growth run on v1.0, patched v1.0 and v2.1.0: cells over wall-clock hours",
              "Cell count over wall-clock hours for the growth run at a time step of 2.5e-8 s, on linear "
              "axes from 0 to 48 hours and 0 to 150,000 cells. Seven v2.1.0 runs climb to the top: the two "
              f"16-thread runs reach the 150,000-cell target in about 42 hours, one 8-thread run reaches it "
              "an hour later, three 8-thread runs are still growing at about 145,000 cells when the 48-hour "
              "limit ends them, and one 16-thread run hung at about 129,000 cells. Six patched v1.0 runs each "
              f"end in a cross between about {nearest_thousand(stops[0])} and {nearest_thousand(stops[-1])} "
              f"cells. The tagged v1.0 is a single cross at {peak0} cells, next to the origin. The best v2.1.0 "
              f"run got {ratio:.1f} times as far as the best patched v1.0 run.")
    # axes
    svg.open(stroke="currentColor", stroke_width=0.75, opacity=0.4, fill="none")
    svg.add(line(xl, yax, xr, yax))
    for v in (0, 12, 24, 36, 48):
        svg.add(line(X(v), yax, X(v), yax + 4))
    for v in (50000, 100000, 150000):
        svg.add(line(xl - 12, Y(v), xl - 8, Y(v)))
    svg.close()
    svg.add(hair(xl, Y(150000), xr, Y(150000), opacity=0.45, dash="4 4"))
    svg.add(hair(X(48), Y(150000), X(48), yax, opacity=0.45, dash="4 4"))
    svg.text_group(font_size=13, opacity=SEC)
    svg.add(text(16, 24, "cells", size=None))
    for v in (50000, 100000, 150000):
        svg.add(text(xl - 16, Y(v) + 4.5, th(v), size=None, anchor="end"))
    for v in (0, 12, 24, 36):
        svg.add(text(X(v), yax + 21, str(v), size=None, anchor="middle"))
    svg.add(text(X(48), yax + 21, "48, the limit", size=None, anchor="middle"))
    svg.add(text(xl, yax + 41, "hours since the start of the run", size=None))
    svg.add(text(xl + 4, Y(150000) - 9, "150,000-cell target", size=None))
    svg.close()
    # patched v1.0: grey ink, heavier at 16 threads; a cross where each run stopped
    for thr, sw in ((8, 1.0), (16, 1.6)):
        svg.open(stroke="currentColor", stroke_width=sw, opacity=0.55, fill="none", stroke_linejoin="round",
                 stroke_linecap="round")
        for _, r in b1:
            if r["threads"] == thr:
                svg.add(polyline([(X(h), Y(n)) for h, n in r["curve"]], stroke=None))
        svg.close()
    svg.open()
    for _, r in b1:
        svg.add(cross(X(r["wall_h_end"]), Y(r["final_cells"]), 4, sw=1.6))
    svg.close()
    # v2.1.0: the accent, heavier at 16 threads
    for thr, sw, op in ((8, 1.1, 0.7), (16, 2.0, None)):
        svg.open_accent(stroke="currentColor", stroke_width=sw, opacity=op, fill="none",
                        stroke_linejoin="round", stroke_linecap="round")
        for _, r in b7:
            if r["threads"] == thr:
                svg.add(polyline([(X(h), Y(n)) for h, n in r["curve"]], stroke=None))
        svg.close()
    hr = hung[0][1]
    xh0, xh1, yh = X(hr["last_progress_h"]), X(hr["wall_h_end"]), Y(hr["final_cells"])
    svg.open_accent()
    for _, r in b7:
        if r["end_class"] != "HANG_D9":
            svg.add(dot(X(r["wall_h_end"]), Y(r["final_cells"]), 3.4 if r["threads"] == 16 else 2.8))
    svg.add(line(xh0, yh, xh1 - 4.5, yh, stroke="currentColor", stroke_width=1.5, stroke_dasharray="2 3.5",
                 stroke_linecap="round", fill="none"))
    svg.add(ring(xh1, yh, 4, sw=1.6))
    svg.close()
    # v1.0 as tagged: one cross next to the origin
    x0, y0 = X(max(r["peak_cells_h"] for _, r in b0)), Y(peak0)
    svg.add(cross(x0, y0, 4.4, sw=1.9))
    svg.add(hair(x0 + 8, y0 - 3, x0 + 31, y0 - 9, opacity=0.5))
    mixed(svg, x0 + 36, y0 - 6,
          [("v1.0", dict(font_weight=600), False),
           (f"stopped at {peak0} cells, within seconds", dict(dx=7, font_size=13, fill_opacity=SEC), False)],
          size=14.5)
    # labels on the marks
    mixed(svg, X(41.3), Y(150000) - 9,
          [("v2.1.0", dict(font_weight=600), True),
           ("got there in 42 hours at 16 threads", dict(dx=7, font_size=13, fill_opacity=SEC), False)],
          anchor="end", size=14.5)
    cap = [r["final_cells"] for _, r in b7 if r["end_class"] == "WALL_CAP"]
    svg.open_accent()
    svg.text_group(font_size=13)
    svg.add(text(xr + 9, Y(sum(cap) / len(cap)) + 4.5, "8 threads", size=None))
    svg.close()
    svg.close()
    stub(svg, xh1 + 5, yh - 10, f"one run hung at {nearest_thousand(hr['final_cells'])} cells", anchor="end")
    xb, yb = X(23.5), Y(37000)
    svg.text_group(font_size=14.5)
    svg.add(text(xb, yb, "patched v1.0", size=None, weight=600))
    svg.close()
    svg.text_group(font_size=13, opacity=SEC)
    svg.add(text(xb, yb + 18, "six runs, each stopped between", size=None))
    svg.add(text(xb, yb + 35, f"{nearest_thousand(stops[0])} and {nearest_thousand(stops[-1])} cells", size=None))
    svg.close()
    # the multiplier, on the two marks it compares
    xm = X(best1["wall_h_end"])
    ya, ybm = Y(150000) + 3, Y(best1["final_cells"]) - 9
    svg.open(stroke="currentColor", stroke_width=1.1, fill="none", stroke_linecap="round", stroke_linejoin="round")
    svg.add(line(xm, ya, xm, ybm))
    svg.add(path(f"M{f(xm - 3.5)},{f(ya + 5.5)} L{f(xm)},{f(ya)} L{f(xm + 3.5)},{f(ya + 5.5)}"))
    svg.add(path(f"M{f(xm - 3.5)},{f(ybm - 5.5)} L{f(xm)},{f(ybm)} L{f(xm + 3.5)},{f(ybm - 5.5)}"))
    svg.close()
    ym = ybm - 20
    svg.text_group(font_size=15, text_anchor="end")
    svg.add(text(xm - 9, ym, times(ratio), size=None, weight=600))
    svg.close()
    stub(svg, xm - 9, ym + 18, "as far", anchor="end")
    svg.write(os.path.join(OUT, "fig-lead.svg"))


# ====================================================================== fig-mult
def mult_groups():
    """The rows of fig-mult, top to bottom. A group is one row label with one or two bars."""
    recs = PERF["runs"]["records"]
    rid = {r["id"]: (i, r) for i, r in enumerate(recs)}
    i7, r7 = rid["s16-at1-dt25-b7-full-r2"]
    i1, r1 = rid["s16-at1-dt25-b1-full-r2"]
    i0, r0 = rid["p16-dt25-b0"]
    assert r7["peak_cells"] == max(r["peak_cells"] for r in recs if r["build"] == "B7" and r["dt"] == 2.5e-08)
    assert r1["peak_cells"] == max(r["peak_cells"] for r in recs if r["build"] == "B1")
    assert 150000 <= r7["peak_cells"] < 151000 and r0["dt"] == r7["dt"] and r0["threads"] == r7["threads"]
    pooled = SPEED["speed_ratio"]["pooled"]["dt25_only"]["gm_milestones"]["value"]
    m60 = PERF["headline"]["b7_vs_b1"]["groups"]["b16_16_dt25_slow_full"]["milestones"]["60k"]
    assert abs(m60["h_b1_mean"] / m60["h_b7_mean"] - m60["b1_over_b7"]) < 1e-4
    ves = small_tissue("vesicle")
    cpu = {r["run"]: (i, r) for i, r in enumerate(PERF["threads"]["cpu_b16"])}
    ic7, c7 = cpu["nov:at1-dt25-b7"]
    ic1, c1 = cpu["nov:at1-dt25-b1"]
    assert c7["threads"] == c1["threads"] == 8 and c7["wall_h"] == c1["wall_h"] == 3.0
    busy7, busy1 = c7["cpu_util_pct_of_threads"], c1["cpu_util_pct_of_threads"]
    mem = next(r for r in PERF["memory"]["matched_b1_vs_b7_b16"]["records"] if r["cells"] == 60000)
    g1, g7 = statistics.mean(mem["rss_b1"]), statistics.mean(mem["rss_b7"])
    tot = OUTC["completion"]["nov8"]["totals_common20"]
    n0, n1, n7 = (tot[b]["completed"] for b in ("B0", "B1", "B7"))
    tests = {t["version"]: t["ctest_registered"] for t in OUTC["effort"]["tests"]}

    def bar_(key, v, note, a, b, src, word=None, below=None):
        return dict(key=key, v=v, word=word or times(v), note=note, below=below, a=a, b=b, src=src)

    return [
        dict(label="how far", own="150,000 cells in the growth run", bars=[
            bar_("far_patched", r7["peak_cells"] / r1["peak_cells"],
                 f"patched v1.0: {nearest_thousand(r1['peak_cells'])} cells", r7["peak_cells"], r1["peak_cells"],
                 f"perf.json runs.records[{i7}].peak_cells / runs.records[{i1}].peak_cells"),
            bar_("far_tagged", r7["peak_cells"] / r0["peak_cells"], None, r7["peak_cells"], r0["peak_cells"],
                 f"perf.json runs.records[{i7}].peak_cells / runs.records[{i0}].peak_cells (same time step, "
                 "16 threads)", word="about 1,000 times", below=f"v1.0: {r0['peak_cells']} cells, same time step")]),
        dict(label="how fast, the growth run", own=f"{half_hours(m60['h_b7_mean'])} hours to 60,000 cells", bars=[
            bar_("hours_growth", m60["b1_over_b7"], f"patched v1.0: {half_hours(m60['h_b1_mean'])} hours",
                 m60["h_b7_mean"], m60["h_b1_mean"],
                 "perf.json headline.b7_vs_b1.groups.b16_16_dt25_slow_full.milestones.60k.b1_over_b7, "
                 ".h_b7_mean, .h_b1_mean (16 threads, two runs of each build; over all 8 matched run pairs "
                 f"at 2.5e-8 s the ratio is {pooled}, speed.json speed_ratio.pooled.dt25_only.gm_milestones)")]),
        dict(label="how fast, a small tissue", own=f"vesicle of 432 cells in {half_hours(ves['mean7'])} hours", bars=[
            bar_("hours_vesicle", ves["ratio"], f"patched v1.0: {half_hours(ves['mean1'])} hours",
                 ves["mean7"], ves["mean1"],
                 "mean GNU time hours of the finished 16-thread vesicle runs at epsilon 1.5, 2 and 3: "
                 "outcomes.json all_runs.runs[].timev_h (9 runs of v2.1.0, 8 of patched v1.0); checked "
                 "with speed.json cost.blocks[b16|eps_matched|B7].value and "
                 "cost.hours_ratio_usable_only.b16")]),
        dict(label="cores kept busy", own=f"{round(busy7)}% of 8 cores in the growth run", bars=[
            bar_("busy", busy7 / busy1, f"patched v1.0: {round(busy1)}%", busy7, busy1,
                 f"perf.json threads.cpu_b16[{ic7}].cpu_util_pct_of_threads / threads.cpu_b16[{ic1}]"
                 ".cpu_util_pct_of_threads (GNU time CPU share, 8 threads, three-hour growth runs)")]),
        dict(label="memory", own=f"{round(g7)} GiB at 60,000 cells", bars=[
            bar_("memory", mem["b1_over_b7"], f"patched v1.0: {round(g1)} GiB", g7, g1,
                 "perf.json memory.matched_b1_vs_b7_b16.records[cells=60000].b1_over_b7, mean of .rss_b7, "
                 "mean of .rss_b1")]),
        dict(label="cases finished", own=f"{n7} of 20", bars=[
            bar_("cases_patched", n7 / n1, f"patched v1.0: {n1}", n7, n1,
                 "outcomes.json completion.nov8.totals_common20.B7.completed / .B1.completed"),
            bar_("cases_tagged", n7 / n0, f"v1.0: {n0}", n7, n0,
                 "outcomes.json completion.nov8.totals_common20.B7.completed / .B0.completed")]),
        dict(label="tests", own=f"{tests['v2.1.0']} registered", rule=True, bars=[
            bar_("tests", tests["v2.1.0"] / tests["v1.0"], f"v1.0: {tests['v1.0']}", tests["v2.1.0"],
                 tests["v1.0"], "outcomes.json effort.tests[2].ctest_registered / effort.tests[0]"
                 ".ctest_registered")]),
    ]


def fig_mult():
    G = mult_groups()
    assert [times(b["v"]) for g in G for b in g["bars"] if b["key"] != "far_tagged"] == [
        "1.6 times", "1.9 times", "2.9 times", "1.7 times", "1.7 times", "2.1 times", "2.8 times", "2.7 times"]
    write_csv("fig-mult", ["key", "row", "multiplier", "label_on_chart", "v2.1.0_value", "other_value",
                           "other_build_words", "source"],
              [[b["key"], g["label"], repr(b["v"]), b["word"], repr(b["a"]), repr(b["b"]), b["note"] or b["below"],
                b["src"]] for g in G for b in g["bars"]])
    x0, u = 232, 112

    def XV(v):
        return x0 + (v - 1) * u
    ytop, pitch = 66, 52
    ys, y = [], ytop
    for g in G:
        if g.get("rule"):
            y += 14                     # tests are not a run outcome: a rule and a wider gap above them
        ys.append(y)
        y += pitch + (15 if any(b["below"] for b in g["bars"]) else 0)
    ybase = ys[-1] + 28
    H = ys[-1] + 44
    svg = Svg("fig-mult", W, H, "v2.1.0 in multiples of v1.0",
              "Seven rows, each with a short bar that starts at one, the level of v1.0, and ends at the "
              "multiple v2.1.0 reaches. How far the growth run gets: 1.6 times the best patched v1.0 run, and "
              "about a thousand times the tagged v1.0 at the same time step, drawn as an arrow running off "
              "the scale. How fast on the growth run: patched v1.0 takes 1.9 times as long to 60,000 cells, "
              "24 hours and 12½. How fast on a small tissue: a vesicle of 432 cells takes patched v1.0 2.9 "
              "times as long, 15½ hours and 5½. Cores kept busy over a three-hour growth run with 8 threads: "
              "78% of 8 cores, 1.7 times the 47% of patched v1.0. Memory: patched v1.0 needs 1.7 times as "
              "much at 60,000 cells. Cases finished of 20: 2.1 times patched v1.0 and 2.8 times v1.0. Under "
              "a rule, registered tests: 2.7 times v1.0.")
    svg.add(hair(x0, 36, x0, ybase, opacity=0.5))
    svg.add(hair(XV(2), 36, XV(2), ybase, opacity=0.18))
    svg.add(hair(XV(3), 36, XV(3), ybase, opacity=0.18))
    mixed(svg, 16, 24, [("v2.1.0", dict(font_weight=600), True),
                        ("in multiples of v1.0", dict(dx=6, font_size=13, fill_opacity=SEC), False)], size=14.5)
    svg.text_group(font_size=13, opacity=SEC, text_anchor="middle")
    svg.add(text(x0, 24, "the same", size=None))
    svg.add(text(XV(2), 24, "twice", size=None))
    svg.add(text(XV(3), 24, "three times", size=None))
    svg.close()
    for g, y in zip(G, ys):
        if g.get("rule"):
            svg.add(hair(16, y - 33, W - 16, y - 33, opacity=0.3))
        svg.text_group(font_size=14.5)
        svg.add(text(16, y, g["label"], size=None))
        svg.close()
        svg.open_accent()
        svg.text_group(font_size=13)
        svg.add(text(16, y + 18, g["own"], size=None))
        svg.close()
        svg.close()
        for bi, b in enumerate(g["bars"]):
            yb = y + 4.5 if len(g["bars"]) == 1 else y - 4.5 + bi * 20
            svg.open_accent()
            if b["v"] <= 3.2:
                svg.add(bar(x0, XV(b["v"]), yb, 7))
                xe = XV(b["v"])
            else:
                # off the scale: a broken bar that ends in an arrowhead
                xa, xg, xe = XV(3) + 14, XV(3) + 21, XV(3) + 36
                svg.add(path(poly_d([(x0, yb - 3.5), (xa + 2, yb - 3.5), (xa - 2, yb + 3.5), (x0, yb + 3.5)]),
                             fill="currentColor", stroke="none"))
                svg.add(path(poly_d([(xg + 2, yb - 3.5), (xe, yb - 3.5), (xe, yb + 3.5), (xg - 2, yb + 3.5)]),
                             fill="currentColor", stroke="none"))
                svg.add(path(poly_d([(xe, yb - 7.5), (xe + 12, yb), (xe, yb + 7.5)]), fill="currentColor",
                             stroke="none"))
                xe += 12
            svg.close()
            parts = [(b["word"], dict(font_weight=600), False)]
            if b["note"]:
                parts.append((b["note"], dict(dx=8, font_size=13, fill_opacity=SEC), False))
            mixed(svg, xe + 9, yb + 5, parts, size=14.5)
            if b["below"]:
                stub(svg, xe + 9, yb + 22, b["below"])
    svg.write(os.path.join(OUT, "fig-mult.svg"))


# ====================================================================== fig-speed
MS = [("1k", 1000), ("5k", 5000), ("10k", 10000), ("30k", 30000), ("60k", 60000), ("100k", 100000),
      ("150k", 150000)]


def fig_speed():
    gkey = "b16_16_dt25_slow_full"
    g = PERF["headline"]["b7_vs_b1"]["groups"][gkey]
    base = f"perf.json headline.b7_vs_b1.groups.{gkey}"
    rows, data = [], []
    for k, n in MS:
        m = g["milestones"][k]
        h7 = [h for h in m["h_b7"] if h is not None]
        h1 = [h for h in m["h_b1"] if h is not None]
        for j, h in enumerate(m["h_b7"]):
            rows.append([n, "B7", "v2.1.0", g["b7_runs"][j], h, "", f"{base}.milestones.{k}.h_b7[{j}]"])
        for j, h in enumerate(m["h_b1"]):
            rows.append([n, "B1", "patched v1.0", g["b1_runs"][j], h, "", f"{base}.milestones.{k}.h_b1[{j}]"])
        r = m.get("b1_over_b7")
        if r:
            rows.append([n, "B1/B7", "ratio of the two means", "", "", repr(r), f"{base}.milestones.{k}.b1_over_b7"])
        data.append((n, h7, h1, r))
    write_csv("fig-speed", ["cells", "build", "name", "run", "hours_to_reach", "ratio", "source"], rows)
    ends = sorted(e[2] for e in g["b1_end"])
    xl, xr = 196, 632
    X = Log(0.03, 50, xl, xr)
    y0, pitch = 64, 42
    yax = y0 + pitch * (len(data) - 1) + 30
    H = yax + 62
    svg = Svg("fig-speed", W, H, "Hours to reach the same cell count, patched v1.0 and v2.1.0",
              "One row per cell count from 1,000 to 150,000, on a logarithmic time axis, for the growth run at "
              "16 threads and a time step of 2.5e-8 s, two runs of each build. In each row a dot for v2.1.0 "
              "and a dot for patched v1.0 are joined by a bar whose length is the ratio of the two times. "
              "1,000 cells: 3 minutes and 5 minutes, 1.6 times. 5,000 cells: 26 and 52 minutes, 2.0 times. "
              "10,000 cells: 1.1 and 2.2 hours, 2.0 times. 30,000 cells: 4.7 and 9.2 hours, 2.0 times. 60,000 "
              "cells: 12½ and 24 hours, 1.9 times. v2.1.0 goes on to 100,000 cells in 24 hours and 150,000 in "
              f"42 hours; the two patched v1.0 runs stopped at about {nearest_thousand(ends[0])} and "
              f"{nearest_thousand(ends[1])} cells.")
    # axis
    svg.open(stroke="currentColor", stroke_width=0.75, opacity=0.4, fill="none")
    svg.add(line(xl, yax, xr, yax))
    for v in (0.1, 1, 10):
        svg.add(line(X(v), yax, X(v), yax + 4))
    svg.close()
    svg.text_group(font_size=13, opacity=SEC)
    svg.add(text(16, 24, "time to reach", size=None))
    svg.add(text(X(0.1), yax + 21, "6 minutes", size=None, anchor="middle"))
    svg.add(text(X(1), yax + 21, "1 hour", size=None, anchor="middle"))
    svg.add(text(X(10), yax + 21, "10 hours", size=None, anchor="middle"))
    svg.add(text(16, yax + 46, "Log time axis: bars of equal length are equal ratios. 16 threads, 2.5e-8 s, "
                 "two runs of each build.", size=None))
    svg.add(text(xl + 12, y0 + 5.5 * pitch + 4.5, f"patched v1.0 stopped at {nearest_thousand(ends[0])} and "
                 f"{nearest_thousand(ends[1])} cells", size=None))
    svg.close()
    svg.text_group(font_size=14)
    for i, (n, h7, h1, r) in enumerate(data):
        svg.add(text(16, y0 + i * pitch + 4.5, f"{th(n)} cells", size=None))
    svg.close()
    for i, (n, h7, h1, r) in enumerate(data):
        y = y0 + i * pitch
        m7 = statistics.mean(h7)
        # at 60,000 cells the two times are said to the half hour (12½ and 24), so that the pair
        # printed beside the 1.9 does not read as exactly twice
        say = (lambda h: half_hours(h) + " h") if n == 60000 else spoken_time
        if h1:
            m1 = statistics.mean(h1)
            svg.add(line(X(m7), y, X(m1), y, stroke="currentColor", stroke_width=3, opacity=0.35, fill="none"))
            svg.open()
            for h in h1:
                svg.add(dot(X(h), y, 4.2))
            svg.close()
        svg.open_accent()
        for h in h7:
            svg.add(dot(X(h), y, 4.2))
        svg.text_group(font_size=13.5, text_anchor="end")
        svg.add(text(X(min(h7)) - 10, y + 4.5, say(m7), size=None))
        svg.close()
        svg.close()
        if h1:
            svg.text_group(font_size=13.5)
            svg.add(text(X(max(h1)) + 10, y + 4.5, say(m1), size=None))
            svg.close()
            svg.text_group(font_size=14.5, text_anchor="middle")
            svg.add(text((X(m7) + X(m1)) / 2, y - 11, times(r), size=None, weight=600))
            svg.close()
    # build names, on the first row
    n, h7, h1, r = data[0]
    svg.open_accent()
    svg.text_group(font_size=14.5, text_anchor="end")
    svg.add(text(X(min(h7)) - 55, y0 + 4.5, "v2.1.0", size=None, weight=600))
    svg.close()
    svg.close()
    svg.text_group(font_size=14.5)
    svg.add(text(X(max(h1)) + 55, y0 + 4.5, "patched v1.0", size=None, weight=600))
    svg.close()
    svg.write(os.path.join(OUT, "fig-speed.svg"))


# ====================================================================== fig-memory
MEM_RUNS = [("s16-at1-dt25-b1-full-r2", "B1"), ("s16-at1-dt25-b1-full-r3", "B1"),
            ("s16-at1-dt25-b7-full-r2", "B7"), ("s16-at1-dt25-b7-full-r3", "B7")]


def fig_memory():
    mruns = PERF["memory"]["runs_b16"]
    idx = {r["run"]: i for i, r in enumerate(mruns)}
    series, rows = OrderedDict(), []
    for rid, b in MEM_RUNS:
        i = idx[rid]
        r = mruns[i]
        assert r["build"] == b and r["threads"] == 16 and r["dt"] == 2.5e-08 and r["peak_swap_gib"] == 0.0
        pts = []
        for k, (h, n, g, sw) in enumerate(r["points"]):
            note = "drawn"
            if b == "B1" and k == len(r["points"]) - 1:
                note = "not drawn: sampled as the run was ending"
            else:
                pts.append((n, g))
            rows.append(["sample", rid, b, NAME[b], h, n, g, sw, note, f"perf.json memory.runs_b16[{i}].points[{k}]"])
        rows.append(["peak", rid, b, NAME[b], "", r["peak_cells"], r["peak_rss_gib_timev"], "", "end mark",
                     f"perf.json memory.runs_b16[{i}].peak_cells, .peak_rss_gib_timev"])
        series[rid] = dict(build=b, pts=pts, peak=(r["peak_cells"], r["peak_rss_gib_timev"]))
    matched = PERF["memory"]["matched_b1_vs_b7_b16"]["records"]
    marks = []
    for want in (10000, 60000, 90000):
        j, m = next((j, m) for j, m in enumerate(matched) if m["cells"] == want)
        marks.append((want, statistics.mean(m["rss_b1"]), statistics.mean(m["rss_b7"]), m["b1_over_b7"]))
        rows.append(["ratio at matched size", "", "B1/B7", "", "", want, repr(m["b1_over_b7"]), "",
                     f"rss_b1 {m['rss_b1']} over rss_b7 {m['rss_b7']}",
                     f"perf.json memory.matched_b1_vs_b7_b16.records[{j}]"])
    write_csv("fig-memory", ["role", "run", "build", "name", "hours", "cells", "rss_gib_or_ratio", "swap_gib",
                             "note", "source"], rows)
    xl, xr, ytop, ybot = 60, 640, 40, 330
    X = Lin(0, 152000, xl, xr)
    Y = Lin(0, 24, ybot, ytop)
    yax = ybot + 8
    H = yax + 50
    p1 = max(s["peak"] for s in series.values() if s["build"] == "B1")
    p7 = max(s["peak"] for s in series.values() if s["build"] == "B7")
    svg = Svg("fig-memory", W, H, "Resident memory by cell count, patched v1.0 and v2.1.0",
              "Resident memory in GiB by the number of cells for the growth run at 16 threads and a time "
              "step of 2.5e-8 s, two runs of each build. v2.1.0 is a straight line that reaches about "
              f"{round(p7[1])} GiB at 150,000 cells. Patched v1.0 climbs more steeply and bends upward, to "
              f"about {round(p1[1])} GiB at {nearest_thousand(p1[0])} cells, where its longer run stopped. "
              "Patched v1.0 holds 1.4 times as much memory as v2.1.0 at 10,000 cells, 1.7 times at 60,000 "
              "cells (14 GiB and 8 GiB) and 1.8 times at 90,000 cells.")
    svg.open(stroke="currentColor", stroke_width=0.75, opacity=0.4, fill="none")
    svg.add(line(xl, yax, xr, yax))
    for v in (10000, 60000, 90000, 150000):
        svg.add(line(X(v), yax, X(v), yax + 4))
    for v in (10, 20):
        svg.add(line(xl - 12, Y(v), xl - 8, Y(v)))
    svg.close()
    svg.text_group(font_size=13, opacity=SEC)
    svg.add(text(16, 24, "resident memory", size=None))
    svg.add(text(xl - 16, Y(10) + 4.5, "10 GiB", size=None, anchor="end"))
    svg.add(text(xl - 16, Y(20) + 4.5, "20 GiB", size=None, anchor="end"))
    for v in (10000, 60000, 90000):
        svg.add(text(X(v), yax + 21, th(v), size=None, anchor="middle"))
    svg.add(text(X(150000), yax + 21, "150,000 cells", size=None, anchor="middle"))
    svg.close()
    # curves
    svg.open(stroke="currentColor", stroke_width=1.5, fill="none", stroke_linejoin="round", stroke_linecap="round")
    for s in series.values():
        if s["build"] == "B1":
            svg.add(polyline([(X(n), Y(g)) for n, g in s["pts"]] + [(X(s["peak"][0]), Y(s["peak"][1]))], stroke=None))
    svg.close()
    svg.open()
    for s in series.values():
        if s["build"] == "B1":
            svg.add(cross(X(s["peak"][0]), Y(s["peak"][1]), 4, sw=1.6))
    svg.close()
    svg.open_accent(stroke="currentColor", stroke_width=2, fill="none", stroke_linejoin="round",
                    stroke_linecap="round")
    for s in series.values():
        if s["build"] == "B7":
            svg.add(polyline([(X(n), Y(g)) for n, g in s["pts"]] + [(X(s["peak"][0]), Y(s["peak"][1]))], stroke=None))
    svg.close()
    svg.open_accent()
    for s in series.values():
        if s["build"] == "B7":
            svg.add(dot(X(s["peak"][0]), Y(s["peak"][1]), 3.4))
    svg.close()
    # the ratio at three sizes, on the gap it measures
    for n, g1, g7, r in marks:
        x = X(n)
        svg.add(hair(x, Y(g7) + 3, x, yax, opacity=0.3, dash="2 4"))
        if n == 10000:
            svg.add(line(x, Y(g1), x, Y(g7), stroke="currentColor", stroke_width=1.6, fill="none"))
            svg.add(hair(x, Y(g1) - 4, x, Y(g1) - 26, opacity=0.5))
            svg.text_group(font_size=14.5, text_anchor="middle")
            svg.add(text(x + 4, Y(g1) - 32, times(r), size=None, weight=600))
            svg.close()
            continue
        ya, yb = Y(g1) + 3, Y(g7) - 4
        svg.open(stroke="currentColor", stroke_width=1.1, fill="none", stroke_linecap="round", stroke_linejoin="round")
        svg.add(line(x, ya, x, yb))
        svg.add(path(f"M{f(x - 3.5)},{f(ya + 5.5)} L{f(x)},{f(ya)} L{f(x + 3.5)},{f(ya + 5.5)}"))
        svg.add(path(f"M{f(x - 3.5)},{f(yb - 5.5)} L{f(x)},{f(yb)} L{f(x + 3.5)},{f(yb - 5.5)}"))
        svg.close()
        svg.text_group(font_size=14.5)
        svg.add(text(x + 9, ya + (0.4 if n == 60000 else 0.56) * (yb - ya), times(r), size=None, weight=600))
        svg.close()
        if n == 60000:
            stub(svg, x - 15, Y(g1) - 5, f"{round(g1)} GiB", anchor="end", opacity=None, size=13.5) # clear of the upper run
            svg.open_accent()
            svg.text_group(font_size=13.5)
            svg.add(text(x + 8, Y(g7) + 17, f"{round(g7)} GiB", size=None))
            svg.close()
            svg.close()
    # names at the line ends
    xe, ye = X(p1[0]) + 12, Y(p1[1]) + 1
    svg.text_group(font_size=14.5)
    svg.add(text(xe, ye, "patched v1.0", size=None, weight=600))
    svg.close()
    stub(svg, xe, ye + 18, f"{round(p1[1])} GiB at {nearest_thousand(p1[0])} cells,")
    stub(svg, xe, ye + 35, "where the run stopped")
    mixed(svg, xr, Y(11.2), [("v2.1.0", dict(font_weight=600), True)], anchor="end", size=14.5)
    stub(svg, xr, Y(11.2) + 18, f"{round(p7[1])} GiB at 150,000 cells", anchor="end")
    svg.write(os.path.join(OUT, "fig-memory.svg"))


# ====================================================================== fig-cases
T1_DT = [("T1|T1_dt1e-07|dt=1e-07|arm=a", "time step 1e-7 s, as shipped"),
         ("T1|T1_dt5e-08|dt=5e-08|arm=a", "5e-8 s"),
         ("T1|T1_dt2.5e-08|dt=2.5e-08|arm=a", "2.5e-8 s"),
         ("T1|T1_dt1.25e-08|dt=1.25e-08|arm=a", "1.25e-8 s")]
CASES = [("growth run", k, lab) for k, lab in T1_DT]
CASES += [("vesicle", f"T2|T2_eps{e}|dt=1e-07|arm=a", f"ε {lab}")
          for e, lab in (("1.0", "1"), ("1.5", "1.5"), ("2.0", "2"), ("3.0", "3"), ("4.0", "4"))]
CASES += [("vesicle layers", "T3|T3_monolayer|dt=1e-07|arm=a", "monolayer"),
          ("vesicle layers", "T3|T3_multilayer|dt=1e-07|arm=a", "multilayer"),
          ("vesicle layers", "T3|T3_long|dt=1e-07|arm=a", "long file"),
          ("vesicle layers", "T3|T3_monolayer_long|dt=1e-07|arm=a", "monolayer, long file"),
          ("tube", "T4|T4_tube|dt=1e-07|arm=a", ""),
          ("analytic checks", "T5|T5_sphere|dt=1e-07|arm=a", "one cell"),
          ("analytic checks", "T5|T5_laplace|dt=1e-07|arm=a", "one cell, Laplace pressure"),
          ("analytic checks", "T5|T5_2sph_stable|dt=1e-07|arm=a", "two cells apart"),
          ("analytic checks", "T5|T5_2sph_stable_l15|dt=1e-07|arm=a", "two cells apart, variant"),
          ("analytic checks", "T5|T5_2sph_contact|dt=1e-07|arm=a", "two cells touching"),
          ("analytic checks", "T5|T5_2sph_contact_l15|dt=1e-07|arm=a", "two cells touching, variant")]
FINISHED = ("clean", "clean-at-cap")
SIDE = {"degraded-removals": "cells removed", "tissue-lost": "tissue lost",
        "hang": "hung"}


def fig_cases():
    comp = OUTC["completion"]["nov8"]
    common = OUTC["completion"]["common20_cases"]
    assert sorted(k for _, k, _ in CASES) == sorted(common)
    cidx = {c["case"]: (i, c) for i, c in enumerate(comp["cases"])}
    builds = ("B0", "B1", "B7")
    rows, grid = [], []
    for order, (group, key, lab) in enumerate(CASES):
        i, c = cidx[key]
        grid.append((group, lab, {b: c[b] for b in builds}))
        for b in builds:
            rows.append([order, group, lab, key, b, NAME[b], c[b], "yes" if c[b] in FINISHED else "no",
                         c.get(b + "_runs", ""), c.get(b + "_nclean", ""),
                         f"outcomes.json completion.nov8.cases[{i}].{b}"])
    totals = {b: sum(g[2][b] in FINISHED for g in grid) for b in builds}
    for b in builds:
        assert totals[b] == comp["totals_common20"][b]["completed"], (b, totals[b])
        rows.append(["", "total finished of 20", "", "", b, NAME[b], totals[b], "", "", "",
                     f"outcomes.json completion.nov8.totals_common20.{b}.completed"])
    assert (totals["B0"], totals["B1"], totals["B7"]) == (6, 8, 17)
    seen = {g[2][b] for g in grid for b in builds}
    assert seen <= {"clean", "clean-at-cap", "abort", "degraded-removals", "tissue-lost"}, seen
    write_csv("fig-cases", ["order", "group", "case_label", "case_key", "build", "name", "outcome", "finished",
                            "runs", "runs_clean", "source"], rows)
    xs = {"B0": 386, "B1": 470, "B7": 554}
    yhead, y0, rp, gap = 26, 60, 15.5, 8
    ys, y, prev = [], y0, None
    for group, lab, st in grid:
        if prev is not None and group != prev:
            y += gap
        ys.append(y)
        prev = group
        y += rp
    yrule = ys[-1] + 15
    ytot = yrule + 23
    yb1, yb2 = ytot + 16, ytot + 38
    ynote = yb2 + 30
    H = ynote + 28
    svg = Svg("fig-cases", W, H, "How each of the 20 cases ended on v1.0, patched v1.0 and v2.1.0",
              "A grid of 20 test cases in rows, grouped by tissue, with three builds in columns, from the "
              "November benchmark at 8 threads. A filled dot is a case in which every run finished, a cross "
              "one in which a run stopped with an error, an open circle one that finished after removing cells, and a "
              f"struck-through circle one that lost most of its tissue. v1.0 finished {totals['B0']} cases, "
              f"patched v1.0 {totals['B1']} and v2.1.0 {totals['B7']}: {totals['B7'] / totals['B0']:.1f} times "
              f"v1.0 and {totals['B7'] / totals['B1']:.1f} times patched v1.0. The three cases v2.1.0 did not "
              "finish are the growth run at the shipped time step, where it removed cells, and two cases "
              "where it lost most of the tissue; both v1.0 builds stopped with an error on all three.")
    # key for the two marks every column uses
    svg.add(dot(22, yhead - 4.5, 4))
    svg.add(cross(104, yhead - 4.5, 3.4, sw=1.4))
    svg.text_group(font_size=13, opacity=SEC)
    svg.add(text(32, yhead, "finished", size=None))
    svg.add(text(114, yhead, "stopped with an error", size=None))
    svg.close()
    svg.text_group(font_size=14, text_anchor="middle")
    svg.add(text(xs["B0"], yhead, "v1.0", size=None))
    svg.add(text(xs["B1"], yhead, "patched v1.0", size=None))
    svg.close()
    mixed(svg, xs["B7"], yhead, [("v2.1.0", dict(font_weight=600), True)], anchor="middle", size=14)
    # row labels
    svg.text_group(font_size=13.5)
    prev = None
    for (group, lab, st), y in zip(grid, ys):
        if group != prev:
            svg.add(text(16, y + 4.5, group, size=None))
        prev = group
        if lab:
            svg.add(text(128, y + 4.5, lab, size=None, opacity=SEC))
    svg.close()

    def mark(b, x, y, s):
        if s in FINISHED:
            svg.add(dot(x, y, 4))
        elif s == "abort":
            svg.add(cross(x, y, 3.3, sw=1.4))
        elif s == "degraded-removals":
            svg.add(ring(x, y, 3.8, sw=1.5))
        else:
            svg.add(ring(x, y, 3.8, sw=1.5))
            svg.add(line(x - 5.4, y + 5.4, x + 5.4, y - 5.4, stroke="currentColor", stroke_width=1.5,
                         stroke_linecap="round", fill="none"))
    for b in builds:
        if b == "B7":
            svg.open_accent()
        else:
            svg.open()
        for (group, lab, st), y in zip(grid, ys):
            mark(b, xs[b], y, st[b])
        svg.close()
    # what the open marks in the v2.1.0 column mean, written beside them
    svg.open_accent()
    svg.text_group(font_size=13)
    for (group, lab, st), y in zip(grid, ys):
        if st["B7"] not in FINISHED:
            svg.add(text(xs["B7"] + 14, y + 4.5, SIDE[st["B7"]], size=None))
    svg.close()
    svg.close()
    # totals and the two multipliers
    svg.add(hair(16, yrule, xs["B7"] + 150, yrule, opacity=0.35))
    svg.text_group(font_size=13.5)
    svg.add(text(16, ytot, "cases finished, of 20", size=None))
    svg.close()
    svg.text_group(font_size=16, text_anchor="middle", font_weight=600)
    svg.add(text(xs["B0"], ytot, str(totals["B0"]), size=None))
    svg.add(text(xs["B1"], ytot, str(totals["B1"]), size=None))
    svg.close()
    mixed(svg, xs["B7"], ytot, [(str(totals["B7"]), dict(font_weight=600), True)], anchor="middle", size=16)
    svg.open(stroke="currentColor", stroke_width=0.9, opacity=0.6, fill="none", stroke_linejoin="round",
             stroke_linecap="round")
    for b, yb in (("B1", yb1), ("B0", yb2)):
        svg.add(path(f"M{f(xs[b])},{f(ytot + 7)} L{f(xs[b])},{f(yb)} L{f(xs['B7'] + (0 if b == 'B0' else -4))},{f(yb)} "
                     f"L{f(xs['B7'] + (0 if b == 'B0' else -4))},{f(ytot + 7)}"))
    svg.close()
    svg.text_group(font_size=14.5)
    svg.add(text(xs["B7"] + 14, yb1 + 1, times(totals["B7"] / totals["B1"]), size=None, weight=600))
    svg.add(text(xs["B7"] + 14, yb2 + 3, times(totals["B7"] / totals["B0"]), size=None, weight=600))
    svg.close()
    stub(svg, 16, ynote, "November benchmark, 8 threads. Finished means every run of the case reached its end,",
         size=12.5)
    stub(svg, 16, ynote + 16, "or its planned time limit, with no cell removed as unstable.", size=12.5)
    svg.write(os.path.join(OUT, "fig-cases.svg"))


# ====================================================================== fig-path
def fig_path():
    contact = [(i, c) for i, c in enumerate(PERF["two_state"]["contact"]) if c["threads"] == 8]
    fast = [c for _, c in contact if c["contact_state"] == "fast"]
    slow = [c for _, c in contact if c["contact_state"] == "slow"]
    sep = PERF["two_state"]["separator"][0]
    assert sep["threads"] == 8 and len(fast) == sep["n_fast"] == 16 and len(slow) == sep["n_slow"] == 15
    assert {c["path_len"] for c in fast} == {24, 25} and {c["path_len"] for c in slow} == {29, 31, 32}
    assert all(8000 <= c["cells"] <= 9000 for _, c in contact)
    mf = statistics.median(c["contact_ms_per_1k"] for c in fast)
    ms = statistics.median(c["contact_ms_per_1k"] for c in slow)
    ratio = sep["ratio_slow_over_fast_medians"]
    assert abs(ms / mf - ratio) < 6e-4 and f"{ms / mf:.2f}" == "1.18"
    whole = PERF["two_state"]["whole_run_slow_over_fast"]["pairs"]
    rows = []
    for i, c in contact:
        rows.append(["run", c["build"], NAME.get(c["build"], "development build"), c["run"], c["path_len"],
                     c["cells"], repr(c["contact_ms_per_1k"]),
                     f"contact ms per 1,000 cells, 8 threads, {c['contact_state']}",
                     f"perf.json two_state.contact[{i}]"])
    rows.append(["median tick", "", "", "16 runs, path of 24 or 25 characters", "", "", repr(mf),
                 "median of the rows above with path_length 24 or 25", "computed from perf.json two_state.contact"])
    rows.append(["median tick", "", "", "15 runs, path of 29 to 32 characters", "", "", repr(ms),
                 "median of the rows above with path_length 29 to 32", "computed from perf.json two_state.contact"])
    rows.append(["ratio on the chart", "", "", "long path over short path, ratio of the medians", "", "", repr(ratio),
                 f"medians here {mf} and {ms}", "perf.json two_state.separator[0].ratio_slow_over_fast_medians"])
    rows.append(["dotted line, not a measurement here", "", "", "the switch between 27 and 28 characters", 27.5, "",
                 "", "from the report's separate test of ten runs, whose runs are not in the four json files; "
                 "no run plotted here has a path of 26, 27 or 28 characters",
                 "perf.json two_state._src (fast <= 27 chars, slow >= 28)"])
    for j, w in enumerate(whole[:2]):
        rows.append(["not drawn", w["build"], NAME[w["build"]], f"{w['slow']} over {w['fast']}", "", 125000,
                     repr(w["ratio"]["125k"]), "hours to 125,000 cells, long path over short path, 16 threads",
                     f"perf.json two_state.whole_run_slow_over_fast.pairs[{j}].ratio.125k"])
    write_csv("fig-path", ["role", "build", "name", "run", "path_length", "cells", "value", "what", "source"], rows)
    xl, xr, ytop, ybot = 112, 648, 62, 252
    XB = Lin(23, 33, xl, xr)
    YB = Lin(0, 180, ybot, ytop)       # from zero, so the two heights compare as the ratio does
    H = ybot + 60
    svg = Svg("fig-path", W, H, "Contact search time by the length of the output path",
              "Time in the contact search, in milliseconds per 1,000 cells, by the number of characters in "
              "the output path, for 31 growth runs of v2.1.0 and the development builds with 8 threads, on "
              f"an axis that starts at zero. The 16 runs with a path of 24 or 25 characters lie between "
              f"{round(min(c['contact_ms_per_1k'] for c in fast))} and "
              f"{round(max(c['contact_ms_per_1k'] for c in fast))} milliseconds, median {round(mf)}. The 15 "
              f"runs with a path of 29 to 32 characters lie between "
              f"{round(min(c['contact_ms_per_1k'] for c in slow))} and "
              f"{round(max(c['contact_ms_per_1k'] for c in slow))}, median {round(ms)}, {ms / mf:.1f} times as "
              "long. No run has a path of 26, 27 or 28 characters; a dotted line between 27 and 28 marks "
              "where a separate test of ten runs put the switch.")
    stub(svg, 16, 24, "contact search, milliseconds per 1,000 cells,")
    stub(svg, 16, 41, "by the number of characters in the output path")
    svg.open(stroke="currentColor", stroke_width=0.75, opacity=0.4, fill="none")
    svg.add(line(xl, ybot, xr, ybot))
    for v in range(24, 33):
        svg.add(line(XB(v), ybot, XB(v), ybot + 4))
    for v in (50, 100, 150):
        svg.add(line(xl - 12, YB(v), xl - 8, YB(v)))
    svg.close()
    svg.text_group(font_size=13, opacity=SEC)
    svg.add(text(xl - 16, YB(0) + 4.5, "0", size=None, anchor="end"))
    svg.add(text(xl - 16, YB(50) + 4.5, "50", size=None, anchor="end"))
    svg.add(text(xl - 16, YB(100) + 4.5, "100", size=None, anchor="end"))
    svg.add(text(xl - 16, YB(150) + 4.5, "150 ms", size=None, anchor="end"))
    for v in range(24, 33):
        svg.add(text(XB(v), ybot + 21, str(v), size=None, anchor="middle"))
    svg.close()
    # the dots: exact heights, spread sideways where runs share a path length
    pos = {}
    half = {}
    for ln in sorted({c["path_len"] for _, c in contact}):
        grp = [(i, c) for i, c in contact if c["path_len"] == ln]
        sx = swarm([c["contact_ms_per_1k"] for _, c in grp], YB, XB(ln), r=3.4, gap=0.7)
        half[ln] = max(abs(x - XB(ln)) for x in sx) + 3.4
        for (i, c), x in zip(grp, sx):
            pos[i] = (x, YB(c["contact_ms_per_1k"]), c)
    svg.open(opacity=FAINT)
    for i, (x, y, c) in pos.items():
        if c["build"] != "B7":
            svg.add(dot(x, y, 3.4))
    svg.close()
    svg.open_accent()
    for i, (x, y, c) in pos.items():
        if c["build"] == "B7":
            svg.add(dot(x, y, 3.4))
    svg.close()
    # a median tick across each group (it stops at the group's own edge), and the multiplier
    # between the two ticks
    fa, fb = XB(24) - half[24] - 7, XB(25) + half[25] + 7
    sa, sb = XB(29) - half[29] - 7, XB(32) + half[32] + 7
    svg.open(stroke="currentColor", stroke_width=1.4, fill="none", stroke_linecap="round")
    svg.add(line(fa, YB(mf), fb, YB(mf)))
    svg.add(line(sa, YB(ms), sb, YB(ms)))
    svg.close()
    xs_ = XB(27.5)
    ymid = (YB(mf) + YB(ms)) / 2
    svg.text_group(font_size=17, text_anchor="middle")
    svg.add(text(xs_, ymid + 3, f"{ms / mf:.1f} times", size=None, weight=600))
    svg.close()
    stub(svg, xs_, ymid + 21, "as long at the median", anchor="middle")
    # where the switch is: a light dotted line, broken for the label; no line joins the two groups
    svg.open(stroke="currentColor", stroke_width=1, opacity=0.45, fill="none", stroke_dasharray="1 4.5",
             stroke_linecap="round")
    svg.add(line(xs_, ytop, xs_, ymid - 20))
    svg.add(line(xs_, ymid + 33, xs_, ybot))
    svg.close()
    stub(svg, xs_ + 9, ybot - 12, "the switch, from a separate test of ten runs")
    # the two groups, named under their dots
    xf, xsl = (fa + fb) / 2, (sa + sb) / 2
    stub(svg, xf, YB(mf) + 28, "16 runs", anchor="middle", opacity=None, size=14)
    stub(svg, xf, YB(mf) + 45, "24 or 25 characters", anchor="middle")
    stub(svg, xsl, YB(ms) + 28, "15 runs", anchor="middle", opacity=None, size=14)
    stub(svg, xsl, YB(ms) + 45, "29 to 32 characters", anchor="middle")
    ylab = YB(max(c["contact_ms_per_1k"] for c in slow)) - 13
    svg.open_accent()
    svg.text_group(font_size=14.5, text_anchor="middle")
    svg.add(text(XB(32), ylab, "v2.1.0", size=None, weight=600))
    svg.close()
    svg.close()
    stub(svg, XB(30), ylab, "development builds", anchor="middle")
    stub(svg, 16, H - 12, "growth run, 8 threads, 31 runs, each read at about 8,500 cells", size=12.5)
    svg.write(os.path.join(OUT, "fig-path.svg"))


# ====================================================================== fig-busy
BUSY = [("8 threads", "share of 8 cores", 8, "nov:at1-dt25-b1", "nov:at1-dt25-b7"),
        ("16 threads on the same 8 cores", "share of 16 hardware threads", 16, "s16-at1-dt25-b1",
         "s16-at1-dt25-b7")]


def fig_busy():
    cpu = PERF["threads"]["cpu_b16"]
    idx = {r["run"]: (i, r) for i, r in enumerate(cpu)}
    nov = {r["run"]: r for r in PERF["threads"]["cpu_nov8"]}
    rows, groups = [], []
    for title, unit, n, id1, id7 in BUSY:
        (i1, r1), (i7, r7) = idx[id1], idx[id7]
        for r, b in ((r1, "B1"), (r7, "B7")):
            assert r["build"] == b and r["threads"] == n and r["dt"] == 2.5e-08 and r["wall_h"] == 3.0, r
            assert abs(r["timev_pcpu"] / n - r["cpu_util_pct_of_threads"]) < 0.1   # GNU time prints whole percents
        assert r1["contact_state"] == r7["contact_state"]
        if n == 8:      # the same two November runs are also in threads.cpu_nov8
            assert nov[id1[4:]]["cpu_util_pct_of_8_cores"] == r1["cpu_util_pct_of_threads"]
            assert nov[id7[4:]]["cpu_util_pct_of_8_cores"] == r7["cpu_util_pct_of_threads"]
        s1, s7 = r1["cpu_util_pct_of_threads"], r7["cpu_util_pct_of_threads"]
        groups.append(dict(title=title, unit=unit, n=n, s1=s1, s7=s7, ratio=s7 / s1))
        for i, r in ((i1, r1), (i7, r7)):
            rows.append(["drawn", n, r["run"], r["build"], NAME[r["build"]], r["wall_h"], r["timev_pcpu"],
                         r["cpu_util_pct_of_threads"], "", r["contact_state"],
                         f"perf.json threads.cpu_b16[{i}].cpu_util_pct_of_threads"])
        rows.append(["ratio on the chart", n, f"{id7} / {id1}", "B7/B1", "", "", "", "", repr(s7 / s1), "",
                     "the two rows above"])
    assert [times(g["ratio"]) for g in groups] == ["1.7 times", "1.9 times"]
    for i, r in enumerate(cpu):     # the long runs: in the CSV for the record, not drawn
        if r["build"] in ("B1", "B7") and r["dt"] == 2.5e-08 and r["wall_h"] > 3.0:
            rows.append(["not drawn: long run, the two builds ran for different lengths of time", r["threads"],
                         r["run"], r["build"], NAME[r["build"]], r["wall_h"], r["timev_pcpu"],
                         r["cpu_util_pct_of_threads"], "", r["contact_state"],
                         f"perf.json threads.cpu_b16[{i}].cpu_util_pct_of_threads"])
    write_csv("fig-busy", ["role", "threads", "run", "build", "name", "wall_h", "gnu_time_cpu_pct",
                           "share_of_machine_pct", "ratio", "output_path_state", "source"], rows)
    xs0, cell, pitch = 148, 30, 34
    strip = 7 * pitch + cell
    H = 298
    g8, g16 = groups
    svg = Svg("fig-busy", W, H, "How much of the machine each build keeps busy",
              "Two pairs of strips, one cell for each core or hardware thread, filled to the share of the "
              "machine a build kept busy over a three-hour growth run, as reported by GNU time. With 8 "
              f"threads patched v1.0 kept {round(g8['s1'])}% of the 8 cores busy, a little under four of the "
              f"eight cells, and v2.1.0 kept {round(g8['s7'])}%, a little over six: {g8['ratio']:.1f} times. "
              f"With 16 threads on the same 8 cores patched v1.0 kept {round(g16['s1'])}% of the 16 hardware "
              f"threads busy and v2.1.0 kept {round(g16['s7'])}%: {g16['ratio']:.1f} times.")
    stub(svg, 16, 24, "share of the machine kept busy")

    def cells(n):
        if n == 8:
            return [(xs0 + k * pitch, cell) for k in range(8)]
        return [(xs0 + (j // 2) * pitch + (j % 2) * 16, 14) for j in range(16)]

    def row(y, n, share, accent):
        if accent:
            svg.open_accent()
        else:
            svg.open()
        svg.open(fill="currentColor", stroke="none", fill_opacity=0.82)
        filled = share / 100.0 * n
        for j, (x, w) in enumerate(cells(n)):
            fr = max(0.0, min(1.0, filled - j))
            if fr > 0:
                svg.add(path(poly_d([(x, y), (x + w * fr, y), (x + w * fr, y + cell), (x, y + cell)])))
        svg.close()
        svg.open(fill="none", stroke="currentColor", stroke_width=1, opacity=0.6)
        for x, w in cells(n):
            svg.add(path(poly_d([(x, y), (x + w, y), (x + w, y + cell), (x, y + cell)])))
        svg.close()
        svg.close()

    y = 46
    for g in groups:
        yt, ya, yb = y + 12, y + 24, y + 61
        mixed(svg, 16, yt, [(g["title"], dict(), False),
                            (g["unit"], dict(dx=8, font_size=13, fill_opacity=SEC), False)], size=14.5)
        row(ya, g["n"], g["s1"], False)
        row(yb, g["n"], g["s7"], True)
        svg.text_group(font_size=14.5)
        svg.add(text(xs0 - 12, ya + 20, "patched v1.0", size=None, anchor="end", weight=600))
        svg.add(text(xs0 + strip + 12, ya + 20, f"{round(g['s1'])}%", size=None))
        svg.close()
        svg.open_accent()
        svg.text_group(font_size=14.5)
        svg.add(text(xs0 - 12, yb + 20, "v2.1.0", size=None, anchor="end", weight=600))
        svg.add(text(xs0 + strip + 12, yb + 20, f"{round(g['s7'])}%", size=None))
        svg.close()
        svg.close()
        # the multiplier, on a bracket that joins the two shares
        xk = xs0 + strip + 62
        svg.add(path(f"M{f(xk - 6)},{f(ya + 15)} L{f(xk)},{f(ya + 15)} L{f(xk)},{f(yb + 15)} L{f(xk - 6)},{f(yb + 15)}",
                     stroke="currentColor", stroke_width=0.9, opacity=0.6, fill="none", stroke_linejoin="round",
                     stroke_linecap="round"))
        svg.text_group(font_size=15)
        svg.add(text(xk + 10, (ya + yb) / 2 + 20, times(g["ratio"]), size=None, weight=600))
        svg.close()
        y += 118
    stub(svg, 16, H - 12, "growth run, three hours each, share of the machine kept busy as reported by GNU time",
         size=12.5)
    svg.write(os.path.join(OUT, "fig-busy.svg"))


# ====================================================================== fig-small
def fig_small():
    T = sorted((small_tissue(k) for k, _, _ in SMALL), key=lambda t: t["mean1"])
    rows = []
    for t in T:
        for b in ("B1", "B7"):
            for i, r in t["runs"][b]:
                rows.append([t["key"], t["label"], b, NAME[b], r["id"], r["variant"], r["outcome"], r["final_cells"],
                             r["timev_h"], "", "drawn" if r["outcome"] == "clean" else
                             "not drawn: the run stopped with an error", f"outcomes.json all_runs.runs[{i}].timev_h"])
            rows.append([t["key"], t["label"], b, NAME[b], f"mean of the {len(t['done'][b])} finished runs", "", "",
                         "", repr(t["mean1"] if b == "B1" else t["mean7"]), "", "the time printed beside the dots",
                         "mean of the drawn rows above"])
        rows.append([t["key"], t["label"], "B1/B7", "", "ratio of the two means", "", "", "", "", repr(t["ratio"]),
                     "the multiplier on the bar", "the two means above" + (
                         "; equals speed.json cost.hours_ratio_usable_only.b16" if t["key"] == "vesicle" else "")])
    write_csv("fig-small", ["tissue", "row_label", "build", "name", "run", "case", "outcome", "final_cells_in_data",
                            "hours_gnu_time", "ratio", "note", "source"], rows)
    said = {t["key"]: (spoken_time(t["mean7"]), spoken_time(t["mean1"])) for t in T}
    v = next(t for t in T if t["key"] == "vesicle")
    said["vesicle"] = (half_hours(v["mean7"]) + " h", half_hours(v["mean1"]) + " h")
    assert [t["key"] for t in T] == ["multilayer", "monolayer", "tube", "vesicle"]
    assert [times(t["ratio"]) for t in T] == ["3.1 times", "3.4 times", "2.2 times", "2.9 times"]
    xl, xr = 196, 632
    X = Log(0.03, 50, xl, xr)           # the same axis as fig-speed, so bar lengths compare across the two
    y0, pitch = 64, 42
    yax = y0 + pitch * (len(T) - 1) + 38
    H = yax + 79
    w = {t["key"]: t for t in T}
    lw = {k: tuple(a.replace(" h", " hours").replace(" min", " minutes") for a in v_) for k, v_ in said.items()}
    svg = Svg("fig-small", W, H, "Time to finish a small tissue, patched v1.0 and v2.1.0",
              "One row per small tissue on a logarithmic time axis, each run with 16 threads. In each row a "
              "dot for v2.1.0 and a dot for patched v1.0 are joined by a bar whose length is the ratio of "
              f"the two times. Multilayer vesicle: {lw['multilayer'][0]} and {lw['multilayer'][1]}, "
              f"{w['multilayer']['ratio']:.1f} times. Monolayer vesicle: {lw['monolayer'][0]} and "
              f"{lw['monolayer'][1]}, {w['monolayer']['ratio']:.1f} times. Tube of 192 cells: "
              f"{lw['tube'][0]} and {lw['tube'][1]}, {w['tube']['ratio']:.1f} times. Vesicle of 432 cells "
              f"run for 100,000 iterations: {lw['vesicle'][0]} and {lw['vesicle'][1]}, "
              f"{w['vesicle']['ratio']:.1f} times, over 9 runs of v2.1.0 and 8 of patched v1.0.")
    svg.open(stroke="currentColor", stroke_width=0.75, opacity=0.4, fill="none")
    svg.add(line(xl, yax, xr, yax))
    for tv in (0.1, 1, 10):
        svg.add(line(X(tv), yax, X(tv), yax + 4))
    svg.close()
    svg.text_group(font_size=13, opacity=SEC)
    svg.add(text(16, 24, "time to finish", size=None))
    svg.add(text(X(0.1), yax + 21, "6 minutes", size=None, anchor="middle"))
    svg.add(text(X(1), yax + 21, "1 hour", size=None, anchor="middle"))
    svg.add(text(X(10), yax + 21, "10 hours", size=None, anchor="middle"))
    svg.add(text(16, yax + 46, "Log time axis: bars of equal length are equal ratios. 16 threads.", size=None))
    svg.add(text(16, yax + 63, "Vesicle of 432 cells: every finished run at three settings, 9 and 8 runs. The "
                 "others: one run of each build.", size=None))
    svg.add(text(16, y0 + 3 * pitch + 22, "100,000 iterations", size=None))
    svg.close()
    svg.text_group(font_size=14)
    for i, t in enumerate(T):
        svg.add(text(16, y0 + i * pitch + 4.5, t["label"], size=None))
    svg.close()
    for i, t in enumerate(T):
        y = y0 + i * pitch
        h7, h1, m7, m1 = t["done"]["B7"], t["done"]["B1"], t["mean7"], t["mean1"]
        svg.add(line(X(m7), y, X(m1), y, stroke="currentColor", stroke_width=3, opacity=0.35, fill="none"))
        svg.open()
        for h in h1:
            svg.add(dot(X(h), y, 4.2))
        svg.close()
        svg.open_accent()
        for h in h7:
            svg.add(dot(X(h), y, 4.2))
        svg.text_group(font_size=13.5, text_anchor="end")
        svg.add(text(X(min(h7)) - 10, y + 4.5, said[t["key"]][0], size=None))
        svg.close()
        svg.close()
        svg.text_group(font_size=13.5)
        svg.add(text(X(max(h1)) + 10, y + 4.5, said[t["key"]][1], size=None))
        svg.close()
        svg.text_group(font_size=14.5, text_anchor="middle")
        svg.add(text((X(m7) + X(m1)) / 2, y - 11, times(t["ratio"]), size=None, weight=600))
        svg.close()
    # build names, on the first row
    t = T[0]
    svg.open_accent()
    svg.text_group(font_size=14.5, text_anchor="end")
    svg.add(text(X(min(t["done"]["B7"])) - 22 - tw(said[t["key"]][0], 13.5), y0 + 4.5, "v2.1.0", size=None, weight=600))
    svg.close()
    svg.close()
    svg.text_group(font_size=14.5)
    svg.add(text(X(max(t["done"]["B1"])) + 22 + tw(said[t["key"]][1], 13.5), y0 + 4.5, "patched v1.0", size=None, weight=600))
    svg.close()
    svg.write(os.path.join(OUT, "fig-small.svg"))


FIGS = OrderedDict([("fig-lead", fig_lead), ("fig-mult", fig_mult), ("fig-speed", fig_speed),
                    ("fig-memory", fig_memory), ("fig-cases", fig_cases), ("fig-path", fig_path),
                    ("fig-busy", fig_busy), ("fig-small", fig_small)])


def main():
    os.makedirs(OUT, exist_ok=True)
    want = [a for a in sys.argv[1:] if a in FIGS] or list(FIGS)
    for fid in want:
        FIGS[fid]()
        print("wrote", os.path.join(OUT, fid + ".svg"), "and", os.path.join(DP, fid + ".csv"))


if __name__ == "__main__":
    main()
