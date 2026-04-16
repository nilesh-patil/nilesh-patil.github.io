#!/usr/bin/env python3
"""Build the inline SVG line drawings for the SimuCell3D post (laptop-first, 720 wide).
Run: python3 build_figs.py           (writes out/<id>.svg for fig-mesh, fig-iteration, fig-threads;
                                      needs numpy. "all" also writes the four older drawings.)

One visual system, shared with the measured charts: ink is currentColor, one accent through
var(--global-accent), thin strokes (1.25 subject, 1 outline, 0.75 hairline), labels 15,
secondary labels 13 at 0.65 opacity, nothing below 12.5. In the three drawings the post uses the
accent means v2.1.0 and nothing else, as in the charts: the lanes of fig-iteration (one v2.1.0
iteration) and the dynamic panel of fig-threads. fig-mesh has no accent. Hatching is a thread
waiting, in whichever colour its panel has."""
import heapq
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import (Svg, MONO, SW, OUTL, HAIR, LAB, SEC, DIM, f, line, path, poly_d, rect, circle, text,
                 arrow, hatch_d, blob, out_normal, scale_pts, dots, sub, it, lab, sec, hair, leader,
                 outside_convex)
from kit import ACCENT
from mesh3d import Cell

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
W = 720
INK = dict(stroke="currentColor", fill="none", stroke_linecap="round", stroke_linejoin="round")


def ink(d, sw=SW, **kw):
    return path(d, stroke_width=sw, **{**INK, **kw})


def seg(a, b):
    return f"M{f(a[0])},{f(a[1])} L{f(b[0])},{f(b[1])}"


# ---------------------------------------------------------------------------
# fig-mesh: one cell as a closed surface, a node, an edge and a face picked out
# ---------------------------------------------------------------------------
def fig_mesh():
    H = 312
    s = Svg("fig-mesh", W, H, "A cell is a closed surface of triangles",
            "A rounded cell drawn as a closed mesh of triangles, with one node, one edge and one "
            "face picked out and labelled. A second mesh, a neighbouring cell, lies flat against "
            "its right side.")
    ax, ay = 318, 138
    A = Cell(ax, ay, (134, 126, 130), seed=7, clamp=[(1, 106)])
    B = Cell(ax + 106 + 5 + 80, ay + 6, (106, 109, 106), seed=12, clamp=[(-1, -80)])
    s.open(opacity=0.5)
    s.add(B.draw(node_r=1.7, hi=0.06))
    s.close()
    s.add(A.draw())
    # a node with front faces all round it, so it reads as a corner where triangles meet
    inner_nodes = [i for i in A.front_nodes
                   if all(A.front[fi] for fi, fc in enumerate(A.F) if i in fc)]
    ni = min(inner_nodes, key=lambda i: (A.P[i][0] - (ax - 52)) ** 2 + (A.P[i][1] - (ay - 62)) ** 2)
    ei = A.nearest_inner_edge(ax - 92, ay + 6)
    fi = A.nearest_face(ax - 66, ay + 88)
    fpts = [tuple(A.P[i]) for i in A.F[fi]]
    fx, fy = A.P[list(A.F[fi])].mean(axis=0)
    (ex1, ey1), (ex2, ey2) = A.P[ei[0]], A.P[ei[1]]
    emx, emy = (ex1 + ex2) / 2, (ey1 + ey2) / 2
    nx, ny = A.P[ni]
    lx = 136                       # labels end here, leaders start just right of it
    rows = {"node": ny - 4, "edge": emy - 2, "face": fy + 6}
    s.open()
    s.add(path(poly_d(fpts), fill="currentColor", fill_opacity=0.3, stroke="currentColor",
               stroke_width=2.25, stroke_linejoin="round"))
    s.add(ink(seg((ex1, ey1), (ex2, ey2)), sw=3.25))
    s.add(dots([(ex1, ey1), (ex2, ey2)], 3, fill="currentColor", stroke="none"))
    s.add(circle(nx, ny, 4.4, fill="currentColor", stroke="none"))
    s.add(circle(nx, ny, 8.5, fill="none", stroke="currentColor", stroke_width=1.5))
    s.add(ink(seg((lx + 8, rows["node"] - 5), (nx - 11, ny - 1)) + " "
              + seg((lx + 8, rows["edge"] - 5), (emx - 6, emy - 1)) + " "
              + seg((lx + 8, rows["face"] - 5), (fx - 3, fy)), sw=HAIR))
    s.add(circle(fx, fy, 1.8, fill="currentColor", stroke="none"))
    s.close()
    yb = max(p[1] for p in A.P) + 26
    s.text_group()
    for name, gloss in (("node", "a corner point"), ("edge", "joins two nodes"), ("face", "one triangle")):
        s.add(lab(lx, rows[name], name, 16, anchor="end"))
        s.add(sec(lx, rows[name] + 18, gloss, anchor="end"))
    s.add(sec(ax - 14, yb, "one cell", anchor="middle"))
    s.add(sec(B.c2[0] + 14, yb, "a neighbouring cell", anchor="middle"))
    s.close()
    s.write(os.path.join(OUT, "fig-mesh.svg"))
    return dict(nodes=len(A.V3), faces=len(A.F), node=(round(nx), round(ny)),
                edge=(round(emx), round(emy)), face=(round(fx), round(fy)), bottom=round(yb))


# ---------------------------------------------------------------------------
# fig-forces: four terms of the energy, then contact (two states) in one row
# ---------------------------------------------------------------------------
def ring(c, r, n, seed, rot=0.0):
    return blob(c[0], c[1], r, n, seed=seed, jit=0.035, rot=rot, ajit=0.05)


def fig_forces():
    H = 200
    s = Svg("fig-forces", W, H, "The forces on the nodes of a cell",
            "Five panels in a row: pressure pushing every face of a cell outward, area elasticity "
            "pulling its whole surface back toward a target area, surface tension shrinking the "
            "surface, bending flattening a sharp fold, and contact between two cells. Contact is "
            "drawn as a node of one membrane beside a face of the other, attracting when closer "
            "than a short cut-off distance and pushed apart when pressed together.")
    cx = [60, 180, 300, 420, 538, 656]
    cy = 78
    outline = dict(stroke="currentColor", stroke_width=SW, fill="none", stroke_linejoin="round")
    target = dict(stroke="currentColor", stroke_width=OUTL, fill="none", stroke_dasharray="3 4",
                  opacity=0.55, stroke_linejoin="round", stroke_linecap="round")
    ar = dict(head=6, hw=2.6, sw=SW)
    nd = dict(fill="currentColor", stroke="none")
    acc = []          # accent marks (the forces), drawn last in one group

    # 1 pressure: pushes every face outward from inside; the cell sits a little under its target
    c = (cx[0], cy)
    P = ring(c, 35, 8, seed=4, rot=0.3)
    s.add(path(poly_d(scale_pts(P, c, 1.2)), **target))
    s.add(path(poly_d(P), **outline))
    s.add(dots(P, 1.9, **nd))
    for i in range(len(P)):
        p, q = P[i], P[(i + 1) % len(P)]
        nx, ny = out_normal(p, q, c)
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        acc += arrow(mx - nx * 17.5, my - ny * 17.5, mx - nx * 3.5, my - ny * 3.5, **ar)

    # 2 area elasticity: one number for the whole cell, total area against the target area
    c = (cx[1], cy)
    P = ring(c, 38, 8, seed=9, rot=0.2)
    s.add(path(poly_d(scale_pts(P, c, 0.58)), **target))
    s.add(path(poly_d(P), **outline))
    s.add(dots(P, 1.9, **nd))
    for p in P:
        dx, dy = c[0] - p[0], c[1] - p[1]
        L = math.hypot(dx, dy)
        acc += arrow(p[0] + dx / L * 4, p[1] + dy / L * 4, p[0] + dx / L * 14, p[1] + dy / L * 14, **ar)

    # 3 surface tension: a face pulls its two nodes together; there is no target
    c = (cx[2], cy)
    P = ring(c, 38, 8, seed=21, rot=-math.pi / 8)
    s.add(path(poly_d(P), **outline))
    s.add(dots(P, 1.9, **nd))
    for i in range(0, len(P), 2):
        p, q = P[i], P[(i + 1) % len(P)]
        nx, ny = out_normal(p, q, c)
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        ux, uy = (q[0] - p[0]) / L, (q[1] - p[1]) / L
        mx, my = (p[0] + q[0]) / 2 + nx * 7, (p[1] + q[1]) / 2 + ny * 7
        a = L / 2 + 2
        acc += arrow(mx - ux * a, my - uy * a, mx - ux * 1.5, my - uy * 1.5, **ar)
        acc += arrow(mx + ux * a, my + uy * a, mx + ux * 1.5, my + uy * 1.5, **ar)

    # 4 bending: one sharp fold between two faces, pushed back toward flat
    c = (cx[3], cy + 12)
    P = ring(c, 30, 9, seed=15, rot=-math.pi / 2)
    P[0] = (c[0], c[1] - 30 * 1.78)
    pa, pb = P[-1], P[1]
    s.add(path(seg(pa, pb), **target))
    s.add(path(poly_d(P), **outline))
    s.add(dots(P, 1.9, **nd))
    acc += arrow(P[0][0], P[0][1] + 6, P[0][0], P[0][1] + 21, **ar)
    for p, sg in ((pa, -1), (pb, 1)):
        acc += arrow(p[0] + sg * 2, p[1] - 4, p[0] + sg * 2, p[1] - 15, **ar)

    # 5 contact, the node-face picture: a face of one cell (left), a node of another (right).
    # The two membranes never cross: a small gap, then the same pair pressed together.
    def contact(c, d, pull):
        xf = c - 20                           # the face, seen edge-on
        cut = 30                              # cut-off distance, in drawing units
        top, bot = (xf, cy - 18), (xf, cy + 18)
        s.add(path(poly_d([(xf - 13, cy - 47), top, bot, (xf - 13, cy + 47), (xf - 24, cy + 47),
                           (xf - 11, cy + 18), (xf - 11, cy - 18), (xf - 24, cy - 47)]),
                   fill="currentColor", fill_opacity=0.09, stroke="none"))
        s.add(ink(poly_d([(xf - 13, cy - 47), top, bot, (xf - 13, cy + 47)], close=False)))
        s.add(dots([top, bot], 1.9, **nd))
        s.add(path(seg((xf + cut, cy - 46), (xf + cut, cy + 46)), **target))
        n = (xf + d, cy)
        na, nb = (n[0] + 6, cy - 23), (n[0] + 6, cy + 23)
        s.add(path(poly_d([(n[0] + 21, cy - 47), na, n, nb, (n[0] + 21, cy + 47), (n[0] + 32, cy + 47),
                           (n[0] + 17, cy + 23), (n[0] + 11, cy), (n[0] + 17, cy - 23),
                           (n[0] + 32, cy - 47)]), fill="currentColor", fill_opacity=0.09, stroke="none"))
        s.add(ink(poly_d([(n[0] + 21, cy - 47), na, n, nb, (n[0] + 21, cy + 47)], close=False)))
        s.add(dots([na, nb], 1.9, **nd))
        out = [circle(n[0], n[1], 3, **nd)]
        if pull:      # node toward the face, the face's nodes toward the node
            out += arrow(n[0] - 4.5, cy, n[0] - 12.5, cy, **ar)
            for p in (top, bot):
                out += arrow(p[0] + 3.5, p[1], p[0] + 12.5, p[1], **ar)
        else:         # pushed apart
            out += arrow(n[0] + 5, cy, n[0] + 17, cy, **ar)
            for p in (top, bot):
                out += arrow(p[0] - 3.5, p[1], p[0] - 13.5, p[1], **ar)
        return xf, cut, out

    xf, cut, a5 = contact(cx[4], 17, True)
    _, _, a6 = contact(cx[5], 3.6, False)
    acc += a5 + a6
    s.open_accent()
    s.add(acc)
    s.close()

    r0, r1, r2 = 150, 170, 187
    s.text_group()
    s.add(text(cx[0], cy + 5, "V", 14, anchor="middle", italic=True))
    s.add(text(cx[0] + 45, cy - 36, sub("V", "0"), 14, anchor="middle", italic=True, opacity=0.8))
    s.add(text(cx[1] + 2, cy + 5, sub("A", "0"), 14, anchor="middle", italic=True, opacity=0.8))
    s.add(text(cx[1] + 40, cy - 33, "A", 14, anchor="middle", italic=True))
    s.add(sec(xf - 8, cy + 4.5, "face", anchor="end"))
    s.add(sec(xf + cut + 6, cy + 4.5, "node"))
    s.add(sec(xf + cut, cy - 53, "cut-off", anchor="middle"))
    tags = [(cx[0], it("K")), (cx[1], it(sub("k", "a"))), (cx[2], it("γ")), (cx[3], it(sub("k", "b"))),
            (cx[4], None)]
    for n_, (x, sym) in enumerate(tags, 1):
        t = f'<tspan font-size="{SEC}" fill-opacity="{DIM}">{n_}</tspan>'
        if sym:
            t += f'<tspan dx="8">{sym}</tspan>'
        s.add(lab(x - 54, 22, t, 16))
    names = [(cx[0], "pressure"), (cx[1], "area elasticity"), (cx[2], "surface tension"),
             (cx[3], "bending"), ((cx[4] + cx[5]) / 2, "contact between two cells")]
    for x, t in names:
        s.add(lab(x, r0, t, anchor="middle"))
    glosses = [(cx[0], "pushes every", "face outward"),
               (cx[1], "pulls the surface", "back to its target"),
               (cx[2], "always shrinks", "the surface"),
               (cx[3], "resists a fold", "between two faces"),
               (cx[4], "closer than the", "cut-off: attract"),
               (cx[5], "pressed together:", "pushed apart")]
    for x, a, b in glosses:
        s.add(sec(x, r1, a, anchor="middle"))
        s.add(sec(x, r2, b, anchor="middle"))
    s.close()
    s.write(os.path.join(OUT, "fig-forces.svg"))


# ---------------------------------------------------------------------------
# fig-divide: grow, divide, remesh
# ---------------------------------------------------------------------------
def fig_divide():
    H = 306
    s = Svg("fig-divide", W, H, "A cell grows, divides and is remeshed",
            "Three steps from left to right: a cell mesh swells toward a larger dashed outline, "
            "its target volume, then the grown cell is cut by a plane through its centre, "
            "perpendicular to its longest axis. Two daughter cells remain side by side, each a "
            "closed mesh of its own.")
    xs = (112, 356, 606)
    cy = 124
    th, tilt, psi = -0.36, 0.42, 0.30
    kw = dict(node_r=1.7)
    # 1 grow
    A = Cell(xs[0], cy, (50, 50, 50), seed=3)
    s.add(circle(xs[0], cy, 74, stroke="currentColor", stroke_width=OUTL, fill="none",
                 stroke_dasharray="3 4", opacity=0.55))
    s.add(A.draw(**kw))
    for a in (38, 142, 218, 322):
        r = math.radians(a)
        s.add(arrow(xs[0] + 56 * math.cos(r), cy + 56 * math.sin(r), xs[0] + 70 * math.cos(r),
                    cy + 70 * math.sin(r), head=6, hw=2.6, sw=SW))
    # 2 divide: the mother seen a little from the side, so the plane shows as a plane
    R = (80, 52, 52)
    M = Cell(xs[1], cy, R, seed=5, theta=th, tilt=tilt)
    pv = M.to_view
    a0, a1 = pv((-R[0] * 1.42, 0, 0)), pv((R[0] * 1.42, 0, 0))
    s.add(hair(seg(a0, a1), op=0.65, stroke_dasharray="9 3 1.5 3"))
    s.open(opacity=0.62)
    s.add(M.draw(**kw))
    s.close()
    rho = 96
    quad = [pv((0, rho * math.cos(psi + math.pi / 4 + k * math.pi / 2),
                rho * math.sin(psi + math.pi / 4 + k * math.pi / 2))) for k in range(4)]
    hull = M.hull()
    m = 72
    loop = [pv((0, R[1] * 0.985 * math.cos(2 * math.pi * k / m), R[2] * 0.985 * math.sin(2 * math.pi * k / m)))
            for k in range(m)]
    front, backp = [], []
    for k in range(m):
        p, q = loop[k], loop[(k + 1) % m]
        (front if (p[2] + q[2]) / 2 > 0 else backp).append(seg(p, q))
    edge = []
    for k in range(4):
        for p, q in outside_convex(quad[k][:2], quad[(k + 1) % 4][:2], hull):
            edge.append(seg(p, q))
    ctr = pv((0, 0, 0))
    un = math.hypot(a1[0] - a0[0], a1[1] - a0[1])
    ux, uy = (a1[0] - a0[0]) / un, (a1[1] - a0[1]) / un
    p1 = pv((0, 1, 0))
    px, py = p1[0] - ctr[0], p1[1] - ctr[1]
    k_ = 9
    s.open_accent()
    s.add(path(poly_d([q[:2] for q in quad]), fill="currentColor", fill_opacity=0.09, stroke="none"))
    s.add(ink(" ".join(edge), sw=OUTL))
    s.add(ink(" ".join(backp), sw=OUTL, stroke_dasharray="2 3", opacity=0.75))
    s.add(ink(" ".join(front), sw=1.75))
    s.add(ink(f"M{f(ctr[0] + ux * k_)},{f(ctr[1] + uy * k_)} "
              f"L{f(ctr[0] + ux * k_ - px * k_)},{f(ctr[1] + uy * k_ - py * k_)} "
              f"L{f(ctr[0] - px * k_)},{f(ctr[1] - py * k_)}", sw=OUTL))
    s.add(circle(ctr[0], ctr[1], 2.8, fill="currentColor", stroke="none"))
    s.close()
    # 3 two daughters, side by side with a hair of space between them
    d = 33.5
    D1 = Cell(xs[2] - ux * d, cy - uy * d, (43, 52, 52), seed=21, clamp=[(1, 30)], theta=th)
    D2 = Cell(xs[2] + ux * d, cy + uy * d, (43, 52, 52), seed=34, clamp=[(-1, -30)], theta=th)
    s.add(D1.draw(**kw))
    s.add(D2.draw(**kw))
    s.add(arrow(204, cy, 232, cy, head=7, hw=3, sw=OUTL, opacity=0.55))
    s.add(arrow(486, cy, 514, cy, head=7, hw=3, sw=OUTL, opacity=0.55))
    top = min(q[1] for q in quad)
    qt = min(quad, key=lambda q: q[1])
    s.text_group()
    s.add(sec(xs[0], cy - 84, "target volume", anchor="middle"))
    s.add(sec(a1[0] - 26, a1[1] - 8, "longest axis"))
    s.add(sec(xs[2], cy - 84, "1 cell becomes 2", anchor="middle"))
    ty = 242
    for x, n, name in zip(xs, "123", ("grow", "divide", "remesh")):
        s.add(lab(x, ty, f'<tspan fill-opacity="{DIM}" font-size="{SEC}">{n}</tspan><tspan dx="8">{name}</tspan>',
                  16, anchor="middle"))
    r1, r2, r3 = ty + 21, ty + 38, ty + 55
    s.add(sec(xs[0], r1, "the target volume rises", anchor="middle"))
    s.add(sec(xs[0], r2, "and the cell follows", anchor="middle"))
    s.add(sec(xs[1], r1, "past the division volume:", anchor="middle"))
    s.add(sec(xs[1], r2, "a plane through the centre,", anchor="middle"))
    s.add(sec(xs[1], r3, "perpendicular to the longest axis", anchor="middle"))
    s.add(sec(xs[2], r1, "each daughter is a closed mesh;", anchor="middle"))
    s.add(sec(xs[2], r2, "its edges are kept between", anchor="middle"))
    s.add(sec(xs[2], r3, it(sub("l", "min")) + "and 3 " + it(sub("l", "min")), anchor="middle"))
    s.close()
    s.open_accent()
    s.text_group()
    s.add(lab(qt[0] + 8, top + 3, "division plane"))
    s.close()
    s.close()
    s.write(os.path.join(OUT, "fig-divide.svg"))


# ---------------------------------------------------------------------------
# thread timelines (fig-iteration, fig-threads): a lane is a thread, a block is work,
# accent hatching is a thread waiting
# ---------------------------------------------------------------------------
WORK = dict(stroke="currentColor", stroke_width=OUTL, fill="currentColor", fill_opacity=0.08)


def waiting(boxes, gap=5.0, sw=1.1, tint=0.12):
    """Hatching for idle stretches of lanes, given as (x, y, w, h) boxes: a tint under diagonal
    lines, in the colour of the group it is drawn in. The lines are 1.1 wide (they were 0.75)
    and the tint 0.12 (it was 0.07) so the hatching holds on the dark theme."""
    out = [f'<g fill="currentColor" fill-opacity="{tint}" stroke="none">']
    out += [rect(x, y, w, h) for x, y, w, h in boxes]
    out.append("</g>")
    out.append(path(" ".join(hatch_d(x, y, w, h, gap=gap) for x, y, w, h in boxes),
                    stroke="currentColor", stroke_width=sw, fill="none", stroke_linecap="round"))
    return out


def two_tone(x, y, parts, size=LAB, anchor=None):
    """One line of text with some parts in the accent: the line is written twice, once in ink and
    once inside an accent group, each copy with the other's parts transparent, so the browser
    lays both out identically. parts = [(string, tspan attributes, accent?)]. Returns the lines
    to add outside any text group."""
    from kit import FONT, attrs

    def one(show):
        spans = []
        for st, a, acc in parts:
            a = dict(a)
            if acc != show:
                a["fill_opacity"] = 0
            spans.append(f"<tspan{attrs(**a)}>{st}</tspan>")
        return text(x, y, "".join(spans), size, anchor=anchor)
    grp = f'<g font-family="{FONT}" aria-hidden="true" fill="currentColor" stroke="none">'
    return [grp, one(False), "</g>", f"<g {ACCENT}>", grp, one(True), "</g>", "</g>"]


def fig_iteration():
    H = 314
    s = Svg("fig-iteration", W, H, "One iteration of v2.1.0 on eight threads",
            "Eight thread lanes with time running left to right, cut into the phases of one "
            "iteration of v2.1.0 in order: divide, reset face types, refine meshes, contact, "
            "internal forces, time integration, remove cells. Contact takes about three quarters "
            "of the width, and during the grid build at its start, time integration and remove "
            "cells one lane works while the other seven are hatched as waiting.")
    x0, x1 = 78, 706
    n, lh, lg = 8, 9, 5
    yT = 92
    yB = yT + n * lh + (n - 1) * lg
    g = 3
    total = x1 - x0
    wc = 0.75 * total                       # contact, grid build included: the one measured share
    ws = (total - wc - 6 * g) / 6.0         # the six other phases, drawn equal
    names = ["divide", "reset face types", "refine meshes", "contact",
             "internal forces", "time integration", "remove cells"]
    serial = {"time integration", "remove cells"}
    cols, x = [], x0
    for nm in names:
        w = wc if nm == "contact" else ws
        cols.append((x, w))
        x += w + g
    cx0, cw = cols[3]
    gb = ws                                 # grid build, drawn as wide as a short phase

    def lanes(xa, w, rows):
        return [rect(xa, yT + k * (lh + lg), w, lh, rx=1.5) for k in rows]

    work, idle = [], []
    for nm, (xa, w) in zip(names, cols):
        if nm == "contact":
            work += lanes(xa, gb, [0]) + lanes(xa + gb + g, w - gb - g, range(n))
            idle += [(xa, gb)]
        elif nm in serial:
            work += lanes(xa, w, [0])
            idle += [(xa, w)]
        else:
            work += lanes(xa, w, range(n))
    # the lanes are v2.1.0's threads, so blocks and hatching are both in the accent
    s.open_accent()
    s.open(**WORK)
    s.add(work)
    s.close()
    s.add(waiting([(xa, yT + k * (lh + lg), w, lh) for xa, w in idle for k in range(1, n)], gap=4.5))
    s.close()
    # leaders: the three phases before contact step up to the left, the three after step down
    up = (26, 46, 66)
    dn = (yB + 24, yB + 44, yB + 64)
    d = []
    for i, yb in zip((0, 1, 2), up):
        xm = cols[i][0] + cols[i][1] / 2
        d.append(f"M{f(xm)},{f(yT - 4)} L{f(xm)},{f(yb - 4.5)} L{f(xm + 6)},{f(yb - 4.5)}")
    for i, yb in zip((4, 5, 6), dn):
        xm = cols[i][0] + cols[i][1] / 2
        d.append(f"M{f(xm)},{f(yB + 4)} L{f(xm)},{f(yb - 4.5)} L{f(xm - 6)},{f(yb - 4.5)}")
    xg = cx0 + gb / 2
    d.append(f"M{f(xg)},{f(yB + 4)} L{f(xg)},{f(dn[0] - 4.5)} L{f(xg + 6)},{f(dn[0] - 4.5)}")
    # contact: a measure line over its whole width
    ym = yT - 10
    d.append(f"M{f(cx0)},{f(ym + 4)} L{f(cx0)},{f(ym)} L{f(cx0 + cw)},{f(ym)} L{f(cx0 + cw)},{f(ym + 4)}")
    # thread bracket
    d.append(f"M{f(x0 - 6)},{f(yT)} L{f(x0 - 10)},{f(yT)} L{f(x0 - 10)},{f(yB)} L{f(x0 - 6)},{f(yB)}")
    s.add(hair(" ".join(d), op=0.55))
    ya = yB + 82
    s.add(arrow(x0, ya, x1, ya, head=6, hw=2.6, sw=HAIR, opacity=0.55))

    def one(nm):
        return f'{nm}<tspan dx="8" font-size="{SEC}" fill-opacity="{DIM}">one thread</tspan>'

    s.text_group()
    s.add(sec(x0 - 16, (yT + yB) / 2 + 13.5, "8 threads", anchor="end"))
    for i, yb in zip((0, 1, 2), up):
        s.add(lab(cols[i][0] + cols[i][1] / 2 + 10, yb, names[i]))
    for i, yb in zip((4, 5, 6), dn):
        nm = names[i]
        s.add(lab(cols[i][0] + cols[i][1] / 2 - 10, yb, one(nm) if nm in serial else nm, anchor="end"))
    xc = cx0 + cw / 2 + 40
    s.add(lab(xc, 46, "contact", anchor="middle"))
    s.add(sec(xc, 65, "about three quarters of an iteration at 100,000 cells", anchor="middle"))
    s.add(lab(xg + 10, dn[0], one("grid build")))
    s.add(sec(x0, ya + 20, "only the share of contact is measured; the other widths are not to scale"))
    s.add(sec(x1, ya + 20, "time", anchor="end"))
    s.add(sec(xg + 10, dn[1], "hatched: the other seven threads wait"))
    s.close()
    s.open_accent()
    s.text_group()
    s.add(lab(x0 - 16, (yT + yB) / 2 - 4.5, "v2.1.0", 14.5, anchor="end", weight=600))
    s.close()
    s.close()
    s.write(os.path.join(OUT, "fig-iteration.svg"))
    return dict(H=H, footer_baseline=ya + 20)


def fig_threads():
    costs = [2, 3, 2, 2, 3, 2,   6, 7, 5, 8, 6, 7,   3, 2, 4, 3, 2, 3,   2, 3, 2, 2, 3, 2]
    T, per = 4, 6
    heavy = [c >= 5 for c in costs]
    static = [[(i, costs[i]) for i in range(t * per, (t + 1) * per)] for t in range(T)]
    s_end = [sum(c for _, c in lane) for lane in static]
    s_max = max(s_end)
    dyn = [[] for _ in range(T)]
    heap = [(0, t) for t in range(T)]
    heapq.heapify(heap)
    for i, c in enumerate(costs):
        t0, t = heapq.heappop(heap)
        dyn[t].append((i, c, t0))
        heapq.heappush(heap, (t0 + c, t))
    d_end = [lane[-1][2] + lane[-1][1] for lane in dyn]

    lx, rx = 84, W - 14
    u = (rx - lx) / s_max
    lh, lgap = 16, 7
    s = Svg("fig-threads", W, 0, "Static blocks and dynamic scheduling",
            "Two timelines of the same loop over cells on four threads. With static blocks, the "
            "default v1.0 runs under, one thread gets all the expensive cells and runs long while "
            "the other three wait, drawn as hatching; with dynamic scheduling, which the contact "
            "loop of v2.1.0 uses, the expensive cells are spread out and all four threads finish "
            "close together, sooner.")
    fill = lambda i: 0.3 if heavy[i] else 0.06
    sq, sg = 15, 4
    yq = 30
    s.open(stroke="currentColor", stroke_width=OUTL)
    for i in range(len(costs)):
        s.add(rect(lx + i * (sq + sg), yq, sq, sq, rx=2, fill="currentColor", fill_opacity=fill(i)))
    s.close()
    h0 = lx + 6 * (sq + sg) - 1
    h1 = lx + 12 * (sq + sg) - sg + 1
    brace = f"M{f(h0)},{f(yq + sq + 4)} L{f(h0)},{f(yq + sq + 8)} L{f(h1)},{f(yq + sq + 8)} L{f(h1)},{f(yq + sq + 4)}"

    def timeline(y0, lanes_, ends, kind):
        # static is v1.0's default: plain ink, hatching included. dynamic is what v2.1.0's
        # contact loop runs under: the whole panel in the accent.
        if kind == "dynamic":
            s.open_accent()
        else:
            s.open()
        s.open(stroke="currentColor", stroke_width=OUTL)
        for t in range(T):
            yy = y0 + t * (lh + lgap)
            x = lx
            for item in lanes_[t]:
                i, c = item[0], item[1]
                if kind == "dynamic":
                    x = lx + item[2] * u
                s.add(rect(x + 0.75, yy, c * u - 1.5, lh, rx=2, fill="currentColor", fill_opacity=fill(i)))
                x += c * u
        s.close()
        xe = lx + max(ends) * u
        ybot = y0 + T * (lh + lgap) - lgap
        s.add(waiting([(lx + ends[t] * u + 1.5, y0 + t * (lh + lgap), xe - lx - ends[t] * u - 2.5, lh)
                       for t in range(T) if xe - lx - ends[t] * u > 3], gap=6))
        s.add(ink(seg((xe + 0.5, y0 - 5), (xe + 0.5, ybot + 5))))
        s.close()
        return xe, ybot

    ys = 122
    xe_s, yb_s = timeline(ys, static, s_end, "static")
    yd = yb_s + 70
    xe_d, yb_d = timeline(yd, dyn, d_end, "dynamic")
    ya = yb_d + 34
    s.add(hair(brace + " " + seg((xe_s + 0.5, yb_s + 26), (xe_s + 0.5, yb_d + 5)), op=0.5))
    s.add(arrow(lx, ya, rx, ya, head=6, hw=2.6, sw=HAIR, opacity=0.55))
    H = ya + 26
    s.lines[0] = s.lines[0].replace(f'viewBox="0 0 {W} 0"', f'viewBox="0 0 {W} {f(H)}"')
    s.text_group()
    s.add(sec(lx - 12, yq + 12, "the loop", anchor="end"))
    s.add(sec(lx + 24 * (sq + sg) + 6, yq + 12, "cells in index order"))
    s.add(sec((h0 + h1) / 2, yq + sq + 25, "expensive cells", anchor="middle"))
    s.add(lab(14, ys - 16, '<tspan font-weight="600">static</tspan><tspan dx="10" font-size="14">v1.0\'s default: one contiguous block of cells per thread</tspan>'))
    for y0 in (ys, yd):
        for t in range(T):
            s.add(sec(lx - 12, y0 + t * (lh + lgap) + 12.5, f"thread {t + 1}", anchor="end"))
    s.add(sec(xe_s - 7, yb_s + 21, "loop ends", anchor="end"))
    s.add(sec(xe_d + 8, yb_d + 21, "loop ends"))
    s.add(sec(rx, ya + 19, "time", anchor="end"))
    s.add(sec(xe_s - 3, ys - 16, "hatched: waiting", anchor="end"))
    s.close()
    s.add(two_tone(14, yd - 16, [("dynamic", dict(font_weight=600), True),
                                 ("v2.1.0\'s contact loop:", dict(dx=10, font_size=14, font_weight=600), True),
                                 ("a free thread takes the next cell", dict(dx=5, font_size=14), False)]))
    s.write(os.path.join(OUT, "fig-threads.svg"))
    return dict(static_end=s_max, dynamic_ends=d_end, H=H)


# ---------------------------------------------------------------------------
# fig-grid: a slice through the edge of an aggregate, on the voxel grid
# ---------------------------------------------------------------------------
def clip_half(poly, px, py, nx, ny):
    """Keep the part of poly where (p - P).n <= 0."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da = (a[0] - px) * nx + (a[1] - py) * ny
        db = (b[0] - px) * nx + (b[1] - py) * ny
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def walk(poly, stops):
    """Points at the given arc lengths along a closed polygon (stops sorted, below the perimeter)."""
    n = len(poly)
    segl = [math.hypot(poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1]) for i in range(n)]
    out, acc, i = [], 0.0, 0
    for st in stops:
        while i < n - 1 and acc + segl[i] < st:
            acc += segl[i]
            i += 1
        t = (st - acc) / segl[i] if segl[i] > 0 else 0.0
        a, b = poly[i], poly[(i + 1) % n]
        out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def perimeter(poly):
    n = len(poly)
    return sum(math.hypot(poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1]) for i in range(n))


def rounded(poly, step=2.5, passes=10):
    """Round the corners of a polygon: resample finely, then smooth."""
    total = perimeter(poly)
    m = max(12, round(total / step))
    pts = walk(poly, [k * total / m for k in range(m)])
    for _ in range(passes):
        pts = [((pts[i - 1][0] + 2 * pts[i][0] + pts[(i + 1) % m][0]) / 4,
                (pts[i - 1][1] + 2 * pts[i][1] + pts[(i + 1) % m][1]) / 4) for i in range(m)]
    return pts


def mesh_nodes(poly, spacing, rng):
    total = perimeter(poly)
    m = max(8, round(total / spacing))
    off = rng.uniform(0, 1)
    return walk(poly, sorted(((k + off + rng.uniform(-0.2, 0.2)) / m) % 1.0 * total for k in range(m)))


def clip_seg(a, b, xa, ya, xb, yb):
    """Liang-Barsky: the part of segment a-b inside the rectangle, or None."""
    t0, t1 = 0.0, 1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    for p, q in ((-dx, a[0] - xa), (dx, xb - a[0]), (-dy, a[1] - ya), (dy, yb - a[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return None
            t0 = max(t0, r)
        else:
            if r < t0:
                return None
            t1 = min(t1, r)
    if t1 - t0 < 1e-9:
        return None
    return ((a[0] + t0 * dx, a[1] + t0 * dy), (a[0] + t1 * dx, a[1] + t1 * dy))


GRID_SEED = 5          # layout of the cells in fig-grid
GRID_PHASE = 0.9       # where the free surface bulges


def fig_grid():
    vs, cols, nrows = 50, 9, 5
    gx0, gy0 = 12, 14
    gw, gh = cols * vs, nrows * vs
    gx1, gy1 = gx0 + gw, gy0 + gh
    H = gy1 + 64
    s = Svg("fig-grid", W, H, "Finding contacts with a grid of voxels",
            "A slice through the edge of an aggregate of cells, "
            "laid over a square grid of voxels. A node deep inside sits in a voxel "
            "that lists many faces of other cells, drawn heavier, and a node on the free surface "
            "sits in a voxel that lists few or none.")
    rng = random.Random(GRID_SEED)
    d = 106.0
    gap = 2.4                 # half the hair of space between two membranes
    Rc = 0.60 * d             # how far a free side bulges
    centres = []
    for j in range(-2, 6):
        yy = gy0 - 30 + j * d * 0.866
        for i in range(-2, 6):
            xx = gx0 - 40 + i * d + (d / 2 if j % 2 else 0)
            if xx < gx0 + 0.56 * gw + 20 * math.sin((yy - gy0) / 70 + GRID_PHASE):
                centres.append((xx + rng.uniform(-7, 7), yy + rng.uniform(-7, 7)))
    cells = []
    for i, (cx, cy) in enumerate(centres):
        poly = [(cx + Rc * math.cos(2 * math.pi * k / 72), cy + Rc * math.sin(2 * math.pi * k / 72))
                for k in range(72)]
        for j, (ox, oy) in enumerate(centres):
            if j == i:
                continue
            dist = math.hypot(ox - cx, oy - cy)
            if dist > 2 * Rc:
                continue
            nx, ny = (ox - cx) / dist, (oy - cy) / dist
            cut = dist / 2 - gap
            poly = clip_half(poly, cx + nx * cut, cy + ny * cut, nx, ny)
        cells.append(mesh_nodes(rounded(poly, passes=12), 12.5, rng))

    def inside(p, m=0.0):
        return gx0 + m <= p[0] <= gx1 - m and gy0 + m <= p[1] <= gy1 - m

    def vox(p):
        return (int((p[0] - gx0) // vs), int((p[1] - gy0) // vs))

    pad = 2.0                 # a face is listed in every voxel its padded box touches
    binned = {}
    for ci, nodes in enumerate(cells):
        m = len(nodes)
        for k in range(m):
            a, b = nodes[k], nodes[(k + 1) % m]
            xa, xb = min(a[0], b[0]) - pad, max(a[0], b[0]) + pad
            ya, yb = min(a[1], b[1]) - pad, max(a[1], b[1]) + pad
            for vx in range(int((xa - gx0) // vs), int((xb - gx0) // vs) + 1):
                for vy in range(int((ya - gy0) // vs), int((yb - gy0) // vs) + 1):
                    binned.setdefault((vx, vy), []).append((ci, k))

    def others(v, ci):
        return [(c, k) for c, k in binned.get(v, []) if c != ci]

    def frac(p, v):
        return (p[0] - gx0) / vs - v[0], (p[1] - gy0) / vs - v[1]

    def surrounded(v):
        return all((v[0] + a, v[1] + b) in binned for a in (-1, 0, 1) for b in (-1, 0, 1))

    # deep node: every voxel round its own holds cells, and its voxel lists the most faces of
    # other cells
    best = None
    for ci, nodes in enumerate(cells):
        for p in nodes:
            if not inside(p, 2):
                continue
            v = vox(p)
            fx, fy = frac(p, v)
            if not (1 <= v[0] <= 3 and 2 <= v[1] <= 3 and surrounded(v)):
                continue
            if not (0.2 < fx < 0.8 and 0.2 < fy < 0.8):
                continue
            sc = len(others(v, ci)) - 4 * max(abs(fx - 0.5), abs(fy - 0.5))
            if best is None or sc > best[0]:
                best = (sc, ci, p, v)
    if best is None:
        raise SystemExit("fig-grid: no deep node found; change GRID_SEED")
    _, dci, dnode, dv = best
    # surface node: nothing from other cells in its voxel, only empty voxels to its right
    best = None
    for ci, nodes in enumerate(cells):
        for p in nodes:
            if not inside(p, 2):
                continue
            v = vox(p)
            fx, fy = frac(p, v)
            if not (0 <= v[1] <= 2) or others(v, ci) or not (0.2 < fx < 0.8 and 0.2 < fy < 0.8):
                continue
            if any((c, v[1]) in binned for c in range(v[0] + 1, cols)):
                continue
            sc = p[0] - 40 * abs(v[1] - 1)
            if best is None or sc > best[0]:
                best = (sc, ci, p, v)
    if best is None:
        raise SystemExit("fig-grid: no free-surface node found; change GRID_SEED")
    _, sci, snode, sv = best

    # grid
    g = []
    for i in range(cols + 1):
        g.append(f"M{f(gx0 + i * vs)},{f(gy0)} L{f(gx0 + i * vs)},{f(gy1)}")
    for j in range(nrows + 1):
        g.append(f"M{f(gx0)},{f(gy0 + j * vs)} L{f(gx1)},{f(gy0 + j * vs)}")
    s.add(hair(" ".join(g), op=0.28))
    # cells, cut at the edge of the crop
    fills, strokes, nodes_in = [], [], []
    for nodes in cells:
        poly = list(nodes)
        for (px_, py_, nx, ny) in ((gx0, 0, -1, 0), (gx1, 0, 1, 0), (0, gy0, 0, -1), (0, gy1, 0, 1)):
            poly = clip_half(poly, px_, py_, nx, ny) if poly else poly
        if len(poly) >= 3:
            fills.append(poly_d(poly))
        m = len(nodes)
        for k in range(m):
            c = clip_seg(nodes[k], nodes[(k + 1) % m], gx0, gy0, gx1, gy1)
            if c:
                strokes.append(seg(c[0], c[1]))
        nodes_in += [p for p in nodes if inside(p, 1.5)]
    s.add(path(" ".join(fills), fill="currentColor", fill_opacity=0.05, stroke="none"))
    s.add(ink(" ".join(strokes), sw=OUTL, opacity=0.85))
    s.open(fill="currentColor", stroke="none", opacity=0.8)
    s.add(dots(nodes_in, 1.4))
    s.close()
    # accent: the two voxels, their nodes, and the faces of other cells listed in the deep one
    segs, ends = [], set()
    for c, k in others(dv, dci):
        a, b = cells[c][k], cells[c][(k + 1) % len(cells[c])]
        cl = clip_seg(a, b, gx0, gy0, gx1, gy1)
        if cl:
            segs.append(seg(cl[0], cl[1]))
            ends |= {p for p in (a, b) if inside(p)}
    lxr = gx1 + 16
    sy = gy0 + sv[1] * vs + vs / 2
    dxl = gx0 + dv[0] * vs
    yl = gy1 + 30
    s.open_accent()
    for v in (dv, sv):
        s.add(rect(gx0 + v[0] * vs, gy0 + v[1] * vs, vs, vs, fill="currentColor", fill_opacity=0.1,
                   stroke="currentColor", stroke_width=SW))
    s.add(ink(" ".join(segs), sw=2.4))
    s.add(dots(sorted(ends), 2.3, fill="currentColor", stroke="none"))
    for p in (dnode, snode):
        s.add(circle(p[0], p[1], 4.2, fill="currentColor", stroke="none"))
    s.add(ink(seg((gx0 + (sv[0] + 1) * vs, sy), (lxr - 6, sy)) + " "
              + seg((dxl + vs / 2, gy0 + (dv[1] + 1) * vs), (dxl + vs / 2, yl - 15)), sw=HAIR))
    s.close()
    vy = gy0 + (nrows - 1) * vs + vs / 2
    s.add(leader(lxr - 6, vy, gx1 - vs / 2, vy))
    s.add(circle(gx1 - vs / 2, vy, 1.8, fill="currentColor", stroke="none", opacity=0.6))
    s.text_group()
    s.add(lab(lxr, sy - 4, "a node on the free surface"))
    s.add(sec(lxr, sy + 15, "its voxel lists few or no"))
    s.add(sec(lxr, sy + 32, "faces of other cells"))
    s.add(lab(dxl, yl, "a node deep inside"))
    s.add(sec(dxl, yl + 19, "its voxel lists many faces of other cells (drawn heavier)"))
    s.add(sec(lxr, vy + 4.5, "one voxel"))
    s.add(sec(lxr, yl, "a 2D slice, so each face"))
    s.add(sec(lxr, yl + 17, "shows as a line segment"))
    s.close()
    s.write(os.path.join(OUT, "fig-grid.svg"))
    return dict(cells=len(cells), deep_faces=len(segs), dv=dv, sv=sv, H=H)


# ---------------------------------------------------------------------------
# fig-scheduler: what the loops read, and what the detector sets
# ---------------------------------------------------------------------------
def fig_scheduler():
    H = 300
    s = Svg("fig-scheduler", W, H, "What the scheduler reaches in adaptive mode",
            "Three schedule kinds, static, dynamic and guided, each point down to the group of loops "
            "that runs under it. Beside them the cell count, the divisions in the last 50 iterations "
            "and the cost spread set a phase and then a global schedule, drawn dashed, with nothing "
            "under it: no loop runs under the global schedule.")
    bw, bh = 144, 54                 # loop boxes
    kw_, kh = 96, 32                 # kind boxes
    cxs = (88, 240, 392)
    yk, yl = 150, 228                # tops of the kind row and the loop row
    groups = [("static", "reset face types", "refine meshes", False),
              ("dynamic", "contact", "node-node, node-face", True),
              ("guided", "polarization", "internal forces", False)]
    box = dict(stroke="currentColor", stroke_width=OUTL, fill="none")
    ar = dict(head=6.5, hw=2.8, sw=SW)
    for x in cxs:
        s.add(rect(x - kw_ / 2, yk, kw_, kh, rx=6, **box))
        s.add(rect(x - bw / 2, yl, bw, bh, rx=6, stroke="currentColor", stroke_width=OUTL,
                   fill="currentColor", fill_opacity=0.05))
        s.add(arrow(x, yk + kh + 4, x, yl - 4, **ar))
    # the detector, off to the side: three inputs, the phase, the global schedule
    gx, gw = 486, 220
    gcx = gx + gw / 2
    ph = (532, 80, 84, 30)
    xcc, xcp, xdv, xcs = gx + 10, ph[0] + 12, ph[0] + ph[2] - 12, gx + gw - 36
    s.add(rect(ph[0], ph[1], ph[2], ph[3], rx=6, **box))
    s.add(arrow(xcp, 58, xcp, ph[1] - 4, **ar))                          # cell count -> phase
    s.add(arrow(xdv, 64, xdv, ph[1] - 4, **ar))                          # divisions -> phase
    s.add(arrow(ph[0] + ph[2] / 2, ph[1] + ph[3] + 4, ph[0] + ph[2] / 2, yk - 4, **ar))   # phase -> global
    s.add(arrow(xcc, 58, xcc, yk - 4, **ar))                             # cell count -> global
    s.add(arrow(xcs, 108, xcs, yk - 4, **ar))                            # cost spread -> global
    s.open_accent()
    s.add(rect(gx, yk, gw, kh, rx=6, stroke="currentColor", stroke_width=SW, fill="currentColor",
               fill_opacity=0.07, stroke_dasharray="5 4"))
    s.close()
    s.text_group()
    s.add(lab(cxs[0] - bw / 2, yk - 40, "one fixed kind per group of loops"))
    s.add(sec(cxs[0] - bw / 2, yk - 21, "set when the solver starts"))
    for x, (kind, l1, l2, dim2) in zip(cxs, groups):
        s.add(text(x, yk + kh / 2 + 5, kind, 14, anchor="middle", family=MONO))
        s.add(lab(x, yl + 23, l1, anchor="middle"))
        s.add(sec(x, yl + 42, l2, anchor="middle") if dim2 else lab(x, yl + 42, l2, anchor="middle"))
    s.add(lab(gx, 20, f'detector<tspan dx="8" font-size="{SEC}" fill-opacity="{DIM}">every 50 iterations</tspan>'))
    s.add(sec(gx, 50, "cell count"))
    s.add(sec(gx + gw, 42, "divisions in the", anchor="end"))
    s.add(sec(gx + gw, 58, "last 50 iterations", anchor="end"))
    s.add(sec(gx + gw, 100, "cost spread", anchor="end"))
    s.add(lab(ph[0] + ph[2] / 2, ph[1] + ph[3] / 2 + 5, "phase", anchor="middle"))
    s.close()
    s.open_accent()
    s.text_group()
    s.add(lab(gcx, yk + kh / 2 + 5, "global schedule", anchor="middle"))
    s.add(lab(gcx, yl + 23, "no loop runs", anchor="middle"))
    s.add(lab(gcx, yl + 42, "under it", anchor="middle"))
    s.close()
    s.close()
    s.write(os.path.join(OUT, "fig-scheduler.svg"))


if __name__ == "__main__":
    print("mesh:", fig_mesh())
    print("iteration:", fig_iteration())
    print("threads:", fig_threads())
    if "all" in sys.argv[1:]:
        fig_forces()
        fig_divide()
        print("grid:", fig_grid())
        fig_scheduler()
    print("wrote to", OUT)
