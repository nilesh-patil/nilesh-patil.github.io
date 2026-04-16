"""Chart helpers for the six measured charts. kit.py (beside this file) is a copy of the
drawing kit's basic SVG helpers; this file adds scales and marks."""
import math

from kit import attrs, circle, f, line, path, poly_d, text

_NARROW = set("iljI.,:;'|!1 ()[]ft")
_WIDE = set("mwMW%")


def tw(s, size=14, weight=None):
    """Rough rendered width of a string in the system sans, in viewBox units."""
    w = 0.0
    for ch in s:
        if ch in _NARROW:
            w += 0.31
        elif ch in _WIDE:
            w += 0.86
        elif ch.isupper():
            w += 0.67
        elif ch.isdigit():
            w += 0.60
        else:
            w += 0.54
    return w * size * (1.04 if weight else 1.0)


class Log:
    """Log scale: value range [v0, v1] mapped to pixel range [p0, p1]."""

    def __init__(self, v0, v1, p0, p1):
        self.a, self.b, self.p0, self.p1 = math.log10(v0), math.log10(v1), p0, p1

    def __call__(self, v):
        return self.p0 + (math.log10(v) - self.a) / (self.b - self.a) * (self.p1 - self.p0)


class Lin:
    def __init__(self, v0, v1, p0, p1):
        self.a, self.b, self.p0, self.p1 = v0, v1, p0, p1

    def __call__(self, v):
        return self.p0 + (v - self.a) / (self.b - self.a) * (self.p1 - self.p0)


def polyline(pts, **kw):
    kw.setdefault("fill", "none")
    kw.setdefault("stroke", "currentColor")
    return path(poly_d(pts, close=False), **kw)


def cross(x, y, r=3.6, sw=1.25, **kw):
    """Small x mark: a run that stopped with an error."""
    d = f"M{f(x - r)},{f(y - r)} L{f(x + r)},{f(y + r)} M{f(x - r)},{f(y + r)} L{f(x + r)},{f(y - r)}"
    return path(d, stroke="currentColor", stroke_width=sw, fill="none", stroke_linecap="round", **kw)


def dot(x, y, r=3.6, **kw):
    return circle(x, y, r, fill="currentColor", stroke="none", **kw)


def ring(x, y, r=3.6, sw=1.25, **kw):
    return circle(x, y, r, fill="none", stroke="currentColor", stroke_width=sw, **kw)


def hair(x1, y1, x2, y2, opacity=0.3, sw=0.75, dash=None, **kw):
    return line(x1, y1, x2, y2, stroke="currentColor", stroke_width=sw, opacity=opacity,
                stroke_dasharray=dash, fill="none", **kw)


def bar(x1, x2, y, h=7, **kw):
    """Horizontal bar as a closed path, so the ends sit exactly on the values."""
    d = poly_d([(x1, y - h / 2), (x2, y - h / 2), (x2, y + h / 2), (x1, y + h / 2)])
    return path(d, fill="currentColor", stroke="none", **kw)


def mixed(svg, x, y, parts, anchor="start", size=14):
    """One line of text whose parts differ in style, laid out by the browser so no width
    has to be guessed. parts = [(string, attribute dict, accent?)]. When a part is in the
    accent the line is drawn twice, once in ink and once in the accent, each copy with the
    other's parts transparent, so both copies share exactly the same layout."""
    def one(show_accent):
        spans = []
        for s, a, acc in parts:
            a = dict(a)
            if acc != show_accent:
                a["fill_opacity"] = 0
            spans.append(f"<tspan{attrs(**a)}>{s}</tspan>")
        return f'<text x="{f(x)}" y="{f(y)}"{attrs(text_anchor=anchor, font_size=size)}>{"".join(spans)}</text>'
    if any(not acc for _, _, acc in parts):
        svg.text_group()
        svg.add(one(False))
        svg.close()
    if any(acc for _, _, acc in parts):
        svg.open_accent()
        svg.text_group()
        svg.add(one(True))
        svg.close()
        svg.close()


def thin(pts, n):
    """Keep about n points of a curve, always keeping the first and the last."""
    if len(pts) <= n:
        return list(pts)
    idx = sorted({round(i * (len(pts) - 1) / (n - 1)) for i in range(n)})
    return [pts[i] for i in idx]
