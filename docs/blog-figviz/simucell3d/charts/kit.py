"""Small SVG helpers for the seven line drawings. Output rules: one element per
line, explicit closing tags, currentColor only, no blank lines."""
import math
import random

FONT = "-apple-system, system-ui, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
ACCENT = 'style="color:var(--global-accent, currentColor)"'


def f(x):
    s = f"{x:.1f}"
    if s.endswith(".0"):
        s = s[:-2]
    if s == "-0":
        s = "0"
    return s


def attrs(**kw):
    out = []
    for k, v in kw.items():
        if v is None:
            continue
        k = k.rstrip("_").replace("_", "-")
        if isinstance(v, float):
            v = f"{v:.3g}" if abs(v) < 1 else f(v)
        out.append(f'{k}="{v}"')
    return (" " + " ".join(out)) if out else ""


class Svg:
    def __init__(self, fid, w, h, title, desc):
        self.fid, self.w, self.h = fid, w, h
        self.lines = [
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-labelledby="{fid}-t {fid}-d" '
            f'style="width:100%;height:auto;max-width:{w}px;color:inherit" '
            f'xmlns="http://www.w3.org/2000/svg">',
            f'<title id="{fid}-t">{title}</title>',
            f'<desc id="{fid}-d">{desc}</desc>',
        ]

    def add(self, s):
        if isinstance(s, (list, tuple)):
            for x in s:
                self.add(x)
        elif s:
            self.lines.append(s)

    def open(self, **kw):
        self.lines.append(f"<g{attrs(**kw)}>")

    def open_accent(self, **kw):
        self.lines.append(f"<g {ACCENT}{attrs(**kw)}>")

    def close(self):
        self.lines.append("</g>")

    def text_group(self, **kw):
        kw.setdefault("fill", "currentColor")
        kw.setdefault("stroke", "none")
        self.lines.append(f'<g font-family="{FONT}" aria-hidden="true"{attrs(**kw)}>')

    def write(self, path):
        self.lines.append("</svg>")
        body = "\n".join(l for l in self.lines if l.strip())
        with open(path, "w") as fh:
            fh.write(body + "\n")


def line(x1, y1, x2, y2, **kw):
    return f'<path d="M{f(x1)},{f(y1)} L{f(x2)},{f(y2)}"{attrs(**kw)}></path>'


def path(d, **kw):
    return f'<path d="{d}"{attrs(**kw)}></path>'


def poly_d(pts, close=True):
    d = "M" + " L".join(f"{f(x)},{f(y)}" for x, y in pts)
    return d + (" z" if close else "")


def rect(x, y, w, h, rx=None, **kw):
    return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"{attrs(rx=rx, **kw)}></rect>'


def circle(x, y, r, **kw):
    return f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(r)}"{attrs(**kw)}></circle>'


def text(x, y, s, size=14, anchor=None, weight=None, opacity=None, italic=False, family=None, **kw):
    a = attrs(font_size=size, text_anchor=anchor, font_weight=weight, opacity=opacity,
              font_style="italic" if italic else None, font_family=family, **kw)
    return f'<text x="{f(x)}" y="{f(y)}"{a}>{s}</text>'


def sub(base, s, size=10):
    """base with a subscript, as tspans (baseline-shift is not portable)."""
    return (f'{base}<tspan dy="3.5" font-size="{size}" font-style="normal">{s}</tspan>'
            f'<tspan dy="-3.5" font-size="{size}"> </tspan>')


def arrow(x1, y1, x2, y2, head=6.5, hw=None, sw=1.3, **kw):
    """Line with an explicit filled head at (x2, y2). Returns [line, head]."""
    hw = hw if hw is not None else head * 0.42
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1.0
    ux, uy = dx / L, dy / L
    bx, by = x2 - ux * head, y2 - uy * head
    px, py = -uy, ux
    out = []
    if L > head:
        out.append(line(x1, y1, bx + ux * 0.5, by + uy * 0.5, stroke="currentColor",
                        stroke_width=sw, fill="none", **kw))
    out.append(path(poly_d([(x2, y2), (bx + px * hw, by + py * hw), (bx - px * hw, by - py * hw)]),
                    fill="currentColor", stroke="none", **{k: v for k, v in kw.items() if k == "opacity"}))
    return out

