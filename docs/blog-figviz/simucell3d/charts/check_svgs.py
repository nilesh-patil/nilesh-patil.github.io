#!/usr/bin/env python3
"""Check every out/*.svg against the post's inline-SVG rules. Exits non-zero on a violation.
  python check_svgs.py          the text rules
  python check_svgs.py edges    also render each chart on white and make sure no ink touches
                                the edge of the viewBox (a clipped label would)
"""
import os
import re
import subprocess
import sys
import xml.dom.minidom

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SHOTS = os.path.join(HERE, "shots")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BANNED = ["overlap", "superpos", "packed", "packing", "dense", "confluent", "interpenetr", "realistic"]
# words the post caps or bans; a figure's labels, title and desc are part of the post file
PROSE = [r"\bagainst\b", r"\bsits\b", r"\barrives?\b", r"\bworks out\b", r"\bB[0-7]\b", r"\bdev [1-4]\b",
         r"\bvs\b"]
# the eight charts of the post; a missing chart or a stray one (fig-threads16 was removed) fails
IDS = ["fig-lead", "fig-mult", "fig-speed", "fig-memory", "fig-cases", "fig-path", "fig-busy", "fig-small"]
bad = 0


def fail(name, msg):
    global bad
    bad += 1
    print(f"FAIL {name}: {msg}")


def edges(name, raw, h):
    from PIL import Image
    os.makedirs(SHOTS, exist_ok=True)
    html = os.path.join(SHOTS, "_edge.html")
    png = os.path.join(SHOTS, "_edge.png")
    with open(html, "w") as fh:
        fh.write('<!doctype html>\n<html><head><meta charset="utf-8"></head>\n'
                 '<body style="margin:0;background:#fff;color:#000;--global-accent:#000">\n'
                 f'<div style="width:720px;font-family:-apple-system, system-ui, sans-serif">\n{raw}</div>\n'
                 '</body></html>\n')
    hh = int(h) + 1
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size=720,{hh}",
                    f"--screenshot={png}", "file://" + html], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)
    im = Image.open(png).convert("L")
    w, hpx = im.size
    px = im.load()
    hit = []
    for x in list(range(0, 4)) + list(range(w - 4, w)):
        if any(px[x, y] < 200 for y in range(hpx)):
            hit.append("left" if x < 4 else "right")
    for y in list(range(0, 3)) + list(range(int(h) - 3, int(h))):
        if any(px[x, y] < 200 for x in range(w)):
            hit.append("top" if y < 3 else "bottom")
    os.remove(html)
    os.remove(png)
    if hit:
        fail(name, f"ink at the {sorted(set(hit))} edge of the viewBox")


found = sorted(n[:-4] for n in os.listdir(OUT) if n.endswith(".svg"))
if found != sorted(IDS):
    fail("out/", f"expected {sorted(IDS)}, found {found}")
for name in sorted(os.listdir(OUT)):
    if not name.endswith(".svg"):
        continue
    fid = name[:-4]
    raw = open(os.path.join(OUT, name), encoding="utf8").read()
    lines = raw.split("\n")
    if lines[-1] == "":
        lines = lines[:-1]
    xml.dom.minidom.parseString(raw)   # well formed
    if not re.fullmatch(rf'<svg viewBox="0 0 720 [0-9.]+" role="img" aria-labelledby="{fid}-t {fid}-d" '
                        r'style="width:100%;height:auto;max-width:720px;color:inherit" '
                        r'xmlns="http://www.w3.org/2000/svg">', lines[0]):
        fail(name, "root tag")
    if not lines[1].startswith(f'<title id="{fid}-t">') or not lines[2].startswith(f'<desc id="{fid}-d">'):
        fail(name, "title/desc must be lines 2 and 3")
    if any(not l.strip() for l in lines):
        fail(name, "blank line")
    for i, l in enumerate(lines, 1):
        # one element per line: a line opens at most one non-inline element
        opens = [t for t in re.findall(r"<([a-zA-Z]+)", l) if t != "tspan"]
        if len(opens) > 1:
            fail(name, f"line {i} holds more than one element: {opens}")
        if re.search(r"<[a-z]+[^>]*/>", l):
            fail(name, f"line {i} self-closing tag")
    ids = re.findall(r'\bid="([^"]+)"', raw)
    if sorted(ids) != sorted([f"{fid}-t", f"{fid}-d"]):
        fail(name, f"ids {ids}")
    for tok in ("--", "{{", "{%", "<style", "<script", "—", "–", "~", "×", "≈"):
        if tok in raw.replace("var(--global-accent", "var("):
            fail(name, f"contains {tok!r}")
    cols = set(re.findall(r'(?:fill|stroke)="([^"]+)"', raw)) - {"currentColor", "none"}
    if cols:
        fail(name, f"colours other than currentColor: {cols}")
    if re.search(r"#[0-9a-fA-F]{3,6}\b|rgb\(", raw):
        fail(name, "hard-coded colour")
    styles = set(re.findall(r'style="([^"]+)"', raw))
    styles -= {"width:100%;height:auto;max-width:720px;color:inherit", "color:var(--global-accent, currentColor)"}
    if styles:
        fail(name, f"style attributes: {styles}")
    sizes = [float(x) for x in re.findall(r'font-size="([0-9.]+)"', raw)]
    if sizes and min(sizes) < 12.5:
        fail(name, f"font-size {min(sizes)}")
    words = " ".join(re.sub(r"<[^>]+>", " ", l) for l in lines)
    low = words.lower()
    for w in BANNED:
        if w in low:
            fail(name, f"banned word {w!r}")
    for pat in PROSE:
        if re.search(pat, words):
            fail(name, f"word the post caps or bans: {pat}")
    if re.search(r"\d\s?k\b", words) or re.search(r"\d\s?x\b", words):
        fail(name, "k suffix or x multiplier")
    kb = len(raw.encode("utf8")) / 1024
    if kb > 60:
        fail(name, f"{kb:.1f} KB")
    h = float(re.search(r'viewBox="0 0 720 ([0-9.]+)"', raw).group(1))
    if "edges" in sys.argv[1:]:
        edges(name, raw, h)
    print(f"ok   {name}: {kb:5.1f} KB, {len(lines)} lines, height {h:g}, smallest text {min(sizes):g}")
sys.exit(1 if bad else 0)
