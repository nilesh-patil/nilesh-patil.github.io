# line drawings

The three concept drawings in the SimuCell3D post (`fig-mesh`, `fig-iteration`, `fig-threads`) are inline SVG in the post itself. This folder holds the script that draws them, so a label can be changed in one place. The script can also draw four more that an earlier version of the post used (`fig-forces`, `fig-divide`, `fig-grid`, `fig-scheduler`).

```bash
python3 build_figs.py   # needs numpy; writes out/<id>.svg
```

Each output file is one `<svg>` element. Paste it between `<figure>` and `<figcaption>` in the post with every line flush left and no blank lines inside.

Rules the script keeps to: `viewBox` 720 wide (the figure block is 756 px on a laptop), strokes and text in `currentColor` so the drawing follows the light, dark and sepia themes, one accent through `var(--global-accent, currentColor)` that marks v2.1.0 (the lanes in `fig-iteration`, the dynamic panel in `fig-threads`), and `role="img"` with a `<title>` and `<desc>`.

`fig-threads` and the short phases in `fig-iteration` are schematic, not measured. In `fig-iteration` only the width of the contact block (about three quarters of the timed phases at 100,000 cells) comes from the benchmark.
