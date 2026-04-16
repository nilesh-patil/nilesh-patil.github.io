# measured charts

The eight measured charts in the SimuCell3D post (`fig-lead`, `fig-mult`, `fig-speed`, `fig-busy`, `fig-small`, `fig-memory`, `fig-cases`, `fig-path`) are inline SVG in the post itself. This folder holds the script that draws them and the exact values behind every mark.

```bash
python3 extract_report_data.py <report data dir> ../data   # perf.js, speed.js, outcomes.js, rawperf.js -> JSON
python3 build_charts.py                                    # writes datapoints/<id>.csv and out/<id>.svg
python3 build_charts.py fig-speed                          # one chart
python3 check_svgs.py                                      # the inline-SVG rules below
```

`build_charts.py` is standard library only and deterministic. It reads `../data/{perf,speed,outcomes,rawperf}.json`, which are the benchmark report's own data files (480 runs: the November benchmark with 8 threads and the repeat a week later, mostly with 16). Those files are about 3 MB and are not committed; `datapoints/` is the committed record. Every row there has a `source` column giving the JSON file and key path it was read from.

Each output file is one `<svg>` element. Paste it between `<figure>` and `<figcaption>` in the post with every line flush left and no blank lines inside.

What the charts keep to:

- `viewBox` 720 wide (the figure block is 756 px on a laptop), nothing smaller than 12.5 units.
- Strokes and text in `currentColor`, so a chart follows the light, dark and sepia themes. One accent, `var(--global-accent, currentColor)`, which always means v2.1.0 and nothing else.
- Direct labels, no legend boxes. A multiplier is bold and sits on the marks it compares.
- Marks are placed from the exact values. The words printed on a chart are rounded the way the post rounds them, so read exact numbers from the CSVs.
- Names on the charts are "v1.0", "patched v1.0", "v2.1.0" and "development builds". The data's build codes appear only in the CSVs: B0 is v1.0 as tagged, B1 is v1.0 with two crash fixes, B3 to B6 are the four development builds, B7 is v2.1.0.

Per chart:

| chart | what it plots | from |
|---|---|---|
| `fig-lead` | cells over wall-clock hours on the growth run at 2.5e-8 s, every long run of patched v1.0 and v2.1.0 | `perf.json` run curves |
| `fig-mult` | v2.1.0 as a multiple of v1.0, seven rows | `perf.json`, `speed.json`, `outcomes.json` |
| `fig-speed` | hours to reach each cell count, 16 threads, one matched pair | `perf.json` headline pair |
| `fig-busy` | share of the machine kept busy over matched three-hour growth runs, from GNU time | `perf.json` threads |
| `fig-small` | time to finish the four small tissues, 16 threads | `outcomes.json` |
| `fig-memory` | resident memory over cells, 16 threads | `perf.json` memory |
| `fig-cases` | how each of the 20 cases ended on three builds, November, 8 threads | `outcomes.json` completion |
| `fig-path` | contact-search time by output path length, 8 threads, 31 runs | `perf.json` two-state records |

`check_svgs.py` checks the rules above; its optional `edges` mode renders each chart with headless Chrome and needs Pillow.

The copies of these charts inside the post carry a few label edits made by hand on 7 December 2026 (thousands written as `150k` on the lead chart's axis and in three row labels of the multiples chart, and in two descriptions). `out/` from this script still writes `150,000`, so after a rebuild either reapply those edits or keep the post's copies.
