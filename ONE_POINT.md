# Correcting one point in a papyrus trace

When the automatic line follows the wrong sheet, try marking the center of the intended layer in the second view. The solver keeps both ends fixed and recomputes the whole gap. Inspect the new line all the way across before keeping it. One accurate mark can still produce a new crossing elsewhere.

## Try it offline

Open the included `Papyrus-One-Point.html` locally, or generate a copy with Python 3.13 and the packages in `requirements.txt`. No server, account or external script is required. The tests also use Node.js for parity checks.

```sh
python -m pip install -r requirements.txt
python -B -m unittest test_annotate test_pin_core test_review
python -B review.py demo.html --synthetic
```

1. **Clear mark** returns to the automatic trace. **Try sample mark** places one point on the generated reference, rounded to the nearest half row.
2. Click the second image, adjust the sliders or focus the second view and use the arrow keys. Escape clears the mark. The dashed vertical line suggests a column, not a row. Moving the point replaces the previous constraint.
3. Toggle **Show reference** on an artificial example to check the entire path. The four illustrations were chosen for visibility. The error displayed here includes the mark. This differs from the primary study measure below.
4. **Save CSV** writes gap coordinates in source axis order and records the original estimate, the pin, the initial review flags and the need for a complete manual check. Inspect every row. Flags come from the automatic path and are not recalibrated after editing.
5. **Test ±1 px** checks the two neighboring rows at your current column without changing your mark or the export. It counts every other column where either feasible path differs by at least a pixel from your current trace. **Locate column** highlights the largest shift. Both displaced marks may be infeasible near a flank. A small shift does not establish that the path is on the right layer.

For a local source with the same two flanks described in [the input guide](CLI.md), try the following procedure with an artificial NPY file first. Use new names for the directory and output.

```sh
python -B example.py example-run
python -B review.py study.html --source example-run/example.npy --marks example-run/marks.json --roi 0 0 112 80
```

For 3D data supply the axis order, plane and fixed index, for example `--axes zyx --plane yx --index 1`. A Zarr path should identify one array. The output has a contrast-scaled copy of the selected pixels, known flanks, original proposal and numeric costs. **Keep all source-derived HTML and CSV files private.** Input mode has no hidden reference or sample mark. Pixel coordinates refer to the selected resolution. Flat windows need manual tracing.

## How the point is chosen

The suggestion combines disagreement between alternative traces, distance from the straight line and local profile mismatch. A smoothing kernel and a center-weighted taper limit extreme suggestions near the flanks. The model uses the CT section and two observed flanks to choose a column. The annotator supplies the row. For an accepted mark, the dynamic program admits exactly one half-pixel state at that column. Keeping a single optimization across the mark preserves the incoming and outgoing slope interaction. The old automatic proposal remains available.

## Paired experiment on Scroll 1

The [protocol](protocol.json) fixes the estimator, sampling and evaluation code and the selection of 12 new non-overlapping cubes. Selection used only archive member names and non-overlap with the previous 20 cubes and with one another. All come from the same scroll. We removed part of a known annotation on an intact slice and kept 12 observed columns at either end.

This is a **simulated annotation** experiment. We choose both columns first, then read one reference row for each strategy. For even lengths the midpoint is the right central column. We also perturb the suggested point by one pixel vertically. An infeasible mark leaves the automatic prediction in the study. The primary metric averages absolute row error over the remaining columns of each gap, then paths in each cube, then cubes equally. All methods omit the union of the two candidate columns and their two neighbors on each side. This excludes 3,759 columns, leaving 13,741. The contact count covers the entire gap, including those excluded columns. A contact means at least one rounded row landed on another nonzero instance label.

| Condition | Mean error, px | Paths with contact | Resolved | New | Rejected marks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic | 0.63500 | 7 | 0 | 0 | 0 |
| Exact midpoint row | 0.59731 | 7 | 2 | 2 | 1 |
| Exact row at suggestion | 0.59066 | 5 | 3 | 1 | 1 |
| Suggested row minus 1 px | 0.60567 | 7 | 1 | 1 | 1 |
| Suggested row plus 1 px | 0.60067 | 5 | 3 | 1 | 2 |

The exact suggested mark reduced mean error by 6.98% relative to the automatic path. Error fell on 11 cubes and rose on one. The difference from the midpoint was only 0.00664 px. Among 243 gaps of 28 columns, mean error changed from 0.62206 to 0.55950 px and contacts went from two to zero. On 191 gaps of 56 columns, error changed from 0.64211 to 0.63002 px, while contacts stayed at five. Moving the suggested row up one pixel on these longer gaps increased mean error to 0.64963 px.

The earlier [holdout](scores-holdout.json) is retrospective here. On those 554 paths the exact midpoint beat the suggestion on the primary metric. Its automatic full-gap error of 0.82925 px uses all columns and should not be compared with a score that excludes the candidate neighborhoods. The [development](scores-dev.json) and [new](scores-fresh.json) summaries preserve both measures. The number of contacts is small. This study does not measure human accuracy, time saved, independent adoption, ink recovery or transfer to another scroll.

## Reproduce the new trial

Read [SOURCES.md](SOURCES.md) and the [data terms](https://scrollprize.org/data#licenses) first. The following optional research step fetches about 223 MB of paired archive ranges plus index data. The offline demo does not need it. Keep the downloads and generated hashes out of version control. Use a clean directory, LF line endings and enabled Python assertions.

```sh
python -B trial.py fetch
python -B read_fresh.py
python -B validate_trial.py
```

One of the 24 NRRD members uses raw little-endian uint16. The first load stopped on the second cube. The separate reader in `read_fresh.py` handles that encoding and checks the member hash before the frozen trial runs. The independent validator recalculates the aggregates and checks the 306 new-vs-old and new-vs-new pairs for non-overlap. For earlier sets, use the [original download instructions](README.md) before running `python -B trial.py dev` and `python -B trial.py holdout`.

Data used in the preparation of this analysis were obtained from the EduceLab-Scrolls dataset, EduceLab / University of Kentucky, via the Vesuvius Challenge. See [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084) and [source details](SOURCES.md). The software and artificial example use the MIT license. The external data retain their own terms. OpenAI Codex assisted with design, code, tests, analysis and documentation.
