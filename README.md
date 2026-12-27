# Papyrus Gap Bridge

Suggest a centerline between two short marks on the same papyrus sheet in a CT section. The scan stays intact. The missing part is the annotation.

**[Download the interactive example](https://github.com/ssophiz/papyrus-gap-bridge/raw/refs/heads/main/Papyrus-One-Point.html)** · [Local input guide](ONE_POINT.md) · [Measurements](#results-on-pherc-paris-4) · [Original December submission](https://github.com/ssophiz/papyrus-gap-bridge/tree/439ba608299a8030694d2214bbe79f073069725f)

Open the downloaded HTML in a browser. It contains only synthetic examples and runs offline.

1. Start with **Crowded layers**. Clear the sample mark and turn on **Show reference** to find the jump.
2. Click the second image on the intended sheet, or use **Try sample mark**. The solver updates the entire path with one constraint.
3. Select **Test ±1 px** to see where a one-pixel marking error could move the path. Inspect that region before saving a CSV. Either alternative can be wrong.

## What changes with one more mark?

On 434 further gaps from 12 separate regions of the same scroll, we simulated supplying one accurate row at a suggested column. Mean row error away from the marks fell from **0.63500 to 0.59066 px**. Marking the midpoint instead gave **0.59731 px**. Our suggestion corrected three wrong-layer contacts but introduced one. At the longer span, the total number of contacts stayed at five.

These are reference marks from labels. We did not time human annotators. On the earlier 554 paths the midpoint did better than the suggestion. [See the paired trial, including the shifted marks and failures](ONE_POINT.md).

## Automatic tracing

A narrow dark seam or a brighter neighbor can pull a trace onto the next sheet. This tool gives an annotator a half-pixel proposal, a second path for comparison and a list of columns to inspect. It reads a window from an NPY array or a local Zarr array, including an individual OME-Zarr level. It writes a new CSV and leaves the source untouched.

![Synthetic bend with known flanks, hidden trajectory and two estimates](example.svg)

The illustration uses a generated signal. It is a quick check of the workflow. Results on real Scroll 1 data are below.

## Run the example

Tested with Python 3.13.13. Use a fresh virtual environment and run in the checkout.

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v test_annotate
python -B example.py example-run
python -B annotate.py example-run/example.npy example-run/marks.json second.csv --roi 0 0 112 80
```

Open `example-run/example.svg` to compare the two estimates. The last command runs the same example through the standalone command. Use a fresh output name each time.

## Give it a local slice

Pick a rectangular crop. Choose axes so the sheet crosses the gap once in each column. Mark the same sheet on both sides. In the following example the source has storage axes z, y, x. Slice 1 is fixed. Rows 7 through 50 and columns 9 through 42 are included.

```sh
python -B annotate.py scan.ome.zarr/0 marks.json proposal.csv --axes zyx --plane yx --index 1 --roi 7 9 51 43
```

The marks file contains consecutive [column, row] pairs in the full selected level. Left marks start at the first crop column. Right marks end at its last column. Here is an example.

```json
{
  "left": [[9,27.25],[10,27.25],[11,27.25],[12,27.25],[13,27.25],[14,27.25]],
  "right": [[38,25.25],[39,25.25],[40,25.25],[41,25.25],[42,25.25]]
}
```

Use at least five points per side. The evaluation used twelve. The model can span 2–256 missing columns, with a slope limit of two rows per column. Only 28 and 56 were measured on the archived data. Read the CSV in storage axis order. No physical scale conversions are made. Keep all input files on a trusted local disk. See the [Korean CLI notes](CLI.md) for limits.

Inspect every proposed point, starting with `review=1`. The numerical indicators are diagnostics. A large alternative displacement, a weak profile match or inconsistent marks can flag ambiguous columns. In the holdout set, 238 of 554 paths had at least one flag. Four of five paths touching another labeled instance were flagged somewhere. One such path was among the 316 unflagged paths. A flat image returns a geometric guess with all points marked for manual inspection.

## What changes the trace

1. Estimate endpoint tangents and a blended geometric reference from the two flanks. Estimate whether the sheet is locally light or dark.
2. Build a cost image in a bounded corridor on a half-pixel row grid. Combine a background-subtracted, saturated ridge response with weak intensity and cross-sheet profile terms. The profiles come from both flanks.
3. Solve for the path jointly across the whole gap. The state includes the row and the incoming slope. The cost penalizes slope changes, travel and departure from the reference.
4. Trace another path with different brightness costs to expose disagreement. Export the proposal for human review. No labels inside the gap or trained model are needed for inference.

## Results on PHerc. Paris. 4

Data used for this study were obtained from **EduceLab-Scrolls**, via the Vesuvius Challenge's harmonized volumetric instance annotations. See [data credits and terms](SOURCES.md).

Five 256³ cubes supplied 202 development windows. After selecting the settings, I held the model and sample rules fixed for 15 spatially separate cubes with 554 windows at 379 sites. Windows can overlap. The scores are descriptive measurements on one scroll. Each cube contributes equally, regardless of its number of eligible traces.

| Method | Center MAE, px ↓ | Points on labeled sheet ↑ | Paths touching another instance ↓ | Raw count |
|---|---:|---:|---:|---:|
| Straight line | 1.2968 | 95.30% | 0.00% | 0 |
| Cubic Hermite | 1.4222 | 95.00% | 0.79% | 5 |
| Brightness path | 0.9158 | 99.22% | 2.23% | 12 |
| Flank profile | 1.1108 | 98.47% | 1.79% | 6 |
| Ridge only | 0.8867 | 99.44% | 1.26% | 6 |
| **Combined proposal** | **0.8292** | **99.66%** | **0.97%** | **5** |

Against the prespecified brightness comparison, the combined path reduced mean absolute row error by 9.45% and had lower error on 10 of 15 cubes. Against the ridge-only path it had lower error on 12 cubes. The straight line touched zero other labeled instances but often passed outside the intended sheet into background. The last column counts windows directly. Its ratio to 554 can differ from the equal-cube rate.

![Difference in centerline error over all 15 test cubes. Ten improved and five worsened.](regions.svg)

| Missing columns | Windows | Brightness MAE | Combined MAE | Other-instance paths, brightness → combined |
|---|---:|---:|---:|---:|
| 28 | 311 | 0.9113 | 0.7888 | 3 → 0 |
| 56 | 243 | 0.9259 | 0.8892 | 9 → 5 |

All five remaining wrong-layer paths occurred at the longer span. Split hard gaps with another human anchor when possible. The benchmark selects single contiguous reference runs with a feasible endpoint displacement. It excludes many folds and disconnected labels. The reference is the midpoint of a labeled run, which can differ from the physical surface of interest. This experiment measures annotation completion in intact slices. It establishes neither ink legibility nor whole-scroll unwrapping. The comparison algorithms are implementations in this repository. No comparison with the full VC3D workflow or claim of adoption is implied.

## Reproduce the measurements

Read [SOURCES.md](SOURCES.md) first. Only run the next two commands if you may use the archived public data under the applicable terms. They explicitly request a fixed subset of the official ZIP with HTTP byte ranges, totaling about 370 MB. They check archive offsets, lengths and CRC values. Use an unmodified checkout with LF source files. No login, accelerator or network service is needed for the subsequent calculations.

```sh
python -B fetch.py dev
python -B fetch.py holdout
python -B reproduce.py
python -B check_paths.py both
```

Use one clean checkout per full rerun. Results and inputs stay local and are ignored by Git. The independent checker reads masks with separate array indexing, verifies non-overlap, reconstructs selection and recomputes all path scores. [Aggregate values](aggregate.json) include both gap sizes. The [protocol record](frozen.json) documents a reader-only change for two equivalent NRRD type names after the first load failed. The estimator and scoring code stayed fixed. The summary check uses tolerances that may expose numerical differences on another platform.

## Inspect the failures locally

After the original reproduction steps above, create a private side-by-side viewer. It checks 554 paths for each of the six methods and lets you compare them on the same CT windows. Select **Unflagged crossing** first to see the contact the automatic review flags missed. Then inspect the other contacts and the full set.

```sh
python -B study_view.py private-study.html
python -B plot_cubes.py my-regions.svg
```

**Keep private-study.html on your own computer.** It embeds CT pixels, masks and trace coordinates. Open it locally. Choose a new filename for every run. Only the chart aggregates are suitable for sharing here. With Node.js 22 or later, run `node check-study-view.cjs private-study.html` to check all cases and filters and `node check-editor.cjs` to check the synthetic review controls.

## Authorship and license

An individual research contribution by ssophiz. OpenAI Codex assisted with the design, implementation, tests, analysis and documentation. The [MIT license](LICENSE) covers this software and synthetic example. No scan data, masks or per-path experimental coordinates are distributed.
