"""Render the 554 holdout cases after reproduce.py, entirely offline.

The generated page embeds cropped CT pixels, masks, and trace coordinates.
Keep the file private and local. Read SOURCES.md before using the dataset.
"""
import argparse
import base64
import json
import math
import os
from pathlib import Path

import numpy as np

from check_paths import verify
from evaluate import D, TEST, cube, digest, samples
from refine import restore


def load_study():
    protocol = json.loads((D / "frozen.json").read_bytes())
    # Only check files in the public reproduction workflow. The original
    # researcher's preliminary notes and dev result bytes are not distributed.
    for name in ("evaluate.py", "section.py", "bridge.py", "refine.py",
                 "fetch.py", "subset.json", "dev-hash.json", "holdout-hash.json"):
        if digest(D / name) != protocol["sha"][name]:
            raise ValueError(f"Unexpected {name}. Follow the README in a clean LF checkout.")
    report = verify("holdout")
    agg = json.loads((D / "aggregate.json").read_bytes())["all"]
    if (TEST != protocol["holdout"] or report["windows"] != 554
            or report["masks"] != 15 or report["path_count"] != 3324):
        raise ValueError("The test split or record count changed")
    for k in protocol["methods"]:
        measured = report["equal_cube"]["all"]["methods"][k]
        for metric in ("mae", "on"):
            if not math.isclose(measured[metric], agg["mean"][k][metric],
                                abs_tol=1e-10, rel_tol=0):
                raise ValueError(f"Aggregate mismatch for {k} / {metric}")
        if report["methods"][k]["paths_with_other"] != agg["other"][k]:
            raise ValueError(f"Wrong-layer count mismatch for {k}")
    rows = json.loads((D / "holdout-metrics.json").read_bytes())["rows"]
    if (sum(r["review_any"] for r in rows) != 238 or report["clear_wrong_paths"] != 1
            or agg["other"]["restore"] != 5 or agg["other"]["brightness"] != 12):
        raise ValueError("Benchmark counts differ from the published study")
    return {r["key"]: r for r in rows}


def encode(a):
    return base64.b64encode(a.tobytes(order="C")).decode("ascii")


def windows(rows):
    for name in TEST:
        volume, labels = cube(name, "holdout")
        for case, y, cut in samples(labels, name):
            row = rows[case["key"]]
            z, x = case["z"], case["x"]
            section = volume[z].T if case["trans"] else volume[z]
            frame = section[:, x:x+len(y)]
            # Recover column flags, which are absent from holdout-metrics.json.
            proposal = restore(frame.astype(float), y[:12], y[-12:])
            np.testing.assert_array_equal(proposal.y, row["paths"]["restore"])
            if not math.isclose(float(proposal.review.mean()), row["review"], abs_tol=1e-12):
                raise ValueError("Different review flag rate")
            traces = np.hstack([y, *row["paths"].values()])
            lo, hi = float(traces.min()), float(traces.max())
            h = min(256, max(math.ceil(hi - lo) + 16, len(y) * 2 // 3))
            top = int(np.clip(math.floor((hi + lo - h) / 2), 0, 256 - h))
            pixels = frame[top:top+h].astype(float)
            low, high = np.percentile(pixels, [1, 99])
            gray = np.clip((pixels-low)*255/max(1e-9, high-low), 0, 255).astype("uint8")
            cells = cut[top:top+h]
            mask = (cells > 0).astype("uint8") + (cells == case["label"]).astype("uint8")
            yield dict(i=case["key"], cube=name, h=h, w=len(y), top=top,
                       flank=y.tolist(), paths=row["paths"], metrics=row["results"],
                       review=proposal.review.astype(int).tolist(),
                       pixels=encode(gray), mask=encode(mask))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .html file on a private local disk")
    args = parser.parse_args()
    dst = args.output.expanduser()
    if dst.suffix.lower() != ".html" or dst.exists() or dst.is_symlink():
        parser.error("Choose a new filename ending in .html. Existing files are never replaced.")
    if not dst.parent.is_dir():
        parser.error("Choose an existing private directory.")
    if not (D / "holdout-metrics.json").is_file():
        parser.error("Complete the README reproduction steps through reproduce.py first.")
    template = Path(__file__).with_name("study-view.html.in").read_text(encoding="utf-8")
    if template.count("__TABLE__") != 1:
        raise ValueError("Missing or invalid study-view.html.in")
    rows = load_study()
    data = list(windows(rows))
    if len(data) != 554 or set(rows) != {r["i"] for r in data}:
        raise ValueError("Missing or duplicate cases")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = template.replace("__TABLE__", raw)
    # O_EXCL also rejects a race if a new file appeared during computation.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(dst, flags, 0o600), "wb") as f:
        f.write(page.encode("utf-8"))
    print("Verified 554 windows and 3,324 traces. Keep the generated HTML private.")


if __name__ == "__main__":
    main()
