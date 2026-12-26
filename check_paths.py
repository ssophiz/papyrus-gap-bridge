"""Offline, independent review of stored traces. Python 3.10+ and NumPy.

Run python -B check_paths.py dev or python -B check_paths.py holdout.
No predictor imports, CT access, downloads or output files. Coordinates are
never printed. Missing records fail the check instead of being dropped.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN_SHA = "1336161cfe256384755b20ed3ceb3d6abac5463ac229a975c7638831bfd1a28e"
DEV_SHA = "53d109f883c7f9412abaf27be0ba0afe91da80db2a3587316838f63d32505f3d"
HOLDOUT_SHA = "2b66597a2b5d8e1b042dd06a40edcc2f6341c9f008365ce744a6c06dde5dc38c"
METHODS = ("line", "hermite", "brightness", "profile", "ridge", "restore")
SCORES = ("mae", "on", "other", "any_other", "clean")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON field")
    return obj


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, pin=None):
    data = (HERE / path).read_bytes()
    require(not pin or sha(data) == pin, "manifest digest mismatch")
    return json.loads(data, object_pairs_hook=unique_object)


def close(value, expected, why):
    require(type(value) in (int, float) and math.isfinite(value)
            and abs(value - expected) <= 1e-12, why)


def start(name):
    return tuple(map(int, name.split("_")))


def split():
    plan = read("subset.json", PLAN_SHA)
    dev, hold = plan["dev"], plan["holdout"]
    require((len(dev), len(hold), len(set(dev + hold))) == (5, 15, 20), "split")
    # Cube origins are voxel centers. In each coordinate use [start,start+256).
    # Adjacent cubes sharing a boundary do not share any voxel index.
    for left, right in itertools.combinations(dev + hold, 2):
        require(any(abs(a-b) >= 256 for a, b in zip(start(left), start(right))),
                "overlapping spatial regions")
    return plan


def mask(name, plan, manifest):
    key = name + "_mask.nrrd"
    data = (HERE / "data" / key).read_bytes()
    _, _, size, crc = plan["files"][key]
    require(len(data) == size and zlib.crc32(data) == crc and sha(data) == manifest[key],
            "mask digest mismatch")
    header, sep, body = data.partition(b"\n\n")
    require(sep and header.startswith(b"NRRD000"), "NRRD magic or separator")
    info = {}
    for line in header.decode("utf-8").splitlines()[1:]:
        if line.startswith("#") or ":=" in line:
            continue
        k, mark, v = line.partition(":")
        require(mark and k not in info, "invalid NRRD key")
        info[k] = v.strip()
    require(info["dimension"] == "3" and info["sizes"].split() == ["256"]*3
            and info["encoding"] == "gzip" and info["type"] == "uint16"
            and info["endian"] == "little", "NRRD representation")
    require(tuple(map(float, info["space origin"].strip("()").split(","))) == start(name)
            and info["space directions"].replace(" ", "") == "(1,0,0)(0,1,0)(0,0,1)"
            and info["space"] == "left-posterior-superior", "NRRD geometry")
    payload = gzip.decompress(body)
    require(len(payload) == 2 * 256**3, "wrong payload size")
    # The fastest NRRD axis maps to the last C-order dimension. Access a
    # native (axis0,axis1,axis2) voxel by raw[axis2,axis1,axis0].
    return np.frombuffer(payload, dtype="<u2").reshape(256, 256, 256)


def runs(column):
    """Map each nonzero label with exactly one connected run to its endpoints."""
    breaks = np.flatnonzero(column[1:] != column[:-1]) + 1
    bounds = [0, *breaks.tolist(), 256]
    spans = {}
    for lo, end in zip(bounds, bounds[1:]):
        label = int(column[lo])
        if label:
            spans[label] = None if label in spans else (lo, end-1)
    return {k: v for k, v in spans.items() if v is not None}


def sample_blocks(name, raw):
    for plane in range(24, 233, 52):
        # Each row in these arrays is one vertical scan through the window.
        sections = (raw[:, :, plane], raw[:, :, plane].T)
        maps = [[runs(col) for col in section] for section in sections]
        for gap in (28, 56):
            choices = []
            for trans, (pixels, columns) in enumerate(zip(sections, maps)):
                for mid in (48, 128, 208):
                    begin = mid-gap//2-12
                    cols = columns[begin:begin+gap+24]
                    present = set.intersection(*(set(c) for c in cols))
                    for label in present:
                        edges = [c[label] for c in cols]
                        if any(l < 5 or h > 250 for l, h in edges[:12]+edges[-12:]):
                            continue
                        centers = [(l+h)/2 for l, h in edges]
                        if abs(centers[11]-centers[-12]) > 2*(gap+1):
                            continue
                        key = f"{name}_{plane}_{trans}_{mid}_{gap}_{label}"
                        meta = dict(name=name, key=key, z=plane, trans=bool(trans),
                                    x=begin, span=gap, label=label)
                        choices.append((sha(key.encode()), meta, centers,
                                        pixels[begin+12:begin+12+gap]))
            choices.sort(key=lambda t: t[0])
            yield len(choices), choices[:5]


def measure(path, truth, pixels, label):
    require(type(path) is list and len(path) == len(pixels) == len(truth), "path size")
    require(all(type(v) in (float, int) and 0 <= v <= 255 for v in path), "path value")
    observed = [int(col[round(y)]) for col, y in zip(pixels, path)]
    hits = observed.count(label)
    wrong = len(path) - hits - observed.count(0)
    return dict(mae=math.fsum(abs(a-b) for a, b in zip(path, truth))/len(path),
                on=hits/len(path), other=wrong/len(path), any_other=wrong > 0,
                clean=hits == len(path))


def verify(group):
    require(group in ("dev", "holdout"), "invalid split")
    plan = split()
    doc = read(group + "-metrics.json")
    require(doc["group"] == group and set(doc["summary"]) == set(METHODS), "metric header")
    pin = DEV_SHA
    if group == "holdout":
        lock = read("frozen.json")
        require(all(lock[g] == plan[g] for g in ("dev", "holdout"))
                and tuple(lock["methods"]) == METHODS, "frozen protocol mismatch")
        pin = HOLDOUT_SHA
        require(pin == lock["sha"]["holdout-hash.json"], "changed manifest")
    hashes = read(group + "-hash.json", pin)
    require(set(hashes) == {n+"_"+t+".nrrd" for n in plan[group] for t in ("volume", "mask")},
            "unexpected cohort in manifest")
    entries = iter(doc["rows"])
    count = Counter()
    sites = Counter()
    measured = {m: [] for m in METHODS}
    groups = ("all", "28", "56")
    by_cube = {g: {m: [] for m in METHODS} for g in groups}
    gap_sizes = []
    selected = available = columns = flagged = flagged_rows = clear_wrong = 0
    for name in plan[group]:
        raw = mask(name, plan, hashes)
        before = selected
        for total, cases in sample_blocks(name, raw):
            available += total
            for _, meta, centers, pixels in cases:
                row = next(entries, None)
                require(row is not None and all(row[k] == v and type(row[k]) is type(v)
                                               for k, v in meta.items()), "sample order or identity")
                require(set(row["paths"]) == set(row["results"]) == set(METHODS), "method list")
                gap = meta["span"]
                n = round(row["review"]*gap)
                close(row["review"], n/gap, "invalid review fraction")
                require(0 <= n <= gap and row["review_any"] is (n > 0), "review flag")
                selected += 1
                gap_sizes.append(gap)
                columns += gap
                flagged += n
                flagged_rows += int(n > 0)
                count[(gap, int(meta["trans"]))] += 1
                sites[(name, meta["z"], meta["trans"], meta["x"]+gap//2, meta["label"])] += 1
                for method in METHODS:
                    path = row["paths"][method]
                    if method == "line":
                        for i, v in enumerate(path, 1):
                            close(v, centers[11] + (centers[-12]-centers[11])*i/(gap+1),
                                  "linear control geometry")
                    scores = measure(path, centers[12:-12], pixels, meta["label"])
                    stored = row["results"][method]
                    require(set(stored) == set(SCORES), "wrong metrics")
                    for k, v in scores.items():
                        if type(v) is bool:
                            require(stored[k] is v, "case classification")
                        else:
                            close(stored[k], v, "case error")
                    measured[method].append(scores)
                    if method == "restore" and not n:
                        clear_wrong += int(scores["any_other"])
        for g in groups:
            indexes = [i for i in range(before, selected)
                       if g == "all" or g == str(gap_sizes[i])]
            if not indexes:
                continue
            for m in METHODS:
                by_cube[g][m].append({
                    k: math.fsum(measured[m][i][k] for i in indexes)/len(indexes) for k in SCORES})
    require(selected > 0 and selected == len(doc["rows"]), "missing or extra windows")
    output = {}
    for m, scores in measured.items():
        result = {k: math.fsum(s[k] for s in scores)/selected for k in SCORES}
        require(set(doc["summary"][m]) == set(SCORES), "summary fields")
        for k, v in result.items():
            close(doc["summary"][m][k], v, "summary disagreement")
        output[m] = dict(**result, paths_with_other=sum(s["any_other"] for s in scores))
    macro = {}
    for g in groups:
        k_cubes = len(by_cube[g]["restore"])
        averages = {m: {k: math.fsum(r[k] for r in by_cube[g][m])/k_cubes
                        for k in SCORES} for m in METHODS} if k_cubes else {}
        macro[g] = dict(cubes=k_cubes, missing=len(plan[group])-k_cubes,
                        windows=selected if g == "all" else gap_sizes.count(int(g)),
                        methods=averages)
    # The exported paths do not carry per-column flags. Review coverage below
    # checks stored flag counts, not the model's underlying confidence rule.
    return dict(group=group, spatial_cross_pairs=len(plan["dev"])*len(plan["holdout"]),
                masks=len(plan[group]), equal_cube=macro, eligible_windows=available,
                windows=selected, sites=len(sites), path_count=selected*len(METHODS),
                sample_counts={f"gap{k[0]}_transpose{k[1]}": v for k, v in sorted(count.items())},
                columns=columns, unflagged_columns=columns-flagged,
                unflagged_windows=selected-flagged_rows, clear_wrong_paths=clear_wrong,
                unflagged_fraction=(selected-flagged_rows)/selected, methods=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=("dev", "holdout", "both"), default="dev")
    group = parser.parse_args().group
    for split_name in (("dev", "holdout") if group == "both" else [group]):
        print(json.dumps(verify(split_name), sort_keys=True))
