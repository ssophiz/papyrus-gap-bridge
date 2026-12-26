"""Private numeric fixtures for following one layer through a 56-column gap.

Columns 0..11 and 68..79 have known positions. The scan spans the whole
region. Labels and neighboring curves are evaluation data, never channels of
the scan. These synthetic profiles do not estimate a real scanner's physics.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


KINDS = ("smooth", "bend", "occluded", "crowded", "flat")


def generate(seed: int, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a unit-scaled scan, tracked center, and other centers top to bottom."""
    if kind not in KINDS:
        raise ValueError(f"unknown fixture {kind!r}")
    rng = np.random.default_rng(seed)
    u = rng.uniform
    x = np.arange(80, dtype=float)
    row = np.arange(112, dtype=float)[:, None]
    shape = (112, 80)

    def field(scale):
        z = gaussian_filter1d(rng.normal(size=80), scale, mode="reflect")
        return (z - z.mean()) / max(z.std(), 1e-9)

    def texture(scales):
        z = gaussian_filter(rng.normal(size=shape), scales, mode="reflect")
        return (z - z.mean()) / max(z.std(), 1e-9)

    # A common fold plus a long-wavelength tilt. Smooth paths still have
    # subpixel corrugation. Bound slope by rescaling, never clipping points.
    y = u(-0.36, 0.36) * (x - 39.5)
    y += u(1.8, 5.0) * field(u(9, 15)) + u(.12, .48) * field(u(2.5, 5.0))
    if kind in ("bend", "flat") or (kind != "smooth" and rng.random() < .45):
        dx = (x - u(22, 58)) / u(7, 14)
        y += rng.choice([-1., 1.]) * u(11, 22) * np.exp(-.5 * dx**2)
    y -= .5 * (y.max() + y.min())
    y *= min(1., 1.48 / max(abs(np.diff(y)).max(), 1e-9),
             16. / max(abs(y).max(), 1e-9))
    y += u(45., 66.)

    # Positive gaps integrate outward. Each side compresses independently
    # under a fold, preserving ordering even near a very close distractor.
    crowded = kind == "crowded"
    depth = 3 if crowded else 2
    sides = []
    for sign in (-1, 1):
        layers = []
        edge = y
        available = y - 2. if sign < 0 else 109. - y
        gaps = []
        for j in range(depth):
            pitch = u(4.9, 7.6) if crowded else u(8.5, 14.0)
            gap = pitch * (1. + .16 * np.tanh(field(u(6, 13))))
            if j == 0:
                width = u(6, 14)
                pinch = np.exp(-.5*((x-u(19, 61))/width)**2)
                gap -= (gap - (3.4 if crowded else u(5, 8))) * pinch
            gaps.append(gap)
        scale = np.minimum(1., available / np.sum(gaps, axis=0))
        for gap in gaps:
            edge = edge + sign * gap * scale
            layers.append(edge)
        sides.append(layers)
    other = np.stack(sides[0][::-1] + sides[1])
    if kind == "flat":
        # The constant value carries no information about the hidden curve.
        return np.full(shape, .5, dtype=np.float32), y, other

    base = u(.3, .6)
    sign = rng.choice([-1., 1.])
    scan = .042 * texture((13., 17.)) + .013 * texture((1.3, 4.5))
    center = u(32, 47)
    half = u(6, 14)
    blocked = .5 * (np.tanh((x-center+half)/1.5) -
                    np.tanh((x-center-half)/1.5))
    # Similar shells receive different striations, widths, and densities.
    # Broad Gaussian plus paired thin edges and a weaker internal seam.
    for j, line in enumerate([y, *other]):
        thickness = u(.85, 1.45) * (1. + .17 * np.tanh(field(6.)))
        z = (row - line) / thickness
        density = u(.22, .36) * np.clip(1. + .16*field(5.) + .05*field(1.), .48, 1.6)
        if j == 0 and kind == "occluded":
            density *= 1. - u(.97, 1.) * blocked
        profile = .69 * np.exp(-.5 * (z/1.02)**2)
        for s in (-1., 1.):
            fiber = 1. + .21*field(1.8)
            profile += .38 * fiber * np.exp(-.5 * ((z-s*.90)/.27)**2)
        profile -= .16 * np.exp(-.5 * ((z-.16*field(4.))/.25)**2)
        profile *= np.clip(1. + .14 * texture((.55, 2.)), .44, 1.6)
        scan += density * profile
    if kind == "occluded":
        scan += .040 * texture((2., 3.5)) * blocked
    scan = gaussian_filter(scan, (u(.48, .86), u(.35, .72)))
    scan += rng.normal(0., u(.012, .032), shape)
    return np.clip(base + sign*scan, 0., 1.).astype(np.float32), y, other


if __name__ == "__main__":
    for case in KINDS:
        min_gap = np.inf
        max_slope = 0.
        for seed in range(100, 130):
            image, y, others = generate(seed, case)
            assert image.shape == (112, 80) and image.dtype == np.float32
            assert 0 <= image.min() <= image.max() <= 1
            assert (np.ptp(image) == 0) == (case == "flat")
            assert y.shape == (80,) and y.dtype == np.float64
            assert 16 <= y.min() <= y.max() <= 95
            assert others.shape == (6 if case == "crowded" else 4, 80)
            assert others.dtype == np.float64
            assert 0 <= others.min() <= others.max() < 112
            curves = np.insert(others, len(others)//2, y, axis=0)
            min_gap = min(min_gap, float(np.diff(curves, axis=0).min()))
            max_slope = max(max_slope, float(abs(np.diff(y)).max()))
            assert min_gap > 0 and max_slope < 1.6
            repeat = generate(seed, case)
            for got, copy in zip((image, y, others), repeat):
                np.testing.assert_array_equal(got, copy)
        print(case, "30 seeds OK, min gap %.3f max slope %.3f" % (min_gap, max_slope))
