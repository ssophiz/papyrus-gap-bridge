/* Papyrus Gap Bridge · dependency-free half-pixel trace for precomputed costs.
 * Coordinates returned here include the row offset, never the anchor columns.
 * Use pin.prepare to exclude scans without contrast before exporting the costs.
 */
(function (root) {
  "use strict";
  const count = 9;
  const bend = new Float64Array(count * count);
  const drag = new Float64Array(count);
  const clamp = v => Math.min(2, Math.max(-2, v));
  for (let s = 0; s < count; ++s) {
    drag[s] = 0.035 * ((s - 4) * 0.5) ** 2;
    for (let p = 0; p < count; ++p)
      bend[s * count + p] = 0.34 * ((s - p) * 0.5) ** 2;
  }

  function pinPath(data, j, y) {
    const {cost, offset, ends, slope} = data;
    if (!Array.isArray(cost) || !cost.length || !cost[0]?.length ||
        !Number.isFinite(offset) || ends?.length !== 2 || slope?.length !== 2 ||
        !Number.isFinite(slope[0]) || !Number.isFinite(slope[1]))
      throw new TypeError("Invalid trace data");
    const n = cost.length, h = cost[0].length, [a, b] = ends;
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b < 0 ||
        a >= h || b >= h || Math.abs(a - b) > 4 * (n + 1))
      throw new RangeError("Unreachable endpoints");
    if (data.std != null && data.std < 1e-9)
      throw new RangeError("No contrast. Trace manually.");
    let mark = -1;
    if (j != null) {
      if (!Number.isInteger(j) || j < 0 || j >= n || !Number.isFinite(y))
        throw new RangeError("A mark must be inside the gap");
      mark = Math.round((y - offset) * 2);
      const lo = Math.max(0, a - 4 * (j + 1), b - 4 * (n - j));
      const hi = Math.min(h - 1, a + 4 * (j + 1), b + 4 * (n - j));
      if (y < offset + lo / 2 || y > offset + hi / 2 ||
          Math.abs(offset + mark / 2 - y) > 1e-8)
        throw new RangeError("Mark is off grid or unreachable");
    }
    const width = h * count;
    let prev = new Float64Array(width), next = new Float64Array(width);
    const parent = new Uint8Array((n + 1) * width);
    prev.fill(Infinity);
    for (let p = 0; p < count; ++p)
      prev[a * count + p] = 0.34 * (0.5 * (p - 4) - clamp(slope[0])) ** 2;

    // Each move changes the row by -4..4 half-pixels. A forced row does not
    // fix its incoming slope, so both sides of the mark contribute to the fit.
    for (let x = 0; x <= n; ++x) {
      if (x < n && cost[x]?.length !== h) throw new TypeError("Ragged costs");
      next.fill(Infinity);
      const forced = x === n ? b : x === j ? mark : -1;
      const lo = forced >= 0 ? forced : Math.max(0, a - 4*(x+1), b - 4*(n-x));
      const hi = forced >= 0 ? forced : Math.min(h-1, a + 4*(x+1), b + 4*(n-x));
      for (let row = lo; row <= hi; ++row) {
        const unary = forced >= 0 ? 0 : cost[x][row];
        if (unary === Infinity) continue;
        if (!Number.isFinite(unary)) throw new TypeError("Invalid unary cost");
        for (let s = 0; s < count; ++s) {
          const source = row - s + 4;
          if (source < 0 || source >= h) continue;
          let best = Infinity, winner = 0;
          for (let p = 0; p < count; ++p) {
            const candidate = prev[source * count + p] + bend[s * count + p];
            // Strict updates preserve NumPy argmin's first-minimum rule.
            if (candidate < best) { best = candidate; winner = p; }
          }
          const target = row * count + s;
          parent[x * width + target] = winner;
          next[target] = best + unary + drag[s];
        }
      }
      [prev, next] = [next, prev];
    }

    let best = Infinity, s = -1;
    for (let p = 0; p < count; ++p) {
      const value = prev[b * count + p] + 0.34 * (0.5*(p-4) - clamp(slope[1])) ** 2;
      if (value < best) { best = value; s = p; }
    }
    if (s < 0 || !Number.isFinite(best)) throw new RangeError("No feasible path");
    const path = new Array(n);
    let row = b;
    for (let x = n; x >= 0; --x) {
      const p = parent[x * width + row * count + s];
      row -= s - 4;
      s = p;
      if (x > 0) path[x - 1] = offset + 0.5 * row;
    }
    if (row !== a || (j != null && path[j] !== offset + 0.5 * mark))
      throw new Error("Invalid traceback");
    return path;
  }

  root.pinPath = pinPath;
  if (typeof module === "object" && module.exports) {
    module.exports = pinPath;
    module.exports.pinPath = pinPath;
    // Running this file directly is a local parity-test adapter over stdin.
    if (typeof require === "function" && require.main === module) {
      const jobs = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
      const out = jobs.map(({data, points}) => points.map(([x, row]) => {
        try { return pinPath(data, x, row); }
        catch (error) { return {error: error.name}; }
      }));
      process.stdout.write(JSON.stringify(out));
    }
  }
})(globalThis);
