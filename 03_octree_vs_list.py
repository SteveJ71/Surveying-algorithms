"""
Octree vs Plain List — 3D Box Search
======================================
The simplest possible demo of why a spatial data structure matters.

Two ways to store the same 3D points:
  1. Plain list  — just append, search by scanning every point
  2. Octree      — tree that subdivides space, search by pruning whole regions

Same points, same queries, same answers. Different time.
"""

import random
import time


# ---------------------------------------------------------------------------
# Octree
# ---------------------------------------------------------------------------

class OctreeNode:
    MAX_POINTS = 32   # split a leaf once it holds more than this many points

    def __init__(self, bounds, depth=0):
        self.bounds   = bounds   # (xmin, ymin, zmin, xmax, ymax, zmax)
        self.points   = []       # only populated in leaf nodes
        self.children = None     # None = leaf; list of 8 = internal node
        self._depth   = depth

    def insert(self, pt):
        if self.children is not None:
            self._child_for(pt).insert(pt)
            return
        self.points.append(pt)
        if len(self.points) > self.MAX_POINTS and self._depth < 12:
            self._split()

    def _split(self):
        x0, y0, z0, x1, y1, z1 = self.bounds
        mx, my, mz = (x0+x1)/2, (y0+y1)/2, (z0+z1)/2
        self.children = [
            OctreeNode((ax, ay, az, bx, by, bz), self._depth + 1)
            for ax, bx in [(x0, mx), (mx, x1)]
            for ay, by in [(y0, my), (my, y1)]
            for az, bz in [(z0, mz), (mz, z1)]
        ]
        for pt in self.points:
            self._child_for(pt).insert(pt)
        self.points = []   # internal nodes store no points of their own

    def _child_for(self, pt):
        x0, y0, z0, x1, y1, z1 = self.bounds
        xi = 1 if pt[0] >= (x0+x1)/2 else 0
        yi = 1 if pt[1] >= (y0+y1)/2 else 0
        zi = 1 if pt[2] >= (z0+z1)/2 else 0
        return self.children[xi*4 + yi*2 + zi]

    def search(self, q):
        """Return all points inside query box q = (xmin,ymin,zmin,xmax,ymax,zmax)."""
        x0, y0, z0, x1, y1, z1 = self.bounds
        qx0, qy0, qz0, qx1, qy1, qz1 = q

        # If this node's cube doesn't overlap the query box at all, stop here.
        # This is the pruning step — whole subtrees are skipped.
        if x1 < qx0 or x0 > qx1 or y1 < qy0 or y0 > qy1 or z1 < qz0 or z0 > qz1:
            return []

        if self.children is None:
            # Leaf: check each stored point individually
            return [pt for pt in self.points
                    if qx0 <= pt[0] <= qx1
                    and qy0 <= pt[1] <= qy1
                    and qz0 <= pt[2] <= qz1]

        # Internal node: collect from all children that overlap
        result = []
        for child in self.children:
            result.extend(child.search(q))
        return result


def build_octree(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    root = OctreeNode((min(xs)-1, min(ys)-1, min(zs)-1,
                       max(xs)+1, max(ys)+1, max(zs)+1))
    for pt in points:
        root.insert(pt)
    return root


# ---------------------------------------------------------------------------
# Plain list
# ---------------------------------------------------------------------------

def list_search(points, q):
    """Scan every point. O(n) — no way to skip anything."""
    qx0, qy0, qz0, qx1, qy1, qz1 = q
    return [pt for pt in points
            if qx0 <= pt[0] <= qx1
            and qy0 <= pt[1] <= qy1
            and qz0 <= pt[2] <= qz1]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def benchmark(n_points, n_queries, query_fraction=0.05, seed=42):
    """
    The scene is 1000 x 1000 x 100 m.  query_fraction=0.05 produces query boxes
    of 50 x 50 x 5 m — small relative to the scene, so most octree branches
    are pruned and each query returns only a handful of points.
    """
    rng = random.Random(seed)

    # Random points scattered in a 1000 x 1000 x 100 m volume
    points = [
        (rng.uniform(0, 1000), rng.uniform(0, 1000), rng.uniform(0, 100))
        for _ in range(n_points)
    ]

    # Random query boxes (each covers query_fraction of each axis)
    qw = 1000 * query_fraction
    qh = 100  * query_fraction
    queries = [
        (x, y, z, x + qw, y + qw, z + qh)
        for x in [rng.uniform(0, 1000 - qw) for _ in range(n_queries)]
        for y, z in [(rng.uniform(0, 1000 - qw), rng.uniform(0, 100 - qh))]
    ]
    queries = queries[:n_queries]   # flatten list-of-lists artefact

    # --- Build octree ---
    t0 = time.perf_counter()
    tree = build_octree(points)
    t_build = time.perf_counter() - t0

    # --- List: search all queries ---
    t0 = time.perf_counter()
    list_results = [list_search(points, q) for q in queries]
    t_list = time.perf_counter() - t0

    # --- Octree: search all queries ---
    t0 = time.perf_counter()
    tree_results = [tree.search(q) for q in queries]
    t_octree = time.perf_counter() - t0

    # Verify both methods agree
    for i, (lr, tr) in enumerate(zip(list_results, tree_results)):
        if set(map(tuple, lr)) != set(map(tuple, tr)):
            print(f"  WARNING: query {i} disagrees — list={len(lr)} octree={len(tr)}")

    avg_hits = sum(len(r) for r in list_results) / n_queries

    return t_list, t_build, t_octree, avg_hits


if __name__ == "__main__":
    N_QUERIES = 500

    print("Octree vs Plain List — 3D Box Search")
    print(f"Each run: {N_QUERIES} random box queries against the same point cloud\n")

    print(f"{'Points':>10}  {'List search':>13}  {'Build octree':>14}  "
          f"{'Octree search':>15}  {'Speedup':>9}  {'Avg hits':>9}")
    print("-" * 80)

    for n in [1_000, 5_000, 10_000, 50_000, 100_000, 300_000]:
        t_list, t_build, t_octree, avg_hits = benchmark(n, N_QUERIES)
        speedup = t_list / t_octree
        print(
            f"{n:>10,}  {t_list:>9.4f} s  "
            f"{t_build:>10.4f} s  "
            f"{t_octree:>11.4f} s  "
            f"{speedup:>8.1f}x  "
            f"{avg_hits:>9.1f}"
        )

    print()
    print("List search:   O(n)       — always scans every point")
    print("Octree search: O(log n+k) — skips whole regions of space")
    print("Build cost is paid once; every subsequent query benefits.")
