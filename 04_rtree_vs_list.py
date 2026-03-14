"""
R-Tree vs Plain List — 2D Rectangle Search
============================================
The simplest possible demo of why an R-tree matters for spatial rectangle data.

The problem
-----------
A cadastral database holds thousands of lots. Each lot is represented here as
a rectangle for simplicity, but real lots are irregular polygons — this does
not change the demo. An R-tree always wraps each geometry in a rectangular
minimum bounding box (MBR) for the tree itself. The search logic is identical;
the only difference with real polygons is that the R-tree may return a few
false positives (the MBR overlaps but the actual polygon boundary doesn't).
Passing predicate="intersects" to shapely's STRtree.query() handles this
automatically with an exact geometry check after the fast MBR pre-filter.

Given a query window — say, a 100 m notification buffer around a development
application site — find every lot whose boundary overlaps it.

Two ways to store the same lots:
  1. Plain list  — append rectangles, search by checking every one
  2. R-tree      — tree that groups rectangles by proximity, search by pruning

Same lots, same queries, same answers. Different time.

Why not a KD-tree?
------------------
A KD-tree partitions *points*. A cadastral lot is a *rectangle*. Two lots
whose centroids are far apart might still overlap a query window; a large rural
lot whose centroid is distant may still extend into a notification buffer.
An R-tree indexes rectangles directly — each node stores the minimum bounding
rectangle (MBR) of all rectangles beneath it, enabling fast pruning.

Requirements
------------
    pip install shapely

Usage
-----
    python 04_rtree_vs_list.py
"""

import random
import time

try:
    from shapely.geometry import box as make_box
    from shapely.strtree import STRtree
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False
    print("shapely not found — install with: pip install shapely")
    print("Only the plain-list results will be shown.\n")


# ---------------------------------------------------------------------------
# Plain list
# ---------------------------------------------------------------------------

def list_search(rects, query):
    """
    Scan every rectangle and apply the overlap test. O(n).

    Two rectangles overlap if neither is entirely outside the other —
    four comparisons per rectangle, but we check every single one.
    """
    qx0, qy0, qx1, qy1 = query
    return [
        i for i, (x0, y0, x1, y1) in enumerate(rects)
        if x1 >= qx0 and x0 <= qx1 and y1 >= qy0 and y0 <= qy1
    ]


# ---------------------------------------------------------------------------
# R-tree (via shapely STRtree)
# ---------------------------------------------------------------------------

def build_rtree(rects):
    """
    Build an STRtree (Sort-Tile-Recursive R-tree) from the rectangles.

    STRtree sorts rectangles into tiles, producing near-optimal node fill.
    Build cost: O(n log n).
    Each internal node stores the MBR of all rectangles beneath it —
    a query that doesn't overlap a node's MBR skips the entire subtree.
    """
    geoms = [make_box(x0, y0, x1, y1) for x0, y0, x1, y1 in rects]
    return STRtree(geoms), geoms


def rtree_search(tree, geoms, query):
    """Query the R-tree for rectangles overlapping the window. O(log n + k)."""
    qx0, qy0, qx1, qy1 = query
    return list(tree.query(make_box(qx0, qy0, qx1, qy1), predicate="intersects"))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def benchmark(n_lots, n_queries, buffer_m=100, seed=42):
    """
    Generate n_lots synthetic cadastral lots and run n_queries notification
    buffer searches against them.

    Each query picks a random lot, expands it by buffer_m metres, then finds
    every lot whose boundary overlaps that expanded window — a standard
    development application neighbour notification.
    """
    rng = random.Random(seed)

    # Lots scattered in a 200 km x 200 km region (MGA2020-ish coordinates)
    # Mix of small urban lots (~20 x 40 m) and larger rural lots (~200 x 500 m)
    # Note: lots are placed independently with random centres — they will overlap
    # each other and leave gaps, unlike a real cadastral fabric where lots abut
    # along common boundary lines.  This doesn't affect the benchmark; search
    # performance depends only on n and the tree structure, not lot topology.
    rects = []
    for _ in range(n_lots):
        cx = rng.uniform(300_000, 500_000)
        cy = rng.uniform(6_100_000, 6_300_000)
        if rng.random() < 0.7:          # urban
            w, h = rng.uniform(10, 40), rng.uniform(20, 60)
        else:                           # rural
            w, h = rng.uniform(100, 800), rng.uniform(200, 1500)
        rects.append((cx - w/2, cy - h/2, cx + w/2, cy + h/2))

    # Queries: pick a random lot, expand by buffer_m
    sample = rng.choices(rects, k=n_queries)
    queries = [(x0 - buffer_m, y0 - buffer_m, x1 + buffer_m, y1 + buffer_m)
               for x0, y0, x1, y1 in sample]

    # --- List ---
    t0 = time.perf_counter()
    list_results = [list_search(rects, q) for q in queries]
    t_list = time.perf_counter() - t0

    if not HAS_SHAPELY:
        avg_hits = sum(len(r) for r in list_results) / n_queries
        return t_list, None, None, avg_hits

    # --- R-tree: build ---
    t0 = time.perf_counter()
    tree, geoms = build_rtree(rects)
    t_build = time.perf_counter() - t0

    # --- R-tree: search ---
    t0 = time.perf_counter()
    rtree_results = [rtree_search(tree, geoms, q) for q in queries]
    t_rtree = time.perf_counter() - t0

    # Verify both methods agree on the first query
    if set(list_results[0]) != set(rtree_results[0]):
        print(f"  WARNING: disagreement — list={len(list_results[0])} rtree={len(rtree_results[0])}")

    avg_hits = sum(len(r) for r in list_results) / n_queries
    return t_list, t_build, t_rtree, avg_hits


if __name__ == "__main__":
    N_QUERIES = 500
    BUFFER_M  = 100

    print("R-Tree vs Plain List — Cadastral Parcel Window Search")
    print(f"Query: find all lots within {BUFFER_M} m of a DA site ({N_QUERIES} queries per run)\n")

    print(f"{'Lots':>10}  {'List search':>13}  {'Build R-tree':>14}  "
          f"{'R-tree search':>15}  {'Speedup':>9}  {'Avg hits':>9}")
    print("-" * 80)

    for n in [500, 1_000, 5_000, 10_000, 50_000, 100_000, 200_000]:
        t_list, t_build, t_rtree, avg_hits = benchmark(n, N_QUERIES, BUFFER_M)
        if t_rtree is not None:
            speedup_str = f"{t_list / t_rtree:>8.1f}x"
            rtree_str   = f"{t_rtree:>11.4f} s"
            build_str   = f"{t_build:>10.4f} s"
        else:
            speedup_str = rtree_str = build_str = f"{'(no shapely)':>13}"
        print(
            f"{n:>10,}  {t_list:>9.4f} s  "
            f"{build_str}  {rtree_str}  "
            f"{speedup_str}  {avg_hits:>9.1f}"
        )

    print()
    print("List search:    O(n)        — checks every lot regardless of location")
    print("R-tree search:  O(log n+k)  — skips whole regions via MBR pruning")
    print("R-tree indexes rectangles directly, not just centroids.")
    print("Build cost is paid once; every subsequent query benefits.")
