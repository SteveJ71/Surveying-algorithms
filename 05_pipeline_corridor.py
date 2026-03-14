"""
Pipeline Corridor — Affected Lot Search
=========================================
A proposed pipeline runs 20 km across a dense urban area. The corridor is
10 m wide (5 m each side of the centreline). Which lots does it intersect?

This is a classic spatial query: one long thin polygon tested against
thousands of rectangular lots.

Two approaches:
  1. Naive  — test every lot against the corridor geometry one by one
  2. R-tree — index the lots first, then query with the corridor shape

Requirements:  pip install shapely
"""

import random
import time

from shapely.geometry import LineString
from shapely.geometry import box as make_box
from shapely.strtree import STRtree


def make_corridor():
    """
    20 km pipeline built from ~1 km segments that zig-zag north/south but
    generally head east. Buffered 5 m each side to give a 10 m wide corridor.

    The irregular shape matters: the corridor's bounding box covers a large
    area, so the R-tree must do real work filtering candidates down to only
    the lots the corridor actually crosses.
    """
    rng = random.Random(99)
    x, y = 0, 0
    points = [(x, y)]
    while x < 20_000:
        x += rng.uniform(800, 1_200)    # roughly 1 km east per segment
        y += rng.uniform(-300, 300)     # zig-zag north/south
        points.append((x, y))
    return LineString(points).buffer(5)


def generate_lots(n, seed=42):
    """
    Scatter n lots randomly across a 20 km x 4 km band centred on the
    pipeline. Mix of urban (~20 x 40 m) and rural (~200 x 600 m) lots.

    Lots are placed independently — they won't share boundary lines like a
    real cadastral fabric, but that doesn't affect the search comparison.
    """
    rng = random.Random(seed)
    lots = []
    for _ in range(n):
        cx = rng.uniform(0, 20_000)
        cy = rng.uniform(-2_000, 2_000)
        if rng.random() < 0.7:                          # urban
            w, h = rng.uniform(10, 40), rng.uniform(20, 60)
        else:                                            # rural
            w, h = rng.uniform(100, 500), rng.uniform(200, 800)
        lots.append(make_box(cx - w/2, cy - h/2, cx + w/2, cy + h/2))
    return lots


# ---------------------------------------------------------------------------
# Approach 1 — Naive
# ---------------------------------------------------------------------------

def naive_search(lots, corridor):
    """
    Test every lot against the corridor. O(n).
    No way to skip any lot — every geometry must be checked.
    """
    return [i for i, lot in enumerate(lots) if corridor.intersects(lot)]


# ---------------------------------------------------------------------------
# Approach 2 — R-tree
# ---------------------------------------------------------------------------

def rtree_search(lots, corridor):
    """
    Build an R-tree over the lots, then query with the corridor. O(log n + k).

    The R-tree uses the corridor's bounding box to skip whole subtrees.
    For a long thin diagonal corridor that bounding box is large, so the
    R-tree still visits more nodes than a compact query would — but it
    eliminates far more than a naive scan does.
    predicate='intersects' runs the exact geometry check on surviving
    candidates, so results are identical to the naive approach.
    """
    tree = STRtree(lots)
    return tree, list(tree.query(corridor, predicate="intersects"))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def benchmark(n_lots):
    corridor = make_corridor()
    lots     = generate_lots(n_lots)

    # Naive
    t0      = time.perf_counter()
    naive   = naive_search(lots, corridor)
    t_naive = time.perf_counter() - t0

    # R-tree: build
    t0      = time.perf_counter()
    tree    = STRtree(lots)
    t_build = time.perf_counter() - t0

    # R-tree: query
    t0      = time.perf_counter()
    rtree   = list(tree.query(corridor, predicate="intersects"))
    t_rtree = time.perf_counter() - t0

    assert set(naive) == set(rtree), "Results differ — bug in search logic"

    return t_naive, t_build, t_rtree, len(naive)


if __name__ == "__main__":
    print("Pipeline Corridor — Find All Intersecting Lots")
    print("Corridor: 20 km long, 10 m wide, slight diagonal\n")

    print(f"{'Lots':>10}  {'Naive':>11}  {'Build R-tree':>14}  "
          f"{'R-tree query':>14}  {'Speedup':>9}  {'Affected Lots':>13}")
    print("-" * 75)

    for n in [1_000, 5_000, 10_000, 50_000, 100_000, 200_000]:
        t_naive, t_build, t_rtree, affected = benchmark(n)
        print(
            f"{n:>10,}  {t_naive:>8.4f} s  "
            f"{t_build:>10.4f} s  "
            f"{t_rtree:>10.4f} s  "
            f"{t_naive / t_rtree:>8.1f}x  "
            f"{affected:>9,}"
        )

    print()
    print("Naive:   tests every lot — cost grows linearly with database size")
    print("R-tree:  skips lots outside the corridor region entirely")
    print("Build cost is paid once; if the corridor alignment is adjusted")
    print("and re-queried the index does not need to be rebuilt.")
