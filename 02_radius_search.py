"""
Radius Search: O(n) single query vs O(n²) batch — and how a k-d tree helps
============================================================================

A common surveying task: find all points within a given distance of a query point.

Real-world applications
-----------------------
- Find all survey marks within 500 m of a proposed control point
- Detect clusters of close / duplicate observations
- Find vertices within tolerance of a boundary (snap-tolerance check)
- Identify all LiDAR returns within a radius for ground classification

Two scenarios are benchmarked
------------------------------
Scenario A — Single query:
    "Given one query point, find all dataset points within radius r."
    Naive: O(n)  — you must check every point at least once.
    k-d tree: O(log n + k)  — where k is the number of results returned.
    For a single query the naive approach is already O(n), so the k-d tree
    advantage is most visible when k << n (sparse results).

Scenario B — Batch query (every point queries its own neighbourhood):
    "For each of n points, find all other points within radius r."
    Naive: O(n²)  — n queries each costing O(n).
    k-d tree: O(n log n + k_total)  — where k_total is the total pairs found.
    This is where the scaling difference becomes dramatic.

Requirements
------------
    pip install scipy matplotlib
"""

import math
import random
import time

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Note: matplotlib not found — skipping plot. pip install matplotlib\n")

try:
    from scipy.spatial import KDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Note: scipy not found — k-d tree comparison unavailable. pip install scipy\n")


SEARCH_RADIUS_M = 2_000   # 2 km — realistic "find nearby marks" distance


# ---------------------------------------------------------------------------
# Point generation
# ---------------------------------------------------------------------------

def random_survey_points(n, seed=42):
    """Random (easting, northing) pairs — MGA2020 Zone 55, roughly central NSW."""
    rng = random.Random(seed)
    return [
        (rng.uniform(300_000, 500_000), rng.uniform(6_100_000, 6_300_000))
        for _ in range(n)
    ]


# ---------------------------------------------------------------------------
# Scenario A — Single query
# ---------------------------------------------------------------------------

def single_query_naive(points, query, radius):
    """
    Scan every point and return those within radius of query.
    Time complexity: O(n)
    """
    qx, qy = query
    result = []
    for i, (x, y) in enumerate(points):
        dx, dy = qx - x, qy - y
        if math.sqrt(dx * dx + dy * dy) <= radius:
            result.append(i)
    return result


def single_query_kdtree(tree, query, radius):
    """
    Query a pre-built k-d tree for all points within radius of query.
    Time complexity: O(log n + k)  where k = number of results
    """
    return tree.query_ball_point(query, radius)


# ---------------------------------------------------------------------------
# Scenario B — Batch query (every point queries its neighbourhood)
# ---------------------------------------------------------------------------

def batch_query_naive(points, radius):
    """
    For each point, find all other points within radius.
    Time complexity: O(n²)
    """
    n = len(points)
    results = [[] for _ in range(n)]
    for i in range(n):
        xi, yi = points[i]
        for j in range(n):
            if i == j:
                continue
            dx = xi - points[j][0]
            dy = yi - points[j][1]
            if math.sqrt(dx * dx + dy * dy) <= radius:
                results[i].append(j)
    return results


def batch_query_kdtree(tree, points, radius):
    """
    Use query_ball_tree to find all pairs within radius in one call.
    Time complexity: O(n log n + k_total)
    """
    return tree.query_ball_point(points, radius)


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------

def time_it(func, *args):
    start = time.perf_counter()
    result = func(*args)
    elapsed = time.perf_counter() - start
    return result, elapsed


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def benchmark_single_query():
    """Scenario A: one query point against a growing dataset."""
    sizes = [1_000, 5_000, 10_000, 50_000, 100_000, 500_000]
    if not HAS_SCIPY:
        sizes = [s for s in sizes if s <= 100_000]

    naive_times  = {}
    kdtree_times = {}

    print("\n--- Scenario A: Single radius query ---")
    print(f"Query: find all points within {SEARCH_RADIUS_M:,} m of one point\n")
    print(f"{'n':>10}  {'Naive O(n)':>14}  {'k-d Tree O(log n + k)':>23}  {'Speedup':>10}  {'Results':>8}")
    print("-" * 75)

    for n in sizes:
        pts   = random_survey_points(n)
        query = random_survey_points(1, seed=7)[0]

        _, t_naive = time_it(single_query_naive, pts, query, SEARCH_RADIUS_M)
        naive_times[n] = t_naive
        naive_count = len(single_query_naive(pts, query, SEARCH_RADIUS_M))

        t_kd = None
        if HAS_SCIPY:
            tree = KDTree(pts)
            _, t_kd = time_it(single_query_kdtree, tree, query, SEARCH_RADIUS_M)
            kdtree_times[n] = t_kd

        naive_str  = f"{t_naive:.5f} s"
        kd_str     = f"{t_kd:.5f} s" if t_kd is not None else "  (no scipy)"
        speedup    = f"{t_naive / t_kd:.0f}x" if t_kd else ""

        print(f"{n:>10}  {naive_str:>14}  {kd_str:>23}  {speedup:>10}  {naive_count:>8}")

    return naive_times, kdtree_times


def benchmark_batch_query():
    """Scenario B: every point queries its neighbourhood."""
    naive_sizes  = [100, 500, 1_000, 2_000, 5_000]
    kdtree_sizes = [100, 500, 1_000, 2_000, 5_000, 10_000, 25_000, 50_000]
    if not HAS_SCIPY:
        kdtree_sizes = []

    all_sizes = sorted(set(naive_sizes + kdtree_sizes))
    naive_times  = {}
    kdtree_times = {}

    print(f"\n--- Scenario B: Batch radius query ---")
    print(f"Query: for every point, find all neighbours within {SEARCH_RADIUS_M:,} m\n")
    print(f"{'n':>8}  {'Naive O(n²)':>14}  {'k-d Tree O(n log n)':>22}  {'Speedup':>10}")
    print("-" * 62)

    for n in all_sizes:
        pts = random_survey_points(n)

        t_naive = None
        if n in naive_sizes:
            _, t_naive = time_it(batch_query_naive, pts, SEARCH_RADIUS_M)
            naive_times[n] = t_naive

        t_kd = None
        if HAS_SCIPY and n in kdtree_sizes:
            tree = KDTree(pts)
            _, t_kd = time_it(batch_query_kdtree, tree, pts, SEARCH_RADIUS_M)
            kdtree_times[n] = t_kd

        naive_str = f"{t_naive:.4f} s"    if t_naive is not None else "      (skipped)"
        kd_str    = f"{t_kd:.4f} s"       if t_kd   is not None else "        (no scipy)"
        speedup   = f"{t_naive / t_kd:.0f}x" if (t_naive and t_kd) else ""

        print(f"{n:>8}  {naive_str:>14}  {kd_str:>22}  {speedup:>10}")

    return naive_times, kdtree_times


# ---------------------------------------------------------------------------
# Correctness check
# ---------------------------------------------------------------------------

def verify_methods_agree(n=300):
    """Both methods should return the same point indices (order may differ)."""
    if not HAS_SCIPY:
        return
    pts   = random_survey_points(n, seed=77)
    query = random_survey_points(1, seed=5)[0]

    naive_result  = set(single_query_naive(pts, query, SEARCH_RADIUS_M))
    tree          = KDTree(pts)
    kdtree_result = set(single_query_kdtree(tree, query, SEARCH_RADIUS_M))

    if naive_result == kdtree_result:
        print(f"Correctness check passed — both methods return the same {len(naive_result)} points.\n")
    else:
        only_naive = naive_result - kdtree_result
        only_kd    = kdtree_result - naive_result
        print(f"WARNING: mismatch — only in naive: {only_naive}, only in k-d tree: {only_kd}\n")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_results(a_naive, a_kd, b_naive, b_kd):
    if not HAS_MATPLOTLIB:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Scenario A
    ax = axes[0]
    if a_naive:
        ns, ts = zip(*sorted(a_naive.items()))
        ax.plot(ns, ts, "o-", color="tomato",    linewidth=2, label="Naive  O(n)")
    if a_kd:
        ns, ts = zip(*sorted(a_kd.items()))
        ax.plot(ns, ts, "s-", color="steelblue", linewidth=2, label="k-d Tree  O(log n + k)")
    ax.set_xlabel("Dataset size (n)")
    ax.set_ylabel("Time (seconds)")
    ax.set_title(f"Scenario A — Single query\nFind all points within {SEARCH_RADIUS_M:,} m of one point")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Scenario B
    ax = axes[1]
    if b_naive:
        ns, ts = zip(*sorted(b_naive.items()))
        ax.plot(ns, ts, "o-", color="tomato",    linewidth=2, label="Naive  O(n²)")
    if b_kd:
        ns, ts = zip(*sorted(b_kd.items()))
        ax.plot(ns, ts, "s-", color="steelblue", linewidth=2, label="k-d Tree  O(n log n)")
    ax.set_xlabel("Number of points (n)")
    ax.set_ylabel("Time (seconds)")
    ax.set_title(f"Scenario B — Batch query\nFind neighbours within {SEARCH_RADIUS_M:,} m for every point")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("Radius Search Benchmark", fontsize=12)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 65)
    print("  Radius Search Benchmark")
    print(f"  Search radius: {SEARCH_RADIUS_M:,} m")
    print("=" * 65)

    verify_methods_agree()

    a_naive, a_kd = benchmark_single_query()
    b_naive, b_kd = benchmark_batch_query()

    print("\nKey takeaway:")
    print("  Scenario A (single query): naive is already O(n) — hard to beat.")
    print("  The k-d tree pays off when you're building it once and running")
    print("  many queries, or when the dataset is huge and k (results) is small.")
    print()
    print("  Scenario B (batch query): naive is O(n²) — the k-d tree wins big.")
    print("  This is the realistic case: checking every point against every other.")

    plot_results(a_naive, a_kd, b_naive, b_kd)
