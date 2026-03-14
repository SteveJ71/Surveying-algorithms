"""
Nearest Point Search: O(n²) vs O(n log n)
==========================================

A common surveying task: for each point in a dataset, find its nearest neighbour.

Real-world applications
-----------------------
- Detecting duplicate or near-duplicate survey marks
- Matching field observations to control points
- Checking point cloud density / spacing
- Flagging close traverse stations that might be confused
- Snap-tolerance checks on CAD geometry

Why does the algorithm choice matter?
--------------------------------------
At 500 points it's fine. At 10,000 points (LiDAR, large data sets or
large surveys) a naive O(n²) search becomes painfully slow. A k-d tree brings
this down to O(n log n) — orders of magnitude faster for large datasets.

Requirements
------------
    pip install scipy matplotlib

scipy provides the KDTree implementation.
matplotlib is optional — the script prints results even without it.

Usage
-----
    python 01_nearest_point_search.py
"""

import math
import random
import time

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Note: matplotlib not found — skipping plot. Install with: pip install matplotlib\n")

try:
    from scipy.spatial import KDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Note: scipy not found — k-d tree comparison unavailable. Install with: pip install scipy\n")


# ---------------------------------------------------------------------------
# Point generation
# ---------------------------------------------------------------------------

def random_survey_points(n, seed=42):
    """
    Generate n random (easting, northing) pairs in MGA2020 Zone 56 space.
    Range is roughly central NSW — realistic coordinate magnitudes.
    """
    rng = random.Random(seed)
    return [
        (rng.uniform(300_000, 500_000), rng.uniform(6_100_000, 6_300_000))
        for _ in range(n)
    ]


# ---------------------------------------------------------------------------
# Approach 1 — Naive O(n²)
# ---------------------------------------------------------------------------

def nearest_neighbour_naive(points):
    """
    For each point, scan every other point and keep the closest.

    Time complexity:  O(n²)
    Space complexity: O(n)

    This is the first thing most people write. It works fine for small
    datasets but the cost grows quadratically — doubling n quadruples the work.
    """
    n = len(points)
    results = []
    for i in range(n):
        xi, yi = points[i]
        min_dist = float("inf")
        nearest_idx = -1
        for j in range(n):
            if i == j:
                continue
            dx = xi - points[j][0]
            dy = yi - points[j][1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = j
        results.append((nearest_idx, min_dist))
    return results


# ---------------------------------------------------------------------------
# Approach 2 — k-d Tree O(n log n)
# ---------------------------------------------------------------------------

def nearest_neighbour_kdtree(points):
    """
    Build a k-d tree from the points, then query each point's nearest neighbour.

    Build cost:  O(n log n)
    Query cost:  O(log n) per point  →  O(n log n) total

    A k-d tree is a binary space-partitioning tree. Each node splits the space
    along alternating axes (x, then y, then x, ...). Searching for a nearest
    neighbour prunes large portions of the tree rather than checking every point.

    scipy.spatial.KDTree is a well-tested, fast implementation.
    """
    tree = KDTree(points)
    # k=2: the first result is the point itself (distance 0); second is true nearest
    distances, indices = tree.query(points, k=2)
    return list(zip(indices[:, 1].tolist(), distances[:, 1].tolist()))


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def time_function(func, *args):
    start = time.perf_counter()
    result = func(*args)
    elapsed = time.perf_counter() - start
    return result, elapsed


def run_benchmark():
    # Sizes to test — naive becomes impractical above a few thousand
    naive_sizes  = [100, 250, 500, 1_000, 2_000, 5_000]
    kdtree_sizes = [100, 250, 500, 1_000, 2_000, 5_000, 10_000, 25_000, 50_000]

    if not HAS_SCIPY:
        kdtree_sizes = []

    all_sizes = sorted(set(naive_sizes + kdtree_sizes))

    naive_results  = {}
    kdtree_results = {}

    print(f"\n{'n':>8}  {'Naive O(n²)':>14}  {'k-d Tree O(n log n)':>22}  {'Speedup':>10}")
    print("-" * 65)

    for n in all_sizes:
        pts = random_survey_points(n)

        t_naive = None
        if n in naive_sizes:
            _, t_naive = time_function(nearest_neighbour_naive, pts)
            naive_results[n] = t_naive

        t_kd = None
        if HAS_SCIPY and n in kdtree_sizes:
            _, t_kd = time_function(nearest_neighbour_kdtree, pts)
            kdtree_results[n] = t_kd

        naive_str  = f"{t_naive:>10.4f} s" if t_naive is not None else f"{'(skipped)':>12}"
        kd_str     = f"{t_kd:>10.4f} s"    if t_kd   is not None else f"{'(no scipy)':>12}"
        speedup    = f"{t_naive / t_kd:>8.0f}x"  if (t_naive and t_kd) else ""

        print(f"{n:>8}  {naive_str:>14}  {kd_str:>22}  {speedup:>10}")

    return naive_results, kdtree_results


def plot_results(naive_results, kdtree_results):
    if not HAS_MATPLOTLIB:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- Left: linear scale ---
    ax = axes[0]
    if naive_results:
        ns, ts = zip(*sorted(naive_results.items()))
        ax.plot(ns, ts, "o-", color="tomato",    linewidth=2, label="Naive  O(n²)")
    if kdtree_results:
        ns, ts = zip(*sorted(kdtree_results.items()))
        ax.plot(ns, ts, "s-", color="steelblue", linewidth=2, label="k-d Tree  O(n log n)")
    ax.set_xlabel("Number of survey points (n)")
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Linear scale")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Right: log-log scale makes the complexity class visible as slope ---
    ax = axes[1]
    if naive_results:
        ns, ts = zip(*sorted(naive_results.items()))
        ax.loglog(ns, ts, "o-", color="tomato",    linewidth=2, label="Naive  O(n²)")
    if kdtree_results:
        ns, ts = zip(*sorted(kdtree_results.items()))
        ax.loglog(ns, ts, "s-", color="steelblue", linewidth=2, label="k-d Tree  O(n log n)")
    ax.set_xlabel("Number of survey points (n)  [log scale]")
    ax.set_ylabel("Time (seconds)  [log scale]")
    ax.set_title("Log-log scale  (slope = complexity exponent)")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")

    fig.suptitle(
        "Nearest-Neighbour Search — Find the closest point to every point\n"
        "Surveying use cases: duplicate mark detection, control point matching, density checks",
        fontsize=11
    )
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Verify correctness — both methods should agree
# ---------------------------------------------------------------------------

def verify_methods_agree(n=200):
    """Spot-check that naive and k-d tree return the same nearest neighbours."""
    if not HAS_SCIPY:
        return
    pts = random_survey_points(n, seed=99)
    naive_r  = nearest_neighbour_naive(pts)
    kdtree_r = nearest_neighbour_kdtree(pts)

    mismatches = 0
    for i, ((ni, nd), (ki, kd)) in enumerate(zip(naive_r, kdtree_r)):
        if ni != ki:
            # Could be a tie (two equidistant points) — check distances match
            if abs(nd - kd) > 1e-6:
                mismatches += 1
    if mismatches == 0:
        print(f"Correctness check passed — both methods agree on {n} points.\n")
    else:
        print(f"WARNING: {mismatches} mismatches found — check implementation.\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 65)
    print("  Nearest-Point Search Benchmark")
    print("  Surveying context: find each point's nearest neighbour")
    print("=" * 65)

    verify_methods_agree()

    naive_results, kdtree_results = run_benchmark()

    print("\nKey takeaway:")
    if naive_results and kdtree_results:
        common = sorted(set(naive_results) & set(kdtree_results))
        if len(common) >= 2:
            small, large = common[0], common[-1]
            ratio_naive  = naive_results[large]  / naive_results[small]
            ratio_kd     = kdtree_results[large] / kdtree_results[small]
            growth_naive = large / small
            print(f"  Going from {small:,} to {large:,} points ({growth_naive:.0f}x more data):")
            print(f"    Naive grew by:    {ratio_naive:>6.1f}x  (close to {growth_naive**2:.0f}x predicted by O(n²))")
            print(f"    k-d tree grew by: {ratio_kd:>6.1f}x  (much less — O(n log n))")
    elif not HAS_SCIPY:
        print("  Install scipy to compare against the k-d tree:  pip install scipy")

    plot_results(naive_results, kdtree_results)
