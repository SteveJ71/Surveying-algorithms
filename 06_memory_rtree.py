"""
R-Tree Memory Cost
===================
Fast spatial queries come at a memory cost. This demo measures what you
actually pay in RAM for different ways of storing cadastral lots, and shows
the tradeoff against query speed.

Three storage strategies:
  1. Tuples          — (x0, y0, x1, y1) — most compact, naive list search
  2. Shapely geoms   — full geometry objects, exact intersection tests
  3. Shapely + STRtree — geometry objects plus the spatial index

NSW has around 2.8 million cadastral lots. At that scale, how you store
your data determines whether your program fits in RAM at all.

Note on measurement
--------------------
tracemalloc only tracks Python-side heap allocations. Shapely's geometry
objects are backed by the C library libgeos, whose allocations are not
visible to tracemalloc. The shapely figures here are underestimates —
real memory use is higher. The tuple figures are accurate.

Requirements:  pip install shapely
"""

import random
import time
import tracemalloc

try:
    from shapely.geometry import box as make_box
    from shapely.strtree import STRtree
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False
    print("shapely not found — install with: pip install shapely\n")


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_coords(n, seed=42):
    """Return n lots as plain (x0, y0, x1, y1) tuples — no shapely involved."""
    rng = random.Random(seed)
    coords = []
    for _ in range(n):
        cx = rng.uniform(300_000, 500_000)
        cy = rng.uniform(6_100_000, 6_300_000)
        w, h = (rng.uniform(10, 40), rng.uniform(20, 60)) if rng.random() < 0.7 \
               else (rng.uniform(100, 500), rng.uniform(200, 800))
        coords.append((cx - w/2, cy - h/2, cx + w/2, cy + h/2))
    return coords


# ---------------------------------------------------------------------------
# Memory measurement
# ---------------------------------------------------------------------------

def peak_mb(fn):
    """Run fn(), return (result, peak Python-heap MB)."""
    tracemalloc.start()
    result = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / 1_048_576


# ---------------------------------------------------------------------------
# Search implementations
# ---------------------------------------------------------------------------

def tuple_search(coords, query):
    """Naive scan of the tuple list. O(n)."""
    qx0, qy0, qx1, qy1 = query
    return [i for i, (x0, y0, x1, y1) in enumerate(coords)
            if x1 >= qx0 and x0 <= qx1 and y1 >= qy0 and y0 <= qy1]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def run(n):
    coords = generate_coords(n)

    # --- 1. Tuple list ---
    tuples, mb_tuples = peak_mb(lambda: list(coords))

    # --- 2. Shapely geometry list ---
    if not HAS_SHAPELY:
        print(f"{n:>10,}  {mb_tuples:>7.1f} MB  {'(no shapely)':>40}")
        return

    geoms, mb_geoms = peak_mb(
        lambda: [make_box(x0, y0, x1, y1) for x0, y0, x1, y1 in coords]
    )

    # --- 3. Shapely geoms + STRtree ---
    def build():
        g = [make_box(x0, y0, x1, y1) for x0, y0, x1, y1 in coords]
        return g, STRtree(g)

    (geoms2, tree), mb_tree = peak_mb(build)

    # --- Query time: naive tuples vs R-tree ---
    # Use a fixed window in the middle of the dataset
    qx0, qy0 = 390_000, 6_190_000
    query_box  = (qx0, qy0, qx0 + 500, qy0 + 500)
    query_geom = make_box(*query_box)

    reps = max(10, 1_000 // (n // 1_000 + 1))   # fewer reps at large n

    t0 = time.perf_counter()
    for _ in range(reps):
        tuple_search(coords, query_box)
    t_tuple = (time.perf_counter() - t0) / reps * 1000   # ms

    t0 = time.perf_counter()
    for _ in range(reps):
        list(tree.query(query_geom, predicate="intersects"))
    t_rtree = (time.perf_counter() - t0) / reps * 1000   # ms

    print(
        f"{n:>10,}  {mb_tuples:>7.1f} MB  {mb_geoms:>10.1f} MB*"
        f"  {mb_tree:>10.1f} MB*  {t_tuple:>9.2f} ms  {t_rtree:>8.2f} ms"
    )


if __name__ == "__main__":
    print("R-Tree Memory Cost vs Query Speed")
    print("* shapely figures are Python-side only — actual RAM higher (libgeos C library)\n")

    print(f"{'Lots':>10}  {'Tuples':>9}  {'Shapely geoms':>13}"
          f"  {'+ STRtree':>12}  {'Naive query':>11}  {'R-tree query':>12}")
    print("-" * 80)

    for n in [1_000, 10_000, 50_000, 100_000, 500_000]:
        run(n)

    print()
    print("Tuples are compact but force a naive O(n) scan.")
    print("Shapely geometries cost more RAM but unlock the STRtree index.")
    print("At NSW scale (2.8M lots) the RAM cost is real — production systems")
    print("often store coordinates as compact numpy arrays and only create")
    print("geometry objects for the visible or candidate lots, not the full dataset.")
    print()
    print("Further reading:")
    print("  Shapely geometry objects vs compact storage (the design rationale for PyGEOS / Shapely 2.0):")
    print("    https://caspervdw.github.io/Introducing-Pygeos/")
    print("  The memory problem that motivated the Shapely 2.0 redesign:")
    print("    https://jorisvandenbossche.github.io/blog/2017/09/19/geopandas-cython/")
    print("  Real benchmark — 5M intersections = 1 GB residual RAM:")
    print("    https://github.com/shapely/shapely/discussions/1828")
