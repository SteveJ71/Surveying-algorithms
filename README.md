# Surveying Algorithms — Personal Learning Notes

Personal notes and demos working through spatial algorithms and data structures
using surveying problems as context. How a GIS finds things quickly in a
database of millions of lots comes down to how the data is stored — a plain
list forces a scan of every record, while a spatial data structure (KD-tree,
R-tree, Octree) lets the program skip most of the database entirely.

NSW has around 2.8 million cadastral lots, so the examples use realistic
scales where the difference between approaches actually shows up in timing.

---

## 01 — Nearest Point Search

**File:** `01_nearest_point_search.py`

**Question:** For each point in a dataset, find its nearest neighbour.

**Surveying examples:**
- Detecting duplicate or near-duplicate survey marks
- Matching field observations to control points
- Density / spacing checks on point clouds

| Approach   | Complexity     | How it works                                  |
|------------|----------------|-----------------------------------------------|
| Naive scan | O(n²)          | For every point, check every other point      |
| KD-tree    | O(n log n)     | Space-partitioning tree; prunes the search    |

**Run:**
```bash
pip install scipy matplotlib
python 01_nearest_point_search.py
```

---

## 02 — Radius Search

**File:** `02_radius_search.py`

**Question:** Find all points within a given distance of a query point.

**Surveying examples:**
- Find all survey marks within X metres of a proposed control point
- Detect clusters of close observations
- Find vertices within tolerance of a boundary (snap-tolerance check)

| Scenario      | Naive    | KD-tree          |
|---------------|----------|------------------|
| Single query  | O(n)     | O(log n + k)     |
| Batch queries | O(n²)    | O(n log n + k)   |

**Run:**
```bash
pip install scipy matplotlib
python 02_radius_search.py
```

---

## 03 — Octree vs Plain List

**File:** `03_octree_vs_list.py`

**Question:** Store a 3D point cloud and repeatedly search a 3D box region
(e.g. given a building's floor plan outline and its roof height, find all
LiDAR points that fall inside that box — the points that hit the walls,
windows, and roof of that building).

A plain list checks every point on every query. An octree splits 3D space
into 8 cubes at each level — a query skips any cube that doesn't overlap,
so most of the data is never touched.

```
Root (covers entire volume)
 ├── Octant 0  — doesn't overlap query → skip entire subtree
 ├── Octant 1  — overlaps → descend
 │     ├── Sub-octant 1.0  → skip
 │     └── Sub-octant 1.1  → check 28 leaf points, return 4
 └── ...
```

| Approach      | Complexity     |
|---------------|----------------|
| Plain list    | O(n) per query |
| Octree        | O(log n + k)   |

No dependencies — pure Python. The octree is written from scratch (~60 lines)
to make the structure transparent.

**Run:**
```bash
python 03_octree_vs_list.py
```

---

## 04 — R-Tree vs Plain List

**File:** `04_rtree_vs_list.py`

**Question:** A cadastral database holds thousands of lots. Find every lot
within the notification buffer of a development application site.

A KD-tree or octree partitions *points*. A cadastral lot is a *rectangle* —
a lot's centroid might be far from a query window while its boundary still
overlaps. An R-tree indexes rectangles directly, storing the minimum bounding
rectangle (MBR) of all rectangles beneath each node.

| Approach      | Complexity     |
|---------------|----------------|
| Plain list    | O(n) per query |
| R-tree        | O(log n + k)   |

Uses `shapely.strtree.STRtree` (Sort-Tile-Recursive packed R-tree).

**Run:**
```bash
pip install shapely
python 04_rtree_vs_list.py
```

---

## 05 — Pipeline Corridor

**File:** `05_pipeline_corridor.py`

**Question:** A proposed pipeline runs 20 km across a dense urban area with a
10 m wide corridor. Which lots does it intersect?

The corridor is a zigzag polyline of ~1 km segments buffered to 10 m wide.
Its bounding box covers a large area, so the R-tree has to do real filtering
work — not just a trivial pre-cut.

| Approach   | Complexity   |
|------------|--------------|
| Naive      | O(n)         |
| R-tree     | O(log n + k) |

**Run:**
```bash
pip install shapely
python 05_pipeline_corridor.py
```

---

## 06 — R-Tree Memory Cost

**File:** `06_memory_rtree.py`

**Question:** Fast queries cost RAM. How much memory does each storage
strategy actually use, and is the tradeoff worth it?

| Storage            | RAM       | Query speed |
|--------------------|-----------|-------------|
| Plain tuples       | Compact   | O(n) — slow |
| Shapely geometries | Larger    | O(n) — slow |
| Shapely + STRtree  | Largest   | O(log n+k)  |

At NSW scale (2.8 million lots) the memory cost of holding all geometries
in RAM becomes a real constraint.

**Run:**
```bash
pip install shapely
python 06_memory_rtree.py
```

**Further reading:**
- [Introducing PyGEOS](https://caspervdw.github.io/Introducing-Pygeos/) — why Python geometry wrappers use more RAM than raw coordinates
- [GeoPandas redesign for performance — Joris Van den Bossche (2017)](https://jorisvandenbossche.github.io/blog/2017/09/19/geopandas-cython/) — the memory problem that motivated the Shapely 2.0 redesign
- [Real benchmark: 5M intersections = 1 GB residual RAM](https://github.com/shapely/shapely/discussions/1828)

---

## Notes on when to use each structure

```
                   Points only          Rectangles / polygons
                   ───────────────────  ─────────────────────
  2D               KD-tree              R-tree
  3D               KD-tree, Octree      R-tree (3D MBR)

  Survey marks, control points     →  KD-tree        (01, 02)
  LiDAR 3D nearest-neighbour       →  KD-tree (3D)
  LiDAR voxelisation / density     →  Octree         (03)
  Cadastral lots, polygons         →  R-tree         (04, 05, 06)
```

KD-tree vs Octree for 3D data: both work for 3D point clouds. KD-trees are
generally faster for nearest-neighbour search. Octrees split all three axes
at once into equal cubes, which suits voxel-based operations — counting
returns per cell, density analysis. Rule of thumb: KD-tree for "what is nearest?", octree for "what is inside
this volume?"
