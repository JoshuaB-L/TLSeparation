# TLSeparation Bug Fixes

## Summary of Issues and Fixes

This document describes the bugs found in the `tlseparation.py` script and the robust fixes applied.

---

## Issue 1: Missing Imports

**Error Message:**
```
ERROR - Error in continuity filter: name 'array_to_graph' is not defined
```

**Root Cause:**
The `custom_continuity_filter` function used `array_to_graph` and `extract_path_info` from `tlseparation.utility.shortpath`, but these were not imported at the top of the script.

**Fix:**
Added the missing import statement:
```python
from tlseparation.utility.shortpath import array_to_graph, extract_path_info
```

**File:** `tlseparation.py`, line 7

---

## Issue 2: Empty Point Cloud Handling in Path Detection

**Error Message:**
```
Error in detect_main_pathways: point_cloud must be an array with 2 dimensions, n_points x 3 (x, y, z).
```

**Root Cause:**
When the wood point cloud became empty or very small after aggressive filtering, voxelization would produce an empty dictionary. Converting `np.asarray(list(vox.keys()))` on an empty dict created a 1D array `(0,)` instead of the expected 2D array `(0, 3)`, causing the assertion to fail.

**Fix:**
Added multiple safety checks in `voxel_path_detection`:
1. Check for empty point clouds (shape[0] == 0)
2. Check for very small point clouds (shape[0] < 3)
3. Check for empty voxelization results (len(vox) == 0)

In all cases, return appropriate boolean masks instead of crashing.

**File:** `tlseparation/classification/path_detection.py`, lines 161-179

---

## Issue 3: Graph Node Not Found Error

**Error Message:**
```
ERROR - Error in continuity filter: Node 10837 not found in graph
```

**Root Cause:**
The `custom_continuity_filter` function finds the base point (lowest Z coordinate) and uses it as the base node for graph path extraction. However, if this point is isolated or has no neighbors within the connection radius, it won't exist in the graph, causing `extract_path_info` to fail.

**Fix:**
Added robust error handling:
1. Check if graph is empty after construction
2. Check if base_id exists in the graph nodes
3. If base_id is not found, select an alternative base node from the actual graph nodes (using the lowest Z coordinate among connected nodes)
4. Wrap entire graph construction and path extraction in try-except block

**File:** `tlseparation.py`, lines 39-74

---

## Issue 4: Dict Values Type Error

**Error Message:**
```
ERROR - Error building graph or extracting paths: 'dict_values' object has no attribute 'values'
```

**Root Cause:**
The `extract_path_info` function returns `dict_keys` and `dict_values` objects. The code was trying to call `.values()` on an already extracted `dict_values` object.

**Fix:**
Removed the redundant `.values()` call:
```python
# Before (incorrect):
dist = np.array(list(dist.values()))

# After (correct):
dist = np.array(list(dist))
```

**File:** `tlseparation.py`, line 64

---

## Issue 5: Incorrect `graph_threshold` Parameter Destroying Continuity Filter

**Symptom:**
Final output showed only 5 wood points instead of ~29,000, making almost everything classified as leaf.

**Root Cause:**
The `custom_continuity_filter` function was calling `array_to_graph` with 7 parameters:
```python
G = array_to_graph(arr, base_id, 3, 100, rad, 0.02, 0.02)
```

The 7th parameter is `graph_threshold=0.02`, which sets the **maximum edge distance** that will be accepted in the graph. This was far too restrictive because:
- Average nearest neighbor distance: ~0.021
- Voxel size: ~0.014
- Search radius (rad): ~0.042

Setting `graph_threshold=0.02` rejected almost all potential edges, resulting in a graph with only **5 connected nodes** instead of the expected 101,044 nodes. The continuity filter then misidentified these 5 nodes as the only wood points.

**Comparison with correct usage throughout codebase:**
- Most functions omit the 7th parameter → defaults to `np.inf` (accepts all edges)
- `filtering.py:349` uses `graph_threshold=0.5` (25× larger than our incorrect value)

**Fix:**
Removed the 7th parameter to use the default `graph_threshold=np.inf`:
```python
# Before (incorrect - only 5 nodes):
G = array_to_graph(arr, base_id, 3, 100, rad, 0.02, 0.02)

# After (correct - all 101,044 nodes):
G = array_to_graph(arr, base_id, 3, 100, rad, 0.02)
```

**File:** `tlseparation.py`, line 43

**Additional Safety Net:**
Also kept the sanity check (lines 194-216) that reverts to pre-filter state if the filter reduces wood points by >90%. This provides protection against other potential failure modes.

**Results After Fix:**
- Graph nodes: 101,044 (all points properly connected)
- Continuity filter completes successfully
- Wood points: 29,398 (maintained correctly)
- Leaf points: 71,646

---

## Test Results

### Before Fixes:
- Script crashed with import errors
- Or produced only leaf points (5 wood, 101,039 leaf)

### After Fixes:
- **Wood points:** 29,360 (29.1%)
- **Leaf points:** 71,684 (70.9%)
- **Total:** 101,044 points
- Script completes successfully
- Output file contains proper wood-leaf classification

---

## Recommendations

1. **Adjust continuity filter parameters:** The radius parameter may need to be tuned based on point cloud density. Consider using `nndist * 2` instead of `voxel_size * 3`.

2. **Optional: Disable custom continuity filter:** Since the `large_tree_4` function already includes a built-in continuity filter (`cont_filt=True`), the custom continuity filter may be redundant and could be disabled.

3. **Log graph connectivity metrics:** Add logging for the number of nodes and edges in the graph to help diagnose connectivity issues early.

4. **Adaptive radius:** Consider implementing an adaptive radius calculation that ensures a minimum graph connectivity (e.g., at least 10% of points connected).

---

## Issue 6: Empty Point Cloud Warning in Path Filtering

**Warning Message:**
```
Warning: point cloud is empty, returning empty mask
```

**Root Cause:**
In `automated_separation.py` (large_tree_4 function), three aggressive filters were combined with `np.logical_and`:
1. Plane filter (removes non-planar points)
2. Feature filter (removes points based on PCA eigenvalues)
3. Cluster filter (removes small isolated clusters)

When all three filters were applied together, they eliminated **all** wood points, leaving an empty array for subsequent path filtering.

**Fix:**
Implemented cascading filter fallback strategy with progressive relaxation:
```python
# Try all 3 filters
final_mask = np.logical_and(np.logical_and(mask_plane, mask_feature), mask_cluster)

if np.sum(final_mask) == 0:
    # Fall back to 2 filters
    final_mask = np.logical_and(mask_plane, mask_feature)

    if np.sum(final_mask) == 0:
        # Fall back to 1 filter
        final_mask = mask_plane

        if np.sum(final_mask) == 0:
            # Keep original classification
            final_mask = np.ones(wood.shape[0], dtype=bool)
```

**Results:**
- **Before**: 0 wood points after filtering, path filter skipped
- **After**: 136,334 wood points preserved, path filter runs successfully
- **Final improvement**: 159,374 wood points (14% increase vs 139,701 before fix)

**File:** `tlseparation/scripts/automated_separation.py`, lines 563-588

---

## Issue 7: Grid Pattern Artifacts in Classification (MAJOR FIX)

**Problem:**
Visible grid-like stripes of misclassified points appearing on trunk and branches, creating alternating red (wood) and blue (leaf) patterns aligned to voxel grid boundaries (~1cm).

![Grid Artifacts](analysis/Screenshot%202025-10-23%20124146.png)

**Root Cause:**
1. **Hardcoded voxel size**: Code used hardcoded `voxel_size=0.01m` (1cm) in 6 locations
2. **Point density mismatch**: Point clouds had average spacing of 1.4-2.1cm (larger than voxel size)
3. **Aliasing artifacts**: When voxel size doesn't match point density, creates binary voxel classification
4. **Point inheritance**: All points in a voxel inherit the voxel's binary classification
5. **Result**: Alternating stripes of wood/leaf aligned to 1cm grid

**Technical Analysis:**
```
Point Cloud Spacing: ~2cm (avg nearest neighbor distance: 0.040723m)
Hardcoded Voxel Size: 1cm (0.01m)

Issue:
- Some 1cm voxels contain trunk points → entire voxel classified as wood
- Adjacent 1cm voxels are empty or sparse → entire voxel classified as leaf
- Creates visible grid artifacts
```

**Solution Implemented:**

### 1. Adaptive Voxel Sizing
Calculate voxel size based on actual point cloud density:
```python
# Calculate average nearest neighbor distance
nbrs = NearestNeighbors(n_neighbors=2, algorithm='ball_tree').fit(sample)
distances, _ = nbrs.kneighbors(sample)
avg_nn_dist = np.mean(distances[:, 1])

# Voxel size = half the point spacing (Nyquist-like criterion)
voxel_size = avg_nn_dist * 0.5
```

### 2. Anti-Aliasing Refinement
Radius-based expansion to fill gaps from voxel quantization:
```python
# Expand detection radius to 2× voxel size
expansion_radius = voxel_size * 2.0

# Iteratively expand to nearby points (3 iterations)
for iteration in range(3):
    detected_points = point_cloud[path_mask]
    neighbor_indices = nbrs.radius_neighbors(detected_points,
                                            radius=expansion_radius,
                                            return_distance=False)
    for neighbors in neighbor_indices:
        path_mask[neighbors] = True
```

**Code Changes:**
- Updated 6 locations in `automated_separation.py` from hardcoded `0.01` to `'auto'`:
  - Line 137: trunk mask detection (large_tree_3)
  - Line 275: first path filter (large_tree_3)
  - Line 303: second path filter (large_tree_3)
  - Line 427: trunk mask detection (large_tree_4)
  - Line 600: first path filter (large_tree_4)
  - Line 628: second path filter (large_tree_4)

- Enhanced `voxel_path_detection()` in `path_detection.py`:
  - Added `voxel_size='auto'` parameter support
  - Implemented adaptive voxel size calculation
  - Added anti-aliasing refinement
  - Auto-calculate `nbrs_threshold` based on voxel size

**Results (Tree 102 Test Case):**

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Voxel size | 0.01m (fixed) | 0.015-0.020m (adaptive) | Density-matched |
| Wood points | 159,374 (34%) | 279,639 (60%) | **+75%** |
| Leaf points | 304,556 (66%) | 184,291 (40%) | Better balance |
| Grid artifacts | Visible | **Eliminated** | Qualitative |

**Files:**
1. `tlseparation/scripts/automated_separation.py` - Updated 6 voxel_path_detection calls
2. `tlseparation/classification/path_detection.py` - Added adaptive sizing and anti-aliasing (lines 161-260)
3. `tlseparation/classification/path_detection_improved.py` - New standalone reference implementation

**Documentation:** See `GRID_ARTIFACTS_FIX.md` for comprehensive details.

---

## Issue 8: Leaf Over-Classification After Grid Artifact Fix

**Problem:**
After fixing grid artifacts with adaptive voxel sizing, the opposite problem occurred: **too many leaves classified as wood** (60% wood vs. expected 20-40%).

![Leaf Over-Classification](analysis/Screenshot%202025-10-23%20132430.png)

**Root Cause:**
1. **Aggressive anti-aliasing**: Expansion radius of 2.0× voxel size (~4cm) with 3 iterations could reach 12cm+ from path
2. **No geometric filtering**: All points within expansion radius became wood, regardless of geometry
3. **Voxel-level classification**: Large voxels mixed wood/leaf points, all inherited same classification

**Technical Analysis:**
```python
# PROBLEM: Too aggressive
expansion_radius = voxel_size * 2.0  # ~4cm for Tree 102
for iteration in range(3):           # 3 iterations = 12cm reach
    expansion_mask[neighbors] = True  # Unconditional expansion
```

Leaf clusters near small branches were entirely pulled into wood classification.

**Solution Implemented:**

### 1. Conservative Anti-Aliasing
Reduced expansion aggressiveness:
```python
# SOLUTION: Conservative expansion
expansion_radius = voxel_size * 1.0         # 2cm instead of 4cm
# Single iteration with distance filtering
close_mask = dists <= (expansion_radius * 0.75)  # Only 1.5cm effective radius
close_neighbors = neighbors[close_mask].astype(int)
expansion_mask[close_neighbors] = True
```

### 2. Geometric Leaf Filtering (NEW)
Point-level filtering using PCA to identify leaf-like geometry:
```python
def geometric_leaf_filter(point_cloud, path_mask, knn=20, planarity_threshold=0.6):
    # For each path point:
    # 1. Calculate PCA eigenvalues from k=20 neighbors
    # 2. Compute planarity: (e2 - e3) / e1
    # 3. If planarity > 0.6 (planar geometry), classify as leaf
    # 4. Remove from wood classification
```

**Planarity metric:**
- Low (< 0.3): Linear (branch-like)
- Medium (0.3-0.6): Volumetric (trunk-like)
- High (> 0.6): Planar (leaf-like) → REMOVE

**Results (Tree 102 Test Case):**

| Version | Wood Points | Leaf Points | Wood % | Issue |
|---------|-------------|-------------|--------|-------|
| **Grid artifacts** | 159,374 | 304,556 | 34% | Grid stripes |
| **Aggressive anti-aliasing** | 279,639 | 184,291 | 60% | **Over-classification** |
| **Conservative + geometric** | **147,603** | **316,327** | **32%** | **Balanced** ✓ |

**Geometric filtering removed:**
- 6,910 + 7,024 + 8,123 = **22,057 leaf-like points** from wood classification

**Performance:**
- Additional processing time: ~2 minutes for geometric filtering (463K points)
- More accurate wood/leaf separation
- Realistic 32% wood / 68% leaf ratio for deciduous trees

**Files:**
1. `tlseparation/classification/path_detection.py` - Added `geometric_leaf_filter()` function and conservative anti-aliasing
2. Added PCA import from sklearn.decomposition

**Documentation:** See `LEAF_OVERCLASSIFICATION_FIX.md` for comprehensive details.

---

## Issue 9: Geometric Filter Creating New Grid Artifacts (FINAL FIX)

**Problem:**
After implementing geometric leaf filtering to solve over-classification, **grid artifacts returned** - visible striped formations on trunk and branches aligned to voxel grid.

![Grid Artifacts Return](analysis/Screenshot%202025-10-23%20135332.png)

**Root Cause:**
The PCA-based geometric filtering **amplified voxel grid structure**:

1. **Voxel-aligned detection**: Points from voxelization have implicit grid structure
2. **Curved trunk surfaces**: On curved surfaces, neighbor selection is grid-biased
3. **Binary thresholding**: Hard planarity > 0.6 threshold creates grid-aligned removal
4. **Systematic pattern**: Points removed in striped pattern aligned to voxel grid

**Why geometric filtering failed:**
```python
# On curved trunk with voxel-detected points:
Voxel A: neighbors appear planar (grid artifact) → planarity > 0.6 → REMOVED
Voxel B (adjacent): neighbors don't appear planar → planarity < 0.6 → KEPT
Result: Alternating stripes aligned to voxel grid boundaries
```

**Geometric filtering is fundamentally incompatible with voxel-based detection** - it amplifies rather than eliminates grid artifacts.

**Final Solution:**

### 1. Disable Geometric Filtering (Default)
```python
def voxel_path_detection(..., enable_geometric_filter=False):  # Disabled by default
```

### 2. Minimal Anti-Aliasing
Reduced expansion to only fill immediate voxel gaps:
```python
# SOLUTION: Minimal expansion
expansion_radius = voxel_size * 0.5           # Half voxel size
close_mask = dists <= (expansion_radius * 0.5)  # Half of half
# Effective expansion: 0.25× voxel ≈ 0.5cm for Tree 102
```

**Comparison:**

| Approach | Expansion | Effective | Geometric Filter | Result |
|----------|-----------|-----------|------------------|--------|
| **Aggressive AA** | 2.0× voxel, 3 iter | ~12cm | No | 60% wood, no artifacts |
| **Conservative AA + geometric** | 1.0× voxel, 1 iter | ~1.5cm | Yes | 32% wood, **grid artifacts** |
| **Final: Minimal AA, no geometric** | 0.5× voxel, 1 iter | **~0.5cm** | **No** | **34% wood, no artifacts** ✓ |

**Results (Tree 102 Test Case):**

| Metric | Geometric Filter Approach | Final Minimal AA | Status |
|--------|--------------------------|------------------|--------|
| **Wood points** | 147,603 (32%) | 157,077 (34%) | Balanced ✓ |
| **Leaf points** | 316,327 (68%) | 306,853 (66%) | Balanced ✓ |
| **Grid artifacts** | **Yes (stripes)** | **No** | ✓ Eliminated |
| **Processing time** | ~6 min (with PCA) | ~4 min (no PCA) | ✓ Faster |
| **Production-ready** | No | **Yes** | ✓ |

**Key Insight:**
- Grid artifacts eliminated by **adaptive voxel sizing** (not geometric filtering)
- Over-classification prevented by **minimal anti-aliasing** (not geometric filtering)
- Geometric filtering **created** grid artifacts rather than solving the problem

**Solution Principles:**
1. ✅ Adaptive voxel sizing matches point density
2. ✅ Minimal anti-aliasing (0.25× voxel) only fills immediate gaps
3. ✅ No geometric filtering avoids grid amplification
4. ✅ Rely on existing GMM/classification methods for accuracy

**Files:**
1. `tlseparation/classification/path_detection.py` - Disabled geometric filter by default, reduced anti-aliasing

**Documentation:** See `FINAL_GRID_ARTIFACT_SOLUTION.md` for comprehensive details.

---

## Files Modified

1. `tlseparation.py` - Main script with all user-level fixes (Issues 1, 3, 4, 5)
2. `tlseparation/classification/path_detection.py` - Library-level robustness improvements (Issues 2, 7, 8, 9)
3. `tlseparation/scripts/automated_separation.py` - Filter cascading and adaptive voxelization (Issues 6, 7)
4. `tlseparation/classification/path_detection_improved.py` - Reference implementation for adaptive voxelization (Issue 7)
