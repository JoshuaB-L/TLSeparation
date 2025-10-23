# Improved path detection with anti-aliasing and adaptive voxelization
# Copyright (c) 2017-2019, TLSeparation Project
# Improvements (c) 2025

import datetime
import numpy as np
from sklearn.neighbors import NearestNeighbors
from ..utility.shortpath import (array_to_graph, extract_path_info)
from ..utility.voxels import voxelize_cloud
from ..utility.downsampling import (downsample_cloud, upsample_cloud)
from ..utility.filtering import radius_filter
from ..utility.knnsearch import set_nbrs_rad


def calculate_adaptive_voxel_size(point_cloud, sample_size=10000, multiplier=0.5):
    """
    Calculate adaptive voxel size based on point cloud density.

    Parameters
    ----------
    point_cloud : np.ndarray
        Input point cloud (N x 3)
    sample_size : int
        Number of points to sample for density calculation
    multiplier : float
        Multiplier for average NN distance (0.5 = half the spacing)

    Returns
    -------
    float
        Adaptive voxel size
    """
    # Sample points if cloud is large
    n_points = point_cloud.shape[0]
    if n_points > sample_size:
        indices = np.random.choice(n_points, sample_size, replace=False)
        sample = point_cloud[indices]
    else:
        sample = point_cloud

    # Calculate average nearest neighbor distance
    nbrs = NearestNeighbors(n_neighbors=2, algorithm='ball_tree').fit(sample)
    distances, _ = nbrs.kneighbors(sample)
    avg_nn_dist = np.mean(distances[:, 1])

    # Voxel size should be smaller than point spacing for anti-aliasing
    voxel_size = avg_nn_dist * multiplier

    return voxel_size


def refine_path_mask_radius_expansion(point_cloud, initial_mask, expansion_radius,
                                      max_iterations=3, verbose=False):
    """
    Refine path detection by expanding to nearby points iteratively.
    This reduces voxelization artifacts by filling gaps.

    Parameters
    ----------
    point_cloud : np.ndarray
        Original point cloud
    initial_mask : np.ndarray (bool)
        Initial path mask from voxel detection
    expansion_radius : float
        Radius for expansion (typically 1.5-2× voxel_size)
    max_iterations : int
        Maximum expansion iterations
    verbose : bool
        Print progress

    Returns
    -------
    np.ndarray (bool)
        Refined path mask
    """
    if verbose:
        print(f'{datetime.datetime.now()} | >>> refining path mask with radius expansion')
        print(f'{datetime.datetime.now()} |     initial detected points: {np.sum(initial_mask)}')

    # Start with initial detection
    refined_mask = initial_mask.copy()
    previously_detected = np.sum(refined_mask)

    # Build KNN index on full point cloud
    nbrs = NearestNeighbors(algorithm='ball_tree', leaf_size=30).fit(point_cloud)

    for iteration in range(max_iterations):
        # Get currently detected points
        detected_points = point_cloud[refined_mask]

        if len(detected_points) == 0:
            break

        # Find all points within expansion radius of detected points
        neighbor_indices = nbrs.radius_neighbors(detected_points,
                                                radius=expansion_radius,
                                                return_distance=False)

        # Mark all neighbors as detected
        for neighbors in neighbor_indices:
            refined_mask[neighbors] = True

        newly_detected = np.sum(refined_mask)

        if verbose:
            added = newly_detected - previously_detected
            print(f'{datetime.datetime.now()} |     iteration {iteration + 1}: added {added} points (total: {newly_detected})')

        # Stop if no new points detected
        if newly_detected == previously_detected:
            break

        previously_detected = newly_detected

    return refined_mask


def voxel_path_detection_adaptive(point_cloud, k_retrace, knn,
                                  nbrs_threshold_multiplier=3.0,
                                  voxel_size_multiplier=0.5,
                                  enable_refinement=True,
                                  refinement_iterations=3,
                                  verbose=True):
    """
    Improved voxel path detection with adaptive sizing and refinement.

    Parameters
    ----------
    point_cloud : array
        Three-dimensional point cloud (m x 3)
    k_retrace : int
        Number of steps to retrace back to graph's base
    knn : int
        Number of neighbors to fill gaps in detected paths
    nbrs_threshold_multiplier : float
        Multiplier for neighbors threshold (relative to voxel size)
    voxel_size_multiplier : float
        Multiplier for voxel size calculation (0.5 = half the point spacing)
    enable_refinement : bool
        Enable post-voxelization refinement
    refinement_iterations : int
        Number of refinement iterations
    verbose : bool
        Verbose output

    Returns
    -------
    path_mask : array
        Boolean mask where True = path points
    """
    # Validate input
    assert point_cloud.ndim == 2, "point_cloud must be 2D array"
    assert point_cloud.shape[1] == 3, "point_cloud must have 3 columns (x, y, z)"

    # Handle edge cases
    if point_cloud.shape[0] == 0:
        if verbose:
            print(f"{datetime.datetime.now()} | Warning: empty point cloud")
        return np.zeros(0, dtype=bool)

    if point_cloud.shape[0] < 3:
        if verbose:
            print(f"{datetime.datetime.now()} | Warning: too few points, returning all as path")
        return np.ones(point_cloud.shape[0], dtype=bool)

    # Calculate adaptive voxel size based on point density
    voxel_size = calculate_adaptive_voxel_size(point_cloud,
                                               multiplier=voxel_size_multiplier)

    if verbose:
        print(f'{datetime.datetime.now()} | >>> adaptive voxel size: {voxel_size:.6f}m')

    # Voxelization
    if verbose:
        print(f'{datetime.datetime.now()} | >>> voxelizing point cloud')
    vox = voxelize_cloud(point_cloud, voxel_size=voxel_size)

    if len(vox) == 0:
        if verbose:
            print(f"{datetime.datetime.now()} | Warning: voxelization produced no voxels")
        return np.ones(point_cloud.shape[0], dtype=bool)

    vox_coords = np.asarray(list(vox.keys()))

    # Import detect_main_pathways here to avoid circular import
    from .path_detection import detect_main_pathways

    # Path detection on voxel centers
    if verbose:
        print(f'{datetime.datetime.now()} | >>> running path detection on {len(vox_coords)} voxels')

    try:
        nbrs_threshold = voxel_size * nbrs_threshold_multiplier

        path_mask_voxel = detect_main_pathways(vox_coords, k_retrace, knn,
                                               nbrs_threshold, verbose=verbose)

        # Map voxel detection back to original points
        path_ids = np.unique([j for i in vox_coords[path_mask_voxel] for
                              j in vox[tuple(i)]])
        path_mask = np.zeros(point_cloud.shape[0], dtype=bool)
        path_mask[path_ids] = True

        if verbose:
            print(f'{datetime.datetime.now()} | >>> voxel detection: {np.sum(path_mask)} points')

        # Refinement step to reduce grid artifacts
        if enable_refinement and np.sum(path_mask) > 0:
            expansion_radius = voxel_size * 2.0  # Expand by 2× voxel size
            path_mask = refine_path_mask_radius_expansion(
                point_cloud, path_mask, expansion_radius,
                max_iterations=refinement_iterations, verbose=verbose
            )

    except Exception as e:
        if verbose:
            print(f"{datetime.datetime.now()} | Error in path detection: {e}")
        path_mask = np.ones(point_cloud.shape[0], dtype=bool)

    return path_mask


def get_base(point_cloud, base_height):
    """
    Get the base of a point cloud based on a certain height from the bottom.

    Parameters
    ----------
    point_cloud : array
        Point cloud (m x 3)
    base_height : float
        Height of the base slice to mask (fraction of total height)

    Returns
    -------
    mask : array
        Base slice masked as True
    """
    z_min = np.min(point_cloud[:, 2])
    z_max = np.max(point_cloud[:, 2])
    base_height = z_min + (z_max - z_min) * base_height
    return point_cloud[:, 2] <= base_height
