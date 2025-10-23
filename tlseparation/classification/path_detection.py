# Copyright (c) 2017-2019, Matheus Boni Vicari, TLSeparation Project
# All rights reserved.
#
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <http://www.gnu.org/licenses/>.


__author__ = "Matheus Boni Vicari"
__copyright__ = "Copyright 2017-2019, TLSeparation Project"
__credits__ = ["Matheus Boni Vicari", "Phil Wilkes"]
__license__ = "GPL3"
__version__ = "1.3.2"
__maintainer__ = "Matheus Boni Vicari"
__email__ = "matheus.boni.vicari@gmail.com"
__status__ = "Development"


import datetime
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from ..utility.shortpath import (array_to_graph, extract_path_info)
from ..utility.voxels import voxelize_cloud
from ..utility.downsampling import (downsample_cloud, upsample_cloud)
from ..utility.filtering import radius_filter
from ..utility.knnsearch import set_nbrs_rad


def path_detect_frequency(point_cloud, downsample_size,
                          frequency_threshold):

    """
    Detects points from major paths in a graph generated from a point cloud.
    The detection is performed by comparing the frequency of all paths that
    each node is present. Nodes with frequency larger than threshold are
    selected as detected. In order to fill pathways regions with low nodes
    density, neighboring points within downsampling_size * 1.5 distance are
    also set as detected.

    Parameters
    ----------
    point_cloud : numpy.ndarray
        2D (n x 3) array containing n points in 3D space (x, y, z).
    downsample_size : float
        Distance threshold used to group (downsample) the input point cloud.
        Simplificaton of the cloud by downsampling, improves the results and
        processing times.
    frequency_threshold : float
        Minimum path frequency for a node to be selected as part of major
        pathways.

    Returns
    -------
    path_points: numpy.ndarray
        2D (np x 3) array containing n points in 3D space (x, y, z) that
        belongs to major pathways in the point cloud.

    """

    # Downsampling point cloud. The function returns downsampled indices
    # (down_ids) and a set of original neighboring indices around each
    # downsampled points (up_ids) that can be later used to revert the
    # downsampling.
    down_ids, up_ids = downsample_cloud(point_cloud, downsample_size,
                                        return_indices=True,
                                        return_neighbors=True)
    # Obtaining downsampled cloud base index (lowest point in the cloud).
    base_id = np.argmin(point_cloud[down_ids, 2])
    # Generating networkx graph from point cloud.
    G = array_to_graph(point_cloud[down_ids], base_id, 3, 100,
                       downsample_size * 1.77, 0.02)
    # Extracting shortest path information from graph: nodes indices
    # (nodes_ids), shortest path distance (D) and list of nodes in each
    # nodes' paths (path_dict).
    nodes_ids, D, path_dict = extract_path_info(G, base_id,
                                                return_path=True)
    # Selecting nodes coordinates
    nodes = point_cloud[list(down_ids)][list(nodes_ids)]
    # Unpacking all indices in path_dict and appending them to path_ids_list.
    path_ids_list = []
    for k, v in path_dict.items():
        path_ids_list.append(v)
    # Flattening path_ids_list.
    path_ids_list = [j for i in path_ids_list for j in i]

    # Calculating counts of paths (c) that go through each unique node (u).
    u, c = np.unique(path_ids_list, return_counts=True)
    # Masking nodes with log(c) larger than treshold.
    mask = np.log(c) >= frequency_threshold
    # Filtering isolated nodes.
    mask_radius = radius_filter(nodes[mask], 0.2, 3)
    # Selecting neighboring nodes.
    nbrs_idx = set_nbrs_rad(point_cloud, nodes[mask][mask_radius],
                            downsample_size * 1.5, False)

    # Flattening list of neighboring nodes and upscaling results to
    # original point cloud.
    ids = [j for i in nbrs_idx for j in i]
    ids = np.unique(ids)
    ups_ids = upsample_cloud(ids, up_ids)

    return point_cloud[ups_ids]


def geometric_leaf_filter(point_cloud, path_mask, knn=20, planarity_threshold=0.6,
                         verbose=False):
    """
    Remove leaf-like points from path detection based on geometric features.

    Uses PCA eigenvalues to identify points with planar geometry (leaves)
    and excludes them from the path mask.

    Parameters
    ----------
    point_cloud : np.ndarray
        Point cloud (N x 3)
    path_mask : np.ndarray (bool)
        Initial path mask from detection
    knn : int
        Number of neighbors for PCA calculation
    planarity_threshold : float
        Planarity value above which points are considered leaf-like (0-1)
    verbose : bool
        Print progress

    Returns
    -------
    np.ndarray (bool)
        Filtered path mask with leaf-like points removed
    """
    if not np.any(path_mask):
        return path_mask

    if verbose:
        print(f'{datetime.datetime.now()} | >>> applying geometric leaf filtering')
        print(f'{datetime.datetime.now()} |     initial path points: {np.sum(path_mask)}')

    # Get path points
    path_indices = np.where(path_mask)[0]

    # Build KNN for entire cloud
    nbrs = NearestNeighbors(n_neighbors=min(knn, len(point_cloud)),
                           algorithm='ball_tree').fit(point_cloud)

    # Check each path point for leaf-like geometry
    leaf_like_mask = np.zeros(len(path_indices), dtype=bool)

    for i, idx in enumerate(path_indices):
        # Get k nearest neighbors
        distances, indices = nbrs.kneighbors(point_cloud[idx:idx+1])
        neighbors = point_cloud[indices[0]]

        # Calculate PCA eigenvalues
        if len(neighbors) >= 3:
            try:
                pca = PCA(n_components=3)
                pca.fit(neighbors - neighbors.mean(axis=0))
                eigenvalues = pca.explained_variance_

                # Normalize eigenvalues
                eigenvalues = eigenvalues / eigenvalues.sum()

                # Planarity: (e2 - e3) / e1
                # High planarity (>0.6) indicates leaf-like structure
                if eigenvalues[0] > 0:
                    planarity = (eigenvalues[1] - eigenvalues[2]) / eigenvalues[0]
                    if planarity > planarity_threshold:
                        leaf_like_mask[i] = True
            except:
                pass  # Keep point if PCA fails

    # Remove leaf-like points from path mask
    leaf_like_indices = path_indices[leaf_like_mask]
    filtered_mask = path_mask.copy()
    filtered_mask[leaf_like_indices] = False

    if verbose:
        removed = np.sum(leaf_like_mask)
        print(f'{datetime.datetime.now()} |     removed {removed} leaf-like points')
        print(f'{datetime.datetime.now()} |     final path points: {np.sum(filtered_mask)}')

    return filtered_mask


def voxel_path_detection(point_cloud, voxel_size, k_retrace, knn,
                         nbrs_threshold, verbose=True, enable_antialiasing=True,
                         enable_geometric_filter=False):

    """
    Applies detect_main_pathways but with a voxelization option to speed up
    processing.

    Parameters
    ----------
    point_cloud : array
        Three-dimensional point cloud of a single tree to perform the
        wood-leaf separation. This should be a n-dimensional array (m x n)
        containing a set of coordinates (n) over a set of points (m).
    voxel_size: float
        Voxel dimensions' size. Can be 'auto' to calculate adaptively.
    k_retrace : int
        Number of steps in the graph to retrace back to graph's base. Every
        node in graph will be moved  k_retrace steps from the extremities
        towards to base.
    knn : int
        Number of neighbors to fill gaps in detected paths. The larger the
        better. A large knn will increase memory usage. Recommended value
        between 50 and 150.
    nbrs_threshold : float
        Maximum distance to valid neighboring points used to fill gaps in
        detected paths. Can be 'auto' to calculate from voxel_size.
    verbose: bool
        Option to set verbose on/off.
    enable_antialiasing: bool
        Enable anti-aliasing refinement to reduce voxel grid artifacts.
        Default is True.

    Returns
    -------
    path_mask : array
        Boolean mask where 'True' represents points detected as part of the
        main pathways and 'False' represents points not part of the pathways.

    Raises
    ------
    AssertionError:
        point_cloud has the wrong shape or number of dimensions.
    """

    # Making sure input point cloud has the right shape and number of
    # dimensions.
    assert point_cloud.ndim == 2, "point_cloud must be an array with 2 dimensions, n_points x 3 (x, y, z)."
    assert point_cloud.shape[1] == 3, "point_cloud must be a 3D point cloud. Make sure it has the shape n_points x 3 (x, y, z)."

    # Check if point cloud is empty or too small
    if point_cloud.shape[0] == 0:
        if verbose:
            print(f"{datetime.datetime.now()} | Warning: point cloud is empty, returning empty mask")
        return np.zeros(0, dtype=bool)

    if point_cloud.shape[0] < 3:
        if verbose:
            print(f"{datetime.datetime.now()} | Warning: point cloud has fewer than 3 points, returning all points as pathways")
        return np.ones(point_cloud.shape[0], dtype=bool)

    # Calculate adaptive voxel size if requested
    if voxel_size == 'auto' or voxel_size is None:
        # Sample for density calculation
        sample_size = min(10000, point_cloud.shape[0])
        if point_cloud.shape[0] > sample_size:
            indices = np.random.choice(point_cloud.shape[0], sample_size, replace=False)
            sample = point_cloud[indices]
        else:
            sample = point_cloud

        # Calculate average nearest neighbor distance
        nbrs_sample = NearestNeighbors(n_neighbors=2, algorithm='ball_tree').fit(sample)
        distances, _ = nbrs_sample.kneighbors(sample)
        avg_nn_dist = np.mean(distances[:, 1])

        # Use half the point spacing for anti-aliasing
        voxel_size = avg_nn_dist * 0.5

        if verbose:
            print(f'{datetime.datetime.now()} | >>> calculated adaptive voxel size: {voxel_size:.6f}m (avg_nn_dist: {avg_nn_dist:.6f}m)')

    # Auto-calculate nbrs_threshold if needed
    if nbrs_threshold == 'auto' or nbrs_threshold is None:
        nbrs_threshold = voxel_size * 3.0

    if verbose:
        print(f'{datetime.datetime.now()} | >>> voxelizing point cloud, with a voxel size of {voxel_size}')
    vox = voxelize_cloud(point_cloud, voxel_size=voxel_size)

    # Check if voxelization produced any voxels
    if len(vox) == 0:
        if verbose:
            print(f"{datetime.datetime.now()} | Warning: voxelization produced no voxels, returning all points as pathways")
        return np.ones(point_cloud.shape[0], dtype=bool)

    vox_coords = np.asarray(list(vox.keys()))

    if verbose:
        print(f'{datetime.datetime.now()} | >>> running detect_main_pathways with {k_retrace} number of steps retraced on {len(vox_coords)} voxels')
    try:
        path_mask_voxel = detect_main_pathways(vox_coords, k_retrace, knn,
                                               nbrs_threshold, verbose=verbose)
        path_ids = np.unique([j for i in vox_coords[path_mask_voxel] for
                              j in vox[tuple(i)]])
        path_mask = np.zeros(point_cloud.shape[0], dtype=bool)
        path_mask[path_ids] = True

        if verbose:
            print(f'{datetime.datetime.now()} | >>> voxel detection found {np.sum(path_mask)} points')

        # Anti-aliasing refinement to reduce grid artifacts
        if enable_antialiasing and np.sum(path_mask) > 0:
            if verbose:
                print(f'{datetime.datetime.now()} | >>> applying conservative anti-aliasing refinement')

            # Minimal expansion: 0.5× voxel size (just fill immediate gaps)
            expansion_radius = voxel_size * 0.5
            nbrs = NearestNeighbors(algorithm='ball_tree', leaf_size=30).fit(point_cloud)

            # Single iteration - only fill immediate voxel gaps
            detected_points = point_cloud[path_mask]

            # Find neighbors within expansion radius WITH distances
            neighbor_indices, distances = nbrs.radius_neighbors(detected_points,
                                                                radius=expansion_radius,
                                                                return_distance=True)

            # Mark neighbors as detected - only immediate neighbors
            expansion_mask = np.zeros(point_cloud.shape[0], dtype=bool)
            for i, (neighbors, dists) in enumerate(zip(neighbor_indices, distances)):
                # Only include points very close (within half the expansion radius)
                close_mask = dists <= (expansion_radius * 0.5)
                close_neighbors = neighbors[close_mask].astype(int)  # Ensure integer indices
                expansion_mask[close_neighbors] = True

            # Combine original detection with minimal expansion
            path_mask = np.logical_or(path_mask, expansion_mask)

            if verbose:
                print(f'{datetime.datetime.now()} | >>> after refinement: {np.sum(path_mask)} points (+{np.sum(expansion_mask) - len(path_ids)} added)')

        # Apply geometric filtering to remove leaf-like points
        if enable_geometric_filter:
            path_mask = geometric_leaf_filter(point_cloud, path_mask,
                                             knn=20, planarity_threshold=0.6,
                                             verbose=verbose)

    except Exception as e:
        print(f"{datetime.datetime.now()} | Error in detect_main_pathways: {e}")
        path_mask = np.ones(point_cloud.shape[0], dtype=bool)

    return path_mask


def detect_main_pathways(point_cloud, k_retrace, knn, nbrs_threshold,
                         verbose=False, max_iter=100):

    """
    Detects the main pathways of an unordered 3D point cloud. Set as true
    all points detected as part of all detected pathways that down to the
    base of the graph.

    Parameters
    ----------
    point_cloud : array
        Three-dimensional point cloud of a single tree to perform the
        wood-leaf separation. This should be a n-dimensional array (m x n)
        containing a set of coordinates (n) over a set of points (m).
    k_retrace : int
        Number of steps in the graph to retrace back to graph's base. Every
        node in graph will be moved  k_retrace steps from the extremities
        towards to base.
    knn : int
        Number of neighbors to fill gaps in detected paths. The larger the
        better. A large knn will increase memory usage. Recommended value
        between 50 and 150.
    nbrs_threshold : float
        Maximum distance to valid neighboring points used to fill gaps in
        detected paths.
    verbose: bool
        Option to set verbose on/off.

    Returns
    -------
    path_mask : array
        Boolean mask where 'True' represents points detected as part of the
        main pathways and 'False' represents points not part of the pathways.

    Raises
    ------
    AssertionError:
        point_cloud has the wrong shape or number of dimensions.

    """

    # Making sure input point cloud has the right shape and number of
    # dimensions.
    assert point_cloud.ndim == 2, "point_cloud must be an array with 2 dimensions, n_points x 3 (x, y, z)."
    assert point_cloud.shape[1] == 3, "point_cloud must be a 3D point cloud. Make sure it has the shape n_points x 3 (x, y, z)."

    base_id = np.argmin(point_cloud[:, 2])

    if verbose:
        print(f'{datetime.datetime.now()} | >>> generating graph from point cloud and extracting shortest path information')
    G = array_to_graph(point_cloud, base_id, 3, knn, nbrs_threshold, 0.02)
    nodes_ids, D, path_list = extract_path_info(G, base_id, return_path=True)
    
    nodes = point_cloud[list(nodes_ids)]
    D = np.asarray(list(D))

    new_id = np.zeros(nodes.shape[0], dtype='int')
    for key, values in path_list.items():
        if len(values) >= k_retrace:
            new_id[key] = values[len(values) - k_retrace]
        else:
            new_id[key] = values[0]

    ids = np.unique(new_id)

    idx_base = np.arange(point_cloud.shape[0], dtype=int)
    idx = np.arange(point_cloud.shape[0], dtype=int)

    if verbose:
        print(f'{datetime.datetime.now()} | >>> initializing NearestNeighbors search')
    nbrs = NearestNeighbors(n_neighbors=knn, metric='euclidean', leaf_size=15, n_jobs=-1).fit(point_cloud)
    distances, indices = nbrs.kneighbors(point_cloud)
    indices = indices.astype(int)

    current_idx = ids
    processed_idx = ids

    if verbose:
        print(f'{datetime.datetime.now()} | >>> processing indices')
    iteration = 0
    while (len(current_idx) > 0) & (iteration <= max_iter):
        nn = indices[current_idx]
        dd = distances[current_idx]

        mask1 = np.in1d(nn, processed_idx, invert=True).reshape(nn.shape)
        mask2 = dd < nbrs_threshold
        mask = np.logical_and(mask1, mask2)

        nntemp = []

        for i, (n, d) in enumerate(zip(nn, dd)):
            nn_idx = n[mask[i]][1:]
            for ni in nn_idx:
                if D[ni] <= D[n[0]] - (nbrs_threshold / 3):
                    nntemp.append(ni)

        current_idx = np.unique(nntemp)
        processed_idx = np.append(processed_idx, current_idx)
        processed_idx = np.unique(processed_idx).astype(int)

        idx = idx_base[np.in1d(idx_base, processed_idx, invert=True)]

        iteration += 1

    # Final processing step
    idx2 = indices[idx]
    dist2 = distances[idx]

    mask1 = np.in1d(idx2, processed_idx).reshape(idx2.shape)
    mask2 = dist2 < nbrs_threshold
    mask = np.logical_and(mask1, mask2)

    temp_idx = np.unique(np.where(mask)[0])
    n_idx = idx[temp_idx]

    nn = indices[n_idx]
    dd = distances[n_idx]

    mask = np.in1d(nn, processed_idx, invert=True).reshape(nn.shape)

    nntemp = []

    if verbose:
        print(f'{datetime.datetime.now()} | >>> final processing step')
    for i, n in enumerate(nn):
        nn_idx = n[mask[i]][1:]
        for ni in nn_idx:
            if D[ni] <= D[n[0]] - (nbrs_threshold / 3):
                nntemp.append(ni)

        nn_idx = n[~mask[i]][1:]
        for ni in nn_idx:
            if D[ni] <= D[n[0]] - (nbrs_threshold / 3):
                nntemp.append(ni)

    current_idx = np.unique(nntemp)

    processed_idx = np.append(processed_idx, current_idx)
    processed_idx = np.unique(processed_idx).astype(int)

    path_mask = np.zeros(point_cloud.shape[0], dtype=bool)
    path_mask[processed_idx] = True

    return path_mask


def get_base(point_cloud, base_height):

    """
    Get the base of a point cloud based on a certain height from the bottom.

    Parameters
    ----------
    point_cloud : array
        Three-dimensional point cloud of a single tree to perform the
        wood-leaf separation. This should be a n-dimensional array (m x n)
        containing a set of coordinates (n) over a set of points (m).
    base_height : float
        Height of the base slice to mask.

    Returns
    -------
    mask : array
        Base slice masked as True.

    """

    z_min = np.min(point_cloud[:, 2])
    z_max = np.max(point_cloud[:, 2])
    base_height = z_min + (z_max - z_min) * base_height
    return point_cloud[:, 2] <= base_height
