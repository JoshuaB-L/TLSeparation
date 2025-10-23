import sys
import os
import numpy as np
import laspy
import yaml
import glob
import logging
import re
import gc
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tlseparation.scripts.automated_separation import large_tree_4
from tlseparation.utility import remove_duplicates, get_diff
from tlseparation.utility.shortpath import array_to_graph, extract_path_info
from tlseparation.classification.classes_reference import DefaultClass
from tlseparation.classification.path_detection import voxel_path_detection, get_base
from tlseparation.utility.filtering import class_filter
from sklearn.neighbors import NearestNeighbors


def load_config(config_path: str = "config.yaml") -> Dict:
    """
    Load configuration from YAML file.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file

    Returns
    -------
    dict
        Configuration dictionary
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def setup_logging(config: Dict):
    """Configure logging based on config settings."""
    log_level = getattr(logging, config['logging']['level'])
    log_format = config['logging']['format']

    logging.basicConfig(
        level=log_level,
        format=log_format,
        force=True  # Override any existing configuration
    )


def detect_trunk(point_cloud: np.ndarray, config: Dict, voxel_size: float) -> np.ndarray:
    """
    Detect trunk points using path detection algorithm.

    Parameters
    ----------
    point_cloud : np.ndarray
        Input point cloud (N x 3)
    config : dict
        Configuration dictionary
    voxel_size : float
        Calculated voxel size

    Returns
    -------
    np.ndarray
        Trunk and base points
    """
    trunk_cfg = config['trunk_detection']
    verbose = config['logging']['verbose']

    logging.info("Detecting trunk")

    # Get base points
    base_mask = get_base(point_cloud, trunk_cfg['base_height'])
    base_points = point_cloud[base_mask]

    # Get trunk points using path detection
    nbrs_threshold = voxel_size * trunk_cfg['nbrs_threshold_multiplier']
    trunk_mask = voxel_path_detection(
        point_cloud,
        voxel_size=voxel_size,
        k_retrace=trunk_cfg['k_retrace'],
        knn=trunk_cfg['knn'],
        nbrs_threshold=nbrs_threshold,
        verbose=verbose
    )
    trunk_points = point_cloud[trunk_mask]

    # Combine and remove duplicates
    trunk_and_base = np.vstack((base_points, trunk_points))
    return remove_duplicates(trunk_and_base)


def custom_continuity_filter(wood: np.ndarray, leaf: np.ndarray,
                            config: Dict, rad: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply custom continuity filter to refine wood/leaf classification.

    Parameters
    ----------
    wood : np.ndarray
        Wood point cloud
    leaf : np.ndarray
        Leaf point cloud
    config : dict
        Configuration dictionary
    rad : float
        Search radius for connectivity

    Returns
    -------
    tuple
        (refined_wood, refined_leaf) point clouds
    """
    logging.info("Applying custom continuity filter")

    graph_cfg = config['filtering']['graph']
    arr = np.vstack((wood, leaf))
    base_id = np.argmin(arr[:, 2])

    logging.info(f"Base point ID: {base_id}")
    logging.info(f"Total points: {arr.shape[0]}")

    try:
        # Build graph with proper parameters
        G = array_to_graph(
            arr,
            base_id,
            graph_cfg['kpairs'],
            graph_cfg['knn'],
            rad,
            graph_cfg['nbrs_threshold_step']
        )

        # Check if graph is empty
        if len(G.nodes()) == 0:
            logging.warning("Graph is empty, returning original wood and leaf")
            return wood, leaf

        # Handle base node not in graph
        if base_id not in G.nodes():
            logging.warning(f"Base node {base_id} not in graph, finding alternative base node")
            graph_nodes = list(G.nodes())
            z_coords = arr[graph_nodes, 2]
            alternative_base = graph_nodes[np.argmin(z_coords)]
            logging.info(f"Using alternative base node: {alternative_base}")
            base_id = alternative_base

        # Extract path information
        node_ids, dist = extract_path_info(G, base_id, return_path=False)

        logging.info(f"Number of nodes: {len(node_ids)}")

        # Convert to numpy arrays
        node_ids = np.array(list(node_ids))
        dist = np.array(list(dist))

        logging.info(f"Shape of dist after conversion: {dist.shape}")

        if len(node_ids) == 0:
            logging.warning("No valid nodes found in the graph")
            return wood, leaf

    except Exception as e:
        logging.error(f"Error building graph or extracting paths: {e}")
        return wood, leaf

    # Filter valid wood indices
    wood_id = node_ids[(node_ids < wood.shape[0]) & (node_ids < len(dist))]

    if len(wood_id) == 0:
        logging.warning("No wood points identified")
        return wood, leaf

    # Build KNN index
    nbrs = NearestNeighbors(algorithm='kd_tree', leaf_size=10, n_jobs=-1).fit(arr)

    gp = arr[wood_id]
    d = dist[wood_id]
    idbase = wood_id
    pts = gp
    e = 9999999
    e_threshold = 3
    iteration = 0
    max_iterations = 100

    # Iterative connectivity expansion
    while e > e_threshold and len(pts) > 0 and iteration < max_iterations:
        idx2 = nbrs.radius_neighbors(pts, radius=rad, return_distance=False)

        id1 = []
        for i in range(idx2.shape[0]):
            for i_ in idx2[i]:
                if i < len(d) and i_ < len(dist) and dist[i_] <= d[i]:
                    id1.append(i_)

        id1 = np.unique(id1)
        comp = np.in1d(id1, idbase)
        diff = id1[np.where(~comp)[0]]
        idbase = np.unique(np.hstack((idbase, id1)))

        pts = arr[diff]
        e = pts.shape[0]
        d = dist[diff] if len(diff) > 0 else np.array([])
        gp = np.vstack((gp, pts)) if len(pts) > 0 else gp
        gp = remove_duplicates(gp)
        iteration += 1

    if iteration == max_iterations:
        logging.warning("Maximum iterations reached in continuity filter")

    wood = remove_duplicates(gp)
    not_wood = get_diff(wood, arr)

    logging.info(f"Continuity filter completed. Wood points: {wood.shape[0]}, Not wood points: {not_wood.shape[0]}")

    return wood, not_wood


def classify_wood_leaf(input_file: str, output_file: str, config: Dict) -> int:
    """
    Classify a single point cloud into wood and leaf components.

    Parameters
    ----------
    input_file : str
        Path to input .las file
    output_file : str
        Path to output .asc file
    config : dict
        Configuration dictionary

    Returns
    -------
    int
        Tree ID extracted from filename
    """
    logging.info(f"Processing file: {input_file}")

    io_cfg = config['io']
    voxel_cfg = config['voxelization']
    class_cfg = config['classification']
    filter_cfg = config['filtering']
    qc_cfg = config['quality_control']
    verbose = config['logging']['verbose']

    # Read LAS file in chunks
    las = laspy.open(input_file)
    chunk_size = io_cfg['chunk_size']
    point_cloud = []

    for points in las.chunk_iterator(chunk_size):
        chunk = np.vstack((points.x, points.y, points.z)).transpose()
        point_cloud.append(chunk)

    point_cloud = np.vstack(point_cloud)
    point_cloud = remove_duplicates(point_cloud)

    del chunk
    gc.collect()

    # Calculate voxel size based on point density
    sample_size = min(voxel_cfg['sample_size'], point_cloud.shape[0])
    sample_indices = np.random.choice(point_cloud.shape[0], sample_size, replace=False)
    sample_points = point_cloud[sample_indices]

    distances, _ = NearestNeighbors(n_neighbors=2, algorithm='ball_tree').fit(sample_points).kneighbors(sample_points)
    avg_nn_dist = np.mean(distances[:, 1])
    voxel_size = avg_nn_dist * voxel_cfg['voxel_size_multiplier']
    logging.info(f"Calculated voxel size: {voxel_size}")

    del sample_points, distances
    gc.collect()

    try:
        # Step 1: Detect trunk
        trunk_points = detect_trunk(point_cloud, config, voxel_size)
        logging.info(f"Number of trunk points detected: {len(trunk_points)}")

        # Step 2: Run large_tree_4 classification
        logging.info("Running large_tree_4 classification")
        wood_points, leaf_points = large_tree_4(
            point_cloud,
            knn_lst=class_cfg['knn_list'],
            gmm_nclasses=class_cfg['gmm_nclasses'],
            class_prob_threshold=class_cfg['class_prob_threshold'],
            cont_filt=filter_cfg['enable_continuity_filter'],
            cf_rad=filter_cfg['continuity_filter_radius'],
            verbose=verbose
        )

        logging.info(f"Initial classification - Wood points: {len(wood_points)}, Leaf points: {len(leaf_points)}")

        # Step 3: Merge trunk with classified wood
        wood_final = np.vstack((wood_points, trunk_points))
        wood_final = remove_duplicates(wood_final)
        leaf_final = get_diff(point_cloud, wood_final)

        # Save pre-filter state for quality control
        wood_before_filter = wood_final.copy()
        leaf_before_filter = leaf_final.copy()
        initial_wood_count = len(wood_final)

        # Step 4: Apply custom continuity filter (if enabled)
        if filter_cfg['enable_continuity_filter']:
            logging.info("Applying custom continuity filter")
            try:
                cf_rad = voxel_size * filter_cfg['cf_radius_multiplier']
                wood_final, leaf_final = custom_continuity_filter(
                    wood_final, leaf_final, config, cf_rad
                )
                logging.info(f"After continuity filter - Wood points: {len(wood_final)}, Leaf points: {len(leaf_final)}")

                # Quality control: sanity check
                if qc_cfg['enable_sanity_check']:
                    min_acceptable = max(
                        qc_cfg['min_wood_points'],
                        initial_wood_count * (1 - qc_cfg['max_wood_reduction'])
                    )

                    if len(wood_final) < min_acceptable:
                        logging.warning(f"Continuity filter reduced wood points from {initial_wood_count} to {len(wood_final)}")
                        logging.warning("This indicates poor connectivity. Reverting to pre-filter state.")
                        wood_final = wood_before_filter
                        leaf_final = leaf_before_filter
                        logging.info(f"Reverted - Wood points: {len(wood_final)}, Leaf points: {len(leaf_final)}")

            except Exception as e:
                logging.error(f"Error in continuity filter: {e}")
                logging.warning("Skipping continuity filter due to error")
                wood_final = wood_before_filter
                leaf_final = leaf_before_filter

    except Exception as e:
        logging.error(f"Error in classification process: {e}")
        if 'trunk_points' in locals():
            wood_final = trunk_points
            leaf_final = get_diff(point_cloud, wood_final)
        else:
            raise

    logging.info(f"Final classification - Wood points: {len(wood_final)}, Leaf points: {len(leaf_final)}")

    # Extract Tree ID from filename
    tree_id = re.search(r'Tree (\d+)', os.path.basename(input_file))
    tree_id = int(tree_id.group(1)) if tree_id else 0

    # Prepare output data
    wood_data = np.column_stack((
        wood_final,
        np.full(len(wood_final), 2),
        np.full(len(wood_final), tree_id),
        np.full(len(wood_final), tree_id)
    ))
    leaf_data = np.column_stack((
        leaf_final,
        np.full(len(leaf_final), 1),
        np.full(len(leaf_final), tree_id),
        np.full(len(leaf_final), tree_id)
    ))
    all_data = np.vstack((wood_data, leaf_data))

    # Save to ASC file
    header = "X Y Z Classification PCA_ID Tree_ID"
    np.savetxt(output_file, all_data, fmt='%.6f %.6f %.6f %d %d %d', header=header, comments='')

    logging.info(f"Total points: {len(point_cloud)}")
    logging.info(f"Wood points: {len(wood_final)}")
    logging.info(f"Leaf points: {len(leaf_final)}")
    logging.info(f"Output saved to: {output_file}")

    return tree_id


def process_directory(config: Dict) -> List[str]:
    """
    Process all .las files in a directory.

    Parameters
    ----------
    config : dict
        Configuration dictionary

    Returns
    -------
    list
        List of successfully processed files
    """
    io_cfg = config['io']
    proc_cfg = config['processing']

    input_path = Path(io_cfg['input_path'])
    output_dir = Path(io_cfg['output_dir'])

    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all matching files
    pattern = io_cfg['file_pattern']
    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(input_path.glob(pattern))

    if not files:
        logging.warning(f"No files found matching pattern '{pattern}' in {input_path}")
        return []

    logging.info(f"Found {len(files)} file(s) to process")

    processed_files = []
    failed_files = []

    for i, input_file in enumerate(files, 1):
        # Generate output filename
        output_filename = input_file.stem + ".asc"
        output_file = output_dir / output_filename

        # Skip if output exists and skip_existing is enabled
        if proc_cfg['skip_existing'] and output_file.exists():
            logging.info(f"[{i}/{len(files)}] Skipping {input_file.name} (output already exists)")
            continue

        logging.info(f"[{i}/{len(files)}] Processing {input_file.name}")

        try:
            classify_wood_leaf(str(input_file), str(output_file), config)
            processed_files.append(str(input_file))
            logging.info(f"[{i}/{len(files)}] Successfully processed {input_file.name}")

        except Exception as e:
            logging.error(f"[{i}/{len(files)}] Failed to process {input_file.name}: {e}")
            failed_files.append(str(input_file))

            if not proc_cfg['continue_on_error']:
                logging.error("Stopping processing due to error (continue_on_error=false)")
                break

    # Summary
    logging.info("=" * 60)
    logging.info(f"Processing complete!")
    logging.info(f"Successfully processed: {len(processed_files)} file(s)")
    if failed_files:
        logging.warning(f"Failed to process: {len(failed_files)} file(s)")
        for f in failed_files:
            logging.warning(f"  - {f}")
    logging.info("=" * 60)

    return processed_files


def main():
    """Main entry point with config and command-line support."""

    # Default config file path
    config_file = "config.yaml"

    # Parse command-line arguments
    if len(sys.argv) == 1:
        # No arguments: use config.yaml
        print("No arguments provided. Using configuration from config.yaml")
        config = load_config(config_file)
        setup_logging(config)
        process_directory(config)

    elif len(sys.argv) == 2:
        # Single argument: config file path
        config_file = sys.argv[1]
        print(f"Loading configuration from {config_file}")
        config = load_config(config_file)
        setup_logging(config)
        process_directory(config)

    elif len(sys.argv) == 3:
        # Two arguments: backwards compatibility mode (input_file, output_file)
        print("Running in backwards compatibility mode (command-line arguments)")
        input_file = sys.argv[1]
        output_file = sys.argv[2]

        # Load config but override I/O paths
        try:
            config = load_config(config_file)
        except FileNotFoundError:
            print(f"Warning: {config_file} not found. Using default parameters.")
            # Create minimal default config
            config = create_default_config()

        setup_logging(config)
        classify_wood_leaf(input_file, output_file, config)

    else:
        print("Usage:")
        print("  python tlseparation_v2.py                      # Use config.yaml")
        print("  python tlseparation_v2.py <config_file>       # Use custom config")
        print("  python tlseparation_v2.py <input> <output>    # Legacy mode (single file)")
        sys.exit(1)


def create_default_config() -> Dict:
    """Create a minimal default configuration."""
    return {
        'io': {
            'chunk_size': 1000000,
        },
        'voxelization': {
            'voxel_size_multiplier': 1.5,
            'sample_size': 1000000,
        },
        'trunk_detection': {
            'base_height': 0.2,
            'k_retrace': 20,
            'knn': 50,
            'nbrs_threshold_multiplier': 3.0,
        },
        'classification': {
            'knn_list': [60, 80, 120, 170, 230],
            'gmm_nclasses': 4,
            'class_prob_threshold': 0.95,
        },
        'filtering': {
            'enable_continuity_filter': True,
            'continuity_filter_radius': None,
            'cf_radius_multiplier': 3.0,
            'graph': {
                'kpairs': 3,
                'knn': 100,
                'nbrs_threshold_step': 0.02,
            },
        },
        'quality_control': {
            'enable_sanity_check': True,
            'max_wood_reduction': 0.9,
            'min_wood_points': 100,
        },
        'logging': {
            'level': 'INFO',
            'format': '%(asctime)s - %(levelname)s - %(message)s',
            'verbose': True,
        },
        'processing': {
            'num_workers': 1,
            'skip_existing': False,
            'continue_on_error': True,
        },
    }


if __name__ == "__main__":
    main()
