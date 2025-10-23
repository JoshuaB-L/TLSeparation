import sys
import os
import numpy as np
import laspy
from tlseparation.scripts.automated_separation import large_tree_4
from tlseparation.utility import remove_duplicates, get_diff
from tlseparation.utility.shortpath import array_to_graph, extract_path_info
from tlseparation.classification.classes_reference import DefaultClass
from tlseparation.classification.path_detection import voxel_path_detection, get_base
from tlseparation.utility.filtering import class_filter
from sklearn.neighbors import NearestNeighbors
import logging
import re
import gc

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def detect_trunk(point_cloud, base_height=0.5, voxel_size=0.02):
    logging.info("Detecting trunk")
    base_mask = get_base(point_cloud, base_height)
    base_points = point_cloud[base_mask]
    
    trunk_mask = voxel_path_detection(point_cloud, voxel_size=voxel_size, 
                                      k_retrace=20, knn=50, 
                                      nbrs_threshold=voxel_size*3, verbose=True)
    trunk_points = point_cloud[trunk_mask]
    
    trunk_and_base = np.vstack((base_points, trunk_points))
    return remove_duplicates(trunk_and_base)

def custom_continuity_filter(wood, leaf, rad=0.05):
    logging.info("Applying custom continuity filter")
    arr = np.vstack((wood, leaf))
    base_id = np.argmin(arr[:, 2])

    logging.info(f"Base point ID: {base_id}")
    logging.info(f"Total points: {arr.shape[0]}")

    try:
        # Build graph with proper parameters
        # Omit graph_threshold to use default (np.inf) which accepts all edges within nbrs_threshold
        # This matches the usage in detect_main_pathways and other parts of the codebase
        G = array_to_graph(arr, base_id, 3, 100, rad, 0.02)

        # Check if graph is empty or if base_id is not in the graph
        if len(G.nodes()) == 0:
            logging.warning("Graph is empty, returning original wood and leaf")
            return wood, leaf

        # If base_id is not in the graph, find an alternative base node
        if base_id not in G.nodes():
            logging.warning(f"Base node {base_id} not in graph, finding alternative base node")
            # Use the lowest Z coordinate node that's actually in the graph
            graph_nodes = list(G.nodes())
            z_coords = arr[graph_nodes, 2]
            alternative_base = graph_nodes[np.argmin(z_coords)]
            logging.info(f"Using alternative base node: {alternative_base}")
            base_id = alternative_base

        node_ids, dist = extract_path_info(G, base_id, return_path=False)

        logging.info(f"Number of nodes: {len(node_ids)}")
        logging.info(f"Type of dist: {type(dist)}")

        # Convert to numpy arrays - note that extract_path_info returns dict_keys and dict_values
        node_ids = np.array(list(node_ids))
        dist = np.array(list(dist))

        logging.info(f"Shape of dist after conversion: {dist.shape}")

        if len(node_ids) == 0:
            logging.warning("No valid nodes found in the graph")
            return wood, leaf

    except Exception as e:
        logging.error(f"Error building graph or extracting paths: {e}")
        return wood, leaf

    # Ensure wood_id only contains valid indices
    wood_id = node_ids[(node_ids < wood.shape[0]) & (node_ids < len(dist))]

    if len(wood_id) == 0:
        logging.warning("No wood points identified")
        return wood, leaf

    nbrs = NearestNeighbors(algorithm='kd_tree', leaf_size=10, n_jobs=-1).fit(arr)

    gp = arr[wood_id]
    d = dist[wood_id]

    idbase = wood_id
    pts = gp

    e = 9999999
    e_threshold = 3

    iteration = 0
    max_iterations = 100  # Add a maximum number of iterations to prevent infinite loops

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

def classify_wood_leaf(input_file, output_file):
    logging.info(f"Processing file: {input_file}")
    
    # Read LAS file in chunks
    las = laspy.open(input_file)
    chunk_size = 1000000  # Adjust this value based on available memory
    point_cloud = []
    
    for points in las.chunk_iterator(chunk_size):
        chunk = np.vstack((points.x, points.y, points.z)).transpose()
        point_cloud.append(chunk)
    
    point_cloud = np.vstack(point_cloud)
    point_cloud = remove_duplicates(point_cloud)
    
    del chunk
    gc.collect()
    
    # Calculate recommended voxel size based on point density
    sample_size = min(1000000, point_cloud.shape[0])  # Use a sample for large point clouds
    sample_indices = np.random.choice(point_cloud.shape[0], sample_size, replace=False)
    sample_points = point_cloud[sample_indices]
    
    distances, _ = NearestNeighbors(n_neighbors=2, algorithm='ball_tree').fit(sample_points).kneighbors(sample_points)
    avg_nn_dist = np.mean(distances[:, 1])
    voxel_size = avg_nn_dist * 1.5
    logging.info(f"Calculated voxel size: {voxel_size}")
    
    del sample_points, distances
    gc.collect()
    
    knn_list = [60, 80, 120, 170, 230]
    
    # Calculate base height dynamically
    z_min = np.min(point_cloud[:, 2])
    z_max = np.max(point_cloud[:, 2])
    base_height = 0.2  # Use 20% of total height as base
    logging.info(f"Calculated base height: {base_height}")
    
    try:
        # Step 1: Detect trunk
        trunk_points = detect_trunk(point_cloud, base_height=base_height, voxel_size=voxel_size)
        logging.info(f"Number of trunk points detected: {len(trunk_points)}")
        
        # Step 2: Run large_tree_4 classification
        logging.info("Running large_tree_4 classification")
        wood_points, leaf_points = large_tree_4(point_cloud, knn_lst=knn_list, 
                                                gmm_nclasses=4, 
                                                class_prob_threshold=0.95,
                                                cont_filt=True,
                                                cf_rad=None,
                                                verbose=True)
        
        logging.info(f"Initial classification - Wood points: {len(wood_points)}, Leaf points: {len(leaf_points)}")
        
        # Step 3: Ensure trunk is classified as wood
        wood_final = np.vstack((wood_points, trunk_points))
        wood_final = remove_duplicates(wood_final)
        leaf_final = get_diff(point_cloud, wood_final)

        # Save pre-filter state for sanity checking
        wood_before_filter = wood_final.copy()
        leaf_before_filter = leaf_final.copy()
        initial_wood_count = len(wood_final)

        # Step 4: Apply custom continuity filter (optional)
        logging.info("Applying custom continuity filter")
        try:
            wood_final, leaf_final = custom_continuity_filter(wood_final, leaf_final, rad=voxel_size*3)
            logging.info(f"After continuity filter - Wood points: {len(wood_final)}, Leaf points: {len(leaf_final)}")

            # Sanity check: if continuity filter reduced wood points by more than 90% or to less than 100 points, skip it
            if len(wood_final) < max(100, initial_wood_count * 0.1):
                logging.warning(f"Continuity filter reduced wood points from {initial_wood_count} to {len(wood_final)} (>90% reduction)")
                logging.warning("This indicates a sparse graph or poor connectivity. Reverting to pre-filter state.")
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
        wood_final = trunk_points
        leaf_final = get_diff(point_cloud, wood_final)
    
    logging.info(f"Final classification - Wood points: {len(wood_final)}, Leaf points: {len(leaf_final)}")
    
    # Extract PCA_ID from filename
    pca_id = re.search(r'Tree (\d+)', os.path.basename(input_file))
    pca_id = int(pca_id.group(1)) if pca_id else 0
    
    # Prepare data for ASC file
    wood_data = np.column_stack((wood_final, np.full(len(wood_final), 2), np.full(len(wood_final), pca_id), np.full(len(wood_final), pca_id)))
    leaf_data = np.column_stack((leaf_final, np.full(len(leaf_final), 1), np.full(len(leaf_final), pca_id), np.full(len(leaf_final), pca_id)))
    all_data = np.vstack((wood_data, leaf_data))
    
    # Save results to ASC file
    header = "X Y Z Classification PCA_ID Tree_ID"
    np.savetxt(output_file, all_data, fmt='%.6f %.6f %.6f %d %d %d', header=header, comments='')
    
    logging.info(f"Total points: {len(point_cloud)}")
    logging.info(f"Wood points: {len(wood_final)}")
    logging.info(f"Leaf points: {len(leaf_final)}")
    logging.info(f"Output saved to: {output_file}")
    
    return pca_id

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python tlseparation.py <input_file> <output_file>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    classify_wood_leaf(input_file, output_file)