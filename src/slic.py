import numpy as np
from skimage.color import rgb2gray
from skimage.segmentation import slic

NUM_SUPERPIXELS = 50
SLIC_COMPACTNESS = 10


def create_superpixels(image: np.ndarray, n_segments: int = NUM_SUPERPIXELS, compactness: int = SLIC_COMPACTNESS):
    """Segment a 128x128 RGB image into contiguous SLIC superpixels (start_label=0).

    Accepts RGB arrays in either [0, 1] or [-1, 1] float32 range.
    """
    image_01 = (image + 1.0) / 2.0 if image.min() < 0.0 else image
    return slic(
        image_01,
        n_segments=n_segments,
        compactness=compactness,
        start_label=0,
    )


def extract_rag_topology_and_features(image_01: np.ndarray, segments: np.ndarray, include_texture_node: bool = True):
    """Extract 4-connected undirected RAG edges and 3-D [R,G,B] or 4-D [R,G,B,Std(Gray)] node features."""
    num_nodes = int(segments.max()) + 1
    gray = rgb2gray(image_01).astype(np.float32)

    node_feats = []
    mean_rgb = np.zeros((num_nodes, 3), dtype=np.float32)
    for sid in range(num_nodes):
        mask = segments == sid
        rgb_vals = image_01[mask]
        c_mean = rgb_vals.mean(axis=0).astype(np.float32)
        mean_rgb[sid] = c_mean
        if include_texture_node:
            t_std = np.float32(np.std(gray[mask]))
            node_feats.append([c_mean[0], c_mean[1], c_mean[2], t_std])
        else:
            node_feats.append([c_mean[0], c_mean[1], c_mean[2]])

    # 4-connected pixel boundary adjacency
    undirected_edges = set()
    h_diff = segments[:, :-1] != segments[:, 1:]
    for u, v in zip(segments[:, :-1][h_diff], segments[:, 1:][h_diff]):
        a, b = (int(u), int(v)) if u < v else (int(v), int(u))
        undirected_edges.add((a, b))

    v_diff = segments[:-1, :] != segments[1:, :]
    for u, v in zip(segments[:-1, :][v_diff], segments[1:, :][v_diff]):
        a, b = (int(u), int(v)) if u < v else (int(v), int(u))
        undirected_edges.add((a, b))

    sorted_edges = sorted(undirected_edges)
    return np.asarray(node_feats, dtype=np.float32), mean_rgb, sorted_edges


def calibrate_median_sigma_c(train_graphs_rgb_and_edges) -> float:
    """Compute leakage-free median Euclidean RGB distance across all undirected training RAG edges."""
    dists = []
    for mean_rgb, undirected_edges in train_graphs_rgb_and_edges:
        for i, j in undirected_edges:
            dists.append(float(np.linalg.norm(mean_rgb[i] - mean_rgb[j])))
    return float(np.median(np.asarray(dists, dtype=np.float64)))
