"""Separate pieces: stones connected at a visual-touch distance."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def pieces(P, pitch, link=1.45):
    """Label each stone with its piece (largest piece = 0). link is in source pitches."""
    pairs = cKDTree(P).query_pairs(link * pitch, output_type='ndarray')
    n = len(P)
    if len(pairs) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels)
    order = np.argsort(-sizes, kind='stable')
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return remap[labels]
