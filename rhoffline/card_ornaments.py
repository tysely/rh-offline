"""Propose ornament ownership on a recovered card from a visually counted number of pieces."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree


def partition(points, count):
    """Cut the Euclidean spanning tree only where one distance separates the groups."""
    p = np.asarray(points, float)
    n = len(p)
    if not 1 < count < n or not np.isfinite(p).all() or len(np.unique(p, axis=0)) != n:
        raise ValueError('need distinct finite centres and a piece count between 2 and N-1')
    if np.linalg.matrix_rank(p-p[0]) == 1:
        order = np.argsort(p[:, np.ptp(p, axis=0).argmax()])
        a, b = order[:-1], order[1:]
    else:
        tri = Delaunay(p).simplices
        edges = np.stack([tri, np.roll(tri, 1, axis=1)], axis=-1).reshape(-1, 2)
        a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    graph = coo_matrix((np.linalg.norm(p[a]-p[b], axis=1), (a,b)), shape=(n,n))
    tree = minimum_spanning_tree(graph).tocoo()
    if tree.nnz != n-1:
        raise ValueError('incomplete spanning tree')
    low, high = np.sort(tree.data)[n-count-1:n-count+1]
    if np.isclose(low, high):
        raise ValueError('ambiguous split at equal distances')
    tree.data[tree.data >= high] = 0
    tree.eliminate_zeros()
    groups, labels = connected_components(tree, directed=False)
    if groups != count:
        raise ValueError('unexpected group count')
    return labels, float(low), float(high)


def export(root, count):
    with (root/'source_centres.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate source ids')
    p = np.array([[float(r['x_px']),float(r['y_px'])] for r in rows])
    labels, low, high = partition(p, count)
    info = json.loads((root/'recovery.json').read_text())
    left, top, right, bottom = info['panel_ltrb_px']
    im = Image.new('RGB', (right-left, bottom-top), '#202329')
    draw = ImageDraw.Draw(im)
    radius = info['equivalent_dot_diameter_px']/2
    with (root/'ornaments.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_id','ornament','x_px','y_px','colour'])
        for r,(x,y),k in zip(rows,p,labels):
            writer.writerow([r['id'],k,x,y,r['colour']])
            x,y = x-left,y-top
            draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill=f'hsl({k*137%360},80%,70%)')
    im.save(root/'ornaments.png')
    print(f'Proposed groups {np.bincount(labels).tolist()}, link interval [{low:.4f}, {high:.4f}) px. Inspect ornaments.png.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('count',type=int)
    args = parser.parse_args()
    export(args.folder,args.count)
