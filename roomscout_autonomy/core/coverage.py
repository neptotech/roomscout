"""Coverage estimate from the SLAM grid alone (no ground truth).

  explored   = known free cells
  unexplored = unknown cells in pockets that touch known free space but do
               not touch the map border (holes inside the room). Unknown
               regions sealed off by occupied cells (inside furniture) and
               the unknown outside the walls do not count.
  coverage   = explored / (explored + unexplored)
"""
import numpy as np
from scipy import ndimage


def coverage(data, width, height, res):
    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    unk = g < 0
    free = (g >= 0) & (g < 50)
    n_free = int(free.sum())
    if n_free == 0:
        return 0.0, 0.0, 0.0
    lab, n = ndimage.label(unk, structure=np.ones((3, 3)))
    if n == 0:
        return 1.0, n_free * res * res, 0.0
    border = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    touches_free = np.unique(lab[ndimage.binary_dilation(free, structure=np.ones((3, 3))) & unk])
    holes = np.setdiff1d(touches_free, np.append(border, 0))
    n_hole = int(np.isin(lab, holes).sum()) if holes.size else 0
    cov = n_free / float(n_free + n_hole)
    return cov, n_free * res * res, n_hole * res * res
