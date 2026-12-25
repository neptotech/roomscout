"""LiDAR scan segmentation: tell small isolated obstacles from walls/furniture.

A 2D LiDAR cannot tell a toy from a table leg, so we use a purely geometric
rule:

* split the scan into segments wherever consecutive points are far apart;
* a segment is a *foreign-object candidate* when it is small (bounding box
  diagonal <= max_extent) AND it stands in front of its background on both
  sides (the neighbouring beams are clearly farther away or return nothing).

Walls, beds, counters and other large furniture produce long segments and
are treated as *fixed* (10 cm rule). Everything small starts out as
*foreign* (30 cm rule). Thin furniture legs are then recognised by their
layout (furniture_legs: posts on the corners of a rectangle with open floor
between them) and moved back to the 10 cm rule; anything not matching that
pattern stays foreign.
"""
import math

import numpy as np

LABEL_INVALID = 0
LABEL_FIXED = 1
LABEL_FOREIGN = 2


def smooth_ranges(r, valid, half=2, same=0.03, need=3, dev=0.05):
    """Noise-robust ranges for clearance checks."""
    n = r.size
    if n < 2 * half + 1:
        return r
    idx = (np.arange(n)[:, None] + np.arange(-half, half + 1)[None, :]) % n
    nb = r[idx]
    nv = valid[idx]
    med = np.nanmedian(np.where(nv, nb, np.nan), axis=1)
    cnt = (nv & (np.abs(nb - med[:, None]) <= same)).sum(axis=1)
    ok = valid & (cnt >= need) & (np.abs(r - med) <= dev)
    return np.where(ok, med, r)


class ScanClassifier:
    def __init__(self, jump_base=0.06, jump_k=3.0, max_extent=0.42,
                 behind_margin=0.12, max_range_for_foreign=6.0, smooth=True):
        self.smooth = smooth
        self.jump_base = jump_base
        self.jump_k = jump_k
        self.max_extent = max_extent
        self.behind_margin = behind_margin
        self.max_range_for_foreign = max_range_for_foreign

    def classify(self, ranges, angle_min, angle_inc, range_min, range_max):
        """Return (labels, xs, ys, segments) in the sensor frame."""
        r = np.asarray(ranges, dtype=float)
        n = r.size
        ang = angle_min + np.arange(n) * angle_inc
        valid = np.isfinite(r) & (r >= range_min) & (r < range_max * 0.995)
        if self.smooth and valid.sum() > 5:
            with np.errstate(all='ignore'):
                rs = smooth_ranges(np.where(valid, r, 0.0), valid)
        else:
            rs = r
        self.xs_s = np.where(valid, rs * np.cos(ang), 0.0)
        self.ys_s = np.where(valid, rs * np.sin(ang), 0.0)
        xs = np.where(valid, r * np.cos(ang), 0.0)
        ys = np.where(valid, r * np.sin(ang), 0.0)
        labels = np.zeros(n, dtype=np.int8)
        if n < 3 or not valid.any():
            return labels, xs, ys, []

        full_circle = abs(n * angle_inc) > 2 * math.pi - 2.5 * abs(angle_inc)
        nxt = np.roll(np.arange(n), -1)
        d = np.hypot(xs - xs[nxt], ys - ys[nxt])
        rmin = np.minimum(r, r[nxt])
        thr = self.jump_base + self.jump_k * np.where(np.isfinite(rmin), rmin, 0) * abs(angle_inc)
        brk = ~(valid & valid[nxt]) | (d > thr)   # break between i and i+1
        if not full_circle:
            brk[-1] = True
        if not brk.any():
            labels[valid] = LABEL_FIXED
            return labels, xs, ys, [(np.arange(n), False)]

        start = (int(np.argmax(brk)) + 1) % n   # first index after a break
        order = (start + np.arange(n)) % n
        segments = []
        cur = []
        for i in order:
            if valid[i]:
                cur.append(i)
            if brk[i]:
                if cur:
                    segments.append(np.array(cur))
                cur = []
        if cur:
            segments.append(np.array(cur))

        out = []
        for seg in segments:
            px, py = xs[seg], ys[seg]
            extent = math.hypot(px.max() - px.min(), py.max() - py.min())
            foreign = False
            if extent <= self.max_extent and r[seg].min() < self.max_range_for_foreign:
                prev_i = (seg[0] - 1) % n
                next_i = (seg[-1] + 1) % n
                if not full_circle and (seg[0] == 0 or seg[-1] == n - 1):
                    foreign = False
                else:
                    foreign = (self._behind(r, valid, prev_i, r[seg[0]])
                               and self._behind(r, valid, next_i, r[seg[-1]]))
            labels[seg] = LABEL_FOREIGN if foreign else LABEL_FIXED
            out.append((seg, foreign))
        return labels, xs, ys, out

    def _behind(self, r, valid, j, r_edge):
        return (not valid[j]) or (r[j] > r_edge + self.behind_margin)

    @staticmethod
    def estimate_object(px, py):
        """Disc (cx, cy, radius) in the sensor frame from a foreign segment."""
        mx, my = float(np.mean(px)), float(np.mean(py))
        extent = math.hypot(float(px.max() - px.min()), float(py.max() - py.min()))
        rad = min(max(extent / 2.0 + 0.02, 0.04), 0.25)
        dist = math.hypot(mx, my) or 1e-6
        cx = mx + mx / dist * rad * 0.7
        cy = my + my / dist * rad * 0.7
        return cx, cy, rad


class ForeignObjectTracker:
    """Remembers foreign-object discs in the map frame."""

    def __init__(self, assoc_dist=0.22, confirm_hits=3, max_radius=0.25):
        self.assoc_dist = assoc_dist
        self.confirm_hits = confirm_hits
        self.max_radius = max_radius
        self.objs = []   # dicts: x, y, r, hits, fixed_votes

    def update(self, detections, fixed_points=None):
        """detections: list of (x, y, r) in map frame. fixed_points: (N,2)."""
        for (x, y, r) in detections:
            best, bd = None, 1e9
            for o in self.objs:
                dd = math.hypot(o['x'] - x, o['y'] - y)
                if dd < bd:
                    best, bd = o, dd
            if best is not None and bd < self.assoc_dist + 0.5 * best['r']:
                w = min(best['hits'], 20)
                best['x'] = (best['x'] * w + x) / (w + 1)
                best['y'] = (best['y'] * w + y) / (w + 1)
                best['r'] = min(max(best['r'], r), self.max_radius)
                best['hits'] += 1
            else:
                self.objs.append({'x': x, 'y': y, 'r': r, 'hits': 1, 'fixed_votes': 0})
        if fixed_points is not None and len(fixed_points) and self.objs:
            fp = np.asarray(fixed_points)
            for o in self.objs:
                dd = np.hypot(fp[:, 0] - o['x'], fp[:, 1] - o['y'])
                if np.count_nonzero(dd < o['r'] + 0.03) >= 3:
                    o['fixed_votes'] += 1

    def confirmed(self):
        return [(o['x'], o['y'], o['r']) for o in self.objs
                if o['hits'] >= self.confirm_hits
                and o['fixed_votes'] <= 3 * o['hits']]


def structure_mask(grid, height, width, res, min_extent=0.75, pad=0.05):
    """Cells belonging to (or within `pad` of) large occupied structures in the SLAM map: walls,
    beds, counters...
    """
    from scipy import ndimage
    g = np.asarray(grid, dtype=np.int16).reshape(height, width)
    occ = g >= 50
    if not occ.any():
        return np.zeros(g.shape, bool)
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    bridged = ndimage.binary_dilation(occ, structure=cross)
    lab, n = ndimage.label(bridged, structure=cross)
    if n == 0:
        return np.zeros(g.shape, bool)
    # extent of the raw occupied cells of each bridged component
    objs = ndimage.find_objects(np.where(occ, lab, 0))
    big = np.zeros(n + 1, bool)
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        dy = (sl[0].stop - sl[0].start - 1) * res
        dx = (sl[1].stop - sl[1].start - 1) * res
        big[i + 1] = (dx * dx + dy * dy) ** 0.5 >= min_extent
    mask = big[lab] & occ
    # pad only one cell (cell quantisation / SLAM jitter): a loose object a
    # little way from a wall must NOT be swallowed by the wall's mask
    k = max(1, int(round(pad / res)))
    return ndimage.binary_dilation(mask, structure=np.ones((2 * k + 1, 2 * k + 1)))


class StructureLookup:
    """Point queries against structure_mask() of the latest SLAM map."""

    def __init__(self):
        self.mask = None

    def update(self, grid, res, ox, oy, width, height):
        self.mask = structure_mask(grid, height, width, res)
        self.res, self.ox, self.oy, self.w, self.h = res, ox, oy, width, height

    def contains(self, xs, ys):
        xs = np.asarray(xs, float)
        out = np.zeros(xs.shape, bool)
        if self.mask is None or xs.size == 0:
            return out
        c = np.floor((xs - self.ox) / self.res).astype(int)
        r = np.floor((np.asarray(ys, float) - self.oy) / self.res).astype(int)
        k = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        out[k] = self.mask[r[k], c[k]]
        return out


class SeenMemory:
    """Short-term memory of known map cells (free or occupied)."""

    def __init__(self, res=0.05, half_size=20.0, keep=5):
        self.res = res
        self.keep = keep
        self.n = int(2 * half_size / res)
        self.x0 = self.y0 = None
        self.count = 0
        self.last = np.full((self.n, self.n), -10 ** 6, dtype=np.int32)

    @property
    def seen(self):
        return (self.count - self.last) <= self.keep

    def update(self, grid, res, ox, oy, width, height):
        g = np.asarray(grid, dtype=np.int16).reshape(height, width)
        if self.x0 is None:
            self.x0 = ox + width * res / 2 - self.n * self.res / 2
            self.y0 = oy + height * res / 2 - self.n * self.res / 2
        self.count += 1
        r, c = np.nonzero(g >= 0)
        gr = np.floor((oy + (r + 0.5) * res - self.y0) / self.res).astype(int)
        gc = np.floor((ox + (c + 0.5) * res - self.x0) / self.res).astype(int)
        k = (gr >= 0) & (gr < self.n) & (gc >= 0) & (gc < self.n)
        self.last[gr[k], gc[k]] = self.count

    def mask_for(self, res, ox, oy, width, height):
        """Seen-ever mask aligned with a map of the given geometry."""
        if self.x0 is None:
            return np.zeros((height, width), dtype=bool)
        cy = oy + (np.arange(height) + 0.5) * res
        cx = ox + (np.arange(width) + 0.5) * res
        gr = np.floor((cy - self.y0) / self.res).astype(int)
        gc = np.floor((cx - self.x0) / self.res).astype(int)
        okr = (gr >= 0) & (gr < self.n)
        okc = (gc >= 0) & (gc < self.n)
        out = np.zeros((height, width), dtype=bool)
        seen = self.seen
        sub = seen[np.clip(gr, 0, self.n - 1)][:, np.clip(gc, 0, self.n - 1)]
        out[:] = sub & okr[:, None] & okc[None, :]
        return out


class ForeignGrid:
    """Sparse map-frame grid of LiDAR hits that belong to foreign segments."""

    def __init__(self, res=0.05, confirm_hits=3):
        self.res = res
        self.confirm_hits = confirm_hits
        self.foreign = {}
        self.fixed = {}
        self.sum = {}            # running sum of hit positions per cell

    def _keys(self, px, py):
        ix = np.floor(np.asarray(px) / self.res).astype(np.int64)
        iy = np.floor(np.asarray(py) / self.res).astype(np.int64)
        return set(zip(ix.tolist(), iy.tolist()))   # one vote per scan

    def update(self, foreign_xy, fixed_xy):
        if foreign_xy is not None and len(foreign_xy):
            ix = np.floor(foreign_xy[:, 0] / self.res).astype(np.int64)
            iy = np.floor(foreign_xy[:, 1] / self.res).astype(np.int64)
            seen = set()
            for k, x, y in zip(zip(ix.tolist(), iy.tolist()), foreign_xy[:, 0], foreign_xy[:, 1]):
                s = self.sum.get(k)
                self.sum[k] = (x, y, 1) if s is None else (s[0] + x, s[1] + y, s[2] + 1)
                if k not in seen:             # one vote per scan
                    seen.add(k)
                    self.foreign[k] = self.foreign.get(k, 0) + 1
        if fixed_xy is not None and len(fixed_xy) and self.foreign:
            for k in self._keys(fixed_xy[:, 0], fixed_xy[:, 1]):
                if k in self.foreign:
                    self.fixed[k] = self.fixed.get(k, 0) + 1

    def cells(self):
        """Confirmed foreign cells as an (N, 2) array (map frame): the MEAN of the LiDAR hits in
        each cell, i.e. where the object surface really is, not the cell centre (worth up to
        2.5 cm in tight gaps).
        """
        out = [k for k, n in self.foreign.items()
               if n >= self.confirm_hits and self.fixed.get(k, 0) <= 3 * n]
        if not out:
            return np.zeros((0, 2))
        a = np.array([(self.sum[k][0] / self.sum[k][2], self.sum[k][1] / self.sum[k][2])
                      if k in self.sum else ((k[0] + 0.5) * self.res, (k[1] + 0.5) * self.res)
                      for k in out], dtype=float)
        return a

    def blobs(self, link=0.12, cells=None):
        """Group confirmed cells into objects: list of (x, y, radius) for display."""
        c = self.cells() if cells is None else cells
        if not len(c):
            return []
        n = len(c)
        lab = -np.ones(n, dtype=int)
        k = 0
        for i in range(n):
            if lab[i] >= 0:
                continue
            stack = [i]
            lab[i] = k
            while stack:
                j = stack.pop()
                d = np.hypot(c[:, 0] - c[j, 0], c[:, 1] - c[j, 1])
                for m in np.nonzero((d <= link) & (lab < 0))[0]:
                    lab[m] = k
                    stack.append(m)
            k += 1
        out = []
        for q in range(k):
            pts = c[lab == q]
            cx, cy = pts.mean(axis=0)
            r = float(np.max(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))) + self.res * 0.7
            out.append((float(cx), float(cy), r))
        return out


def furniture_legs(points, thin_r=0.03, max_cells=4, side=(0.12, 1.3), max_cos=0.2,
                   link=0.07, is_free=None, is_open=None, side3=0.65, ring=0.12):
    """Find furniture legs among the remembered 'loose object' hits."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) < 3:
        return np.zeros((0, 2))
    from scipy.spatial import cKDTree
    parent = list(range(len(pts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in cKDTree(pts).query_pairs(link):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for i in range(len(pts)):
        groups.setdefault(find(i), []).append(i)
    tree = cKDTree(pts)
    posts = []
    for idx in groups.values():
        g = pts[idx]
        c = g.mean(axis=0)
        if len(idx) <= max_cells and float(np.max(np.hypot(*(g - c).T))) <= thin_r \
                and len(tree.query_ball_point(c, ring)) == len(idx):
            posts.append(c)
    if len(posts) < 3:
        return np.zeros((0, 2))
    P = np.array(posts)
    n = len(P)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    ok = (D >= side[0]) & (D <= side[1])
    legs = set()
    for a in range(n):
        nb = np.nonzero(ok[a])[0]
        for ii in range(len(nb)):
            for jj in range(ii + 1, len(nb)):
                b, c = nb[ii], nb[jj]
                u, v = P[b] - P[a], P[c] - P[a]
                cos = abs(float(u @ v)) / (D[a, b] * D[a, c])
                if cos > max_cos:
                    continue
                if is_open is not None:
                    m1, m2 = 0.5 * (P[a] + P[b]), 0.5 * (P[a] + P[c])
                    if not (is_open(m1[0], m1[1]) and is_open(m2[0], m2[1])):
                        continue
                q = P[b] + P[c] - P[a]                     # predicted 4th corner
                fourth = np.min(np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])) < 0.06
                if not fourth and (max(D[a, b], D[a, c]) > side3 or
                                   (is_free is not None and is_free(q[0], q[1]))):
                    continue
                legs.update((a, int(b), int(c)))
    return P[sorted(legs)] if legs else np.zeros((0, 2))


def grid_free_fn(grid, res, ox, oy, w, h):
    """is_free(x, y): the SLAM map shows observed free floor in the whole 3x3 cell block around
    (x, y) (a leg there would have been drawn occupied).
    """
    g = np.asarray(grid, dtype=np.int16).reshape(h, w)

    def is_free(x, y):
        c = int(math.floor((x - ox) / res))
        r = int(math.floor((y - oy) / res))
        if r < 1 or c < 1 or r >= h - 1 or c >= w - 1:
            return False
        blk = g[r - 1:r + 2, c - 1:c + 2]
        return bool(((blk >= 0) & (blk < 50)).all())
    return is_free


def grid_open_fn(grid, res, ox, oy, w, h):
    """is_open(x, y): the SLAM cell at (x, y) is mapped free floor."""
    g = np.asarray(grid, dtype=np.int16).reshape(h, w)

    def is_open(x, y):
        c = int(math.floor((x - ox) / res))
        r = int(math.floor((y - oy) / res))
        return 0 <= r < h and 0 <= c < w and 0 <= g[r, c] < 50
    return is_open


def near_any(xs, ys, centres, radius):
    """Boolean mask: points within `radius` of any of `centres` (N, 2)."""
    xs = np.asarray(xs, float)
    out = np.zeros(xs.shape, bool)
    if len(centres) == 0 or xs.size == 0:
        return out
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.asarray(centres)).query(np.stack([xs, np.asarray(ys, float)], 1))
    return d <= radius
