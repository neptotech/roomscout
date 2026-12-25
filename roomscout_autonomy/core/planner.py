"""Occupancy-grid planning and frontier selection (no Nav2 needed).

Cells are classified from the SLAM map:
  occupied: value >= 50, unknown: value < 0, free: otherwise.

The robot is planned as a circle of radius R=0.12 m about base_footprint
(its spin radius is 0.14 m, the margins cover the difference), and the
centre must keep these distances:

  soft (preferred) : wall/furniture >= R + 0.10 + fixed_margin
                     foreign object >= R + 0.30 + foreign_margin
  hard (never)     : wall/furniture >= R + 0.10 + 0.02
                     foreign object >= R + 0.30 + 0.02
(foreign distances are measured to the actual LiDAR hit cells of objects)

Goals are only chosen in soft cells. Hard-but-not-soft cells are allowed
on the way at a high cost, and anything worse is only allowed right
around the robot (so it can escape if it ever ends up too close).
"""
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from . import robot as R


class GridInfo:
    def __init__(self, res, ox, oy, width, height):
        self.res = float(res)
        self.ox = float(ox)
        self.oy = float(oy)
        self.w = int(width)
        self.h = int(height)

    def to_cell(self, x, y):
        return (int(math.floor((y - self.oy) / self.res)),
                int(math.floor((x - self.ox) / self.res)))

    def to_world(self, row, col):
        return (self.ox + (col + 0.5) * self.res, self.oy + (row + 0.5) * self.res)

    def inside(self, row, col):
        return 0 <= row < self.h and 0 <= col < self.w


class PlanResult:
    def __init__(self):
        self.goal = None          # (x, y)
        self.target = None        # frontier point the goal looks at
        self.path = []            # list of (x, y)
        self.narrow = []          # per path point: True = lined-up-only cell
        self.target_size = 0      # unknown cells the chosen viewpoint should reveal
        self.best_gain_m2 = 0.0
        self.candidates = 0
        self.diag = ''
        self.frontier_cells = 0
        self.reachable_frontiers = 0
        self.clusters = []        # list of (x, y, size, reachable)
        self.reason = ''
        self.gap = None           # (x, y) mouth of a near-passable gap being re-checked
        self.tour = []            # planned viewpoints in visiting order (first = goal)
        self.mode = 'normal'      # normal | gap check | cleanup


class GridPlanner:
    def __init__(self, plan_radius=0.12, fixed_margin=0.045, foreign_margin=0.05,
                 unknown_clear=0.10, min_frontier=8, sense_radius=1.4,
                 escape_radius=0.45, prefer_dist=0.25, dist_weight=1.0,
                 approach_weight=3.0, min_unknown_blob=6, max_clusters=12,
                 pass_margin=0.03, narrow_cost=15.0, min_gain=10, max_candidates=500,
                 n_rays=360, view_range=6.0, ray_cap=40, gain_scale=1.0,
                 foreign_need_support=True, cover_range=3.5, n_cover_rays=540,
                 max_stops=10, keep_min=6, look_range=1.5, look_min_views=2,
                 stop_sep=0.4, gap_min_gain=30):
        # Planning radius: between the half-width (0.092) and the spin radius (0.140).
        self.R = plan_radius
        self.fixed_soft = self.R + R.CLEAR_FIXED + fixed_margin
        self.fixed_hard = self.R + R.CLEAR_FIXED + 0.02
        self.foreign_soft = self.R + R.CLEAR_FOREIGN + foreign_margin
        self.foreign_hard = self.R + R.CLEAR_FOREIGN + 0.02
        self.pass_margin = pass_margin
        self.fixed_pass = R.FOOT_YMAX + R.CLEAR_FIXED + pass_margin
        self.foreign_pass = R.FOOT_YMAX + R.CLEAR_FOREIGN + pass_margin
        self.unknown_clear = unknown_clear
        self.min_frontier = min_frontier
        self.sense_radius = sense_radius
        self.escape_radius = escape_radius
        self.prefer_dist = prefer_dist
        self.dist_weight = dist_weight
        self.approach_weight = approach_weight
        self.min_unknown_blob = min_unknown_blob
        self.max_clusters = max_clusters
        self.narrow_cost = narrow_cost
        self.min_gain = min_gain
        self.max_candidates = max_candidates
        self.n_rays = n_rays
        self.view_range = view_range
        self.ray_cap = ray_cap
        self.gain_scale = gain_scale
        self.foreign_need_support = foreign_need_support
        self.cover_range = cover_range
        self.n_cover_rays = n_cover_rays
        self.max_stops = max_stops
        self.stop_sep = stop_sep
        self.gap_min_gain = gap_min_gain
        self.keep_min = keep_min
        self.look_range = look_range
        self.look_min_views = look_min_views
        self.last_tour = []
        self.last = None   # cached layers for path checks

    # ------------------------------------------------------------------ layers
    def build_layers(self, grid, info, foreign_cells, closed_passages=None, seen=None,
                     extra_fixed=None):
        grid = np.asarray(grid, dtype=np.int16).reshape(info.h, info.w)
        occ = grid >= 50
        # recognised furniture legs are fixed obstacles even where the 5 cm SLAM
        # map has not (yet) drawn the thin post
        if extra_fixed is not None and len(extra_fixed):
            ef = np.asarray(extra_fixed, float).reshape(-1, 2)
            cc = np.floor((ef[:, 0] - info.ox) / info.res).astype(int)
            rr = np.floor((ef[:, 1] - info.oy) / info.res).astype(int)
            k = (rr >= 0) & (rr < info.h) & (cc >= 0) & (cc < info.w)
            occ = occ.copy()
            occ[rr[k], cc[k]] = True
        unk_raw = grid < 0
        # SLAM leaves single unknown specks inside mapped space that blink
        # from update to update; they are not worth exploring
        lab_u, n_u = ndimage.label(unk_raw, structure=np.ones((3, 3)))
        if n_u:
            sizes = np.bincount(lab_u.ravel())
            small = sizes < self.min_unknown_blob
            small[0] = False
            speck = small[lab_u]
        else:
            speck = np.zeros(grid.shape, bool)
        unk = unk_raw & ~speck
        seen_hidden = 0
        if seen is not None and seen.shape == unk.shape:
            seen_hidden = int((unk & seen).sum())
            unk &= ~seen          # blinking cells that were seen a moment ago
        free = ~occ & ~unk_raw
        free_or_speck = free | speck
        res = info.res
        if occ.any():
            d_occ = ndimage.distance_transform_edt(~occ) * res - 0.5 * res
        else:
            d_occ = np.full(grid.shape, 99.0)
        if unk.any():
            d_unk = ndimage.distance_transform_edt(~unk) * res
        else:
            d_unk = np.full(grid.shape, 99.0)
        # distance to confirmed foreign-object cells (from the LiDAR hits),
        # ignoring hits that sit on large structures (walls, furniture)
        from .perception import structure_mask
        struct = structure_mask(grid, info.h, info.w, res)
        fmask = np.zeros(grid.shape, bool)
        fc = np.asarray(foreign_cells).reshape(-1, 2)
        if fc.size:
            cc = np.floor((fc[:, 0] - info.ox) / res).astype(int)
            rr = np.floor((fc[:, 1] - info.oy) / res).astype(int)
            k = (rr >= 0) & (rr < info.h) & (cc >= 0) & (cc < info.w)
            fmask[rr[k], cc[k]] = True
        fmask &= ~struct
        n_f = int(fmask.sum())
        support = ndimage.binary_dilation(occ | unk_raw, structure=np.ones((5, 5)))
        if self.foreign_need_support:
            fmask &= support
        foreign_dropped = n_f - int(fmask.sum())
        if fmask.any():
            from scipy.spatial import cKDTree
            pts = fc[k][fmask[rr[k], cc[k]]]
            ys_, xs_ = np.mgrid[0:info.h, 0:info.w]
            q = np.stack([info.ox + (xs_.ravel() + 0.5) * res,
                          info.oy + (ys_.ravel() + 0.5) * res], 1)
            d_obj = cKDTree(pts).query(q, distance_upper_bound=1.5)[0]
            d_obj = np.minimum(d_obj, 99.0).reshape(grid.shape)
        else:
            d_obj = np.full(grid.shape, 99.0)
        obj_soft = d_obj - self.foreign_soft
        obj_hard = d_obj - self.foreign_hard
        hard_ok = free_or_speck & (d_occ >= self.fixed_hard) & (obj_hard >= 0)
        soft_ok = (free_or_speck & (d_occ >= self.fixed_soft) & (obj_soft >= 0)
                   & (d_unk >= self.unknown_clear))
        # cost: 1 in open space, rising near obstacles so paths stay centred
        near = np.clip((self.fixed_soft + self.prefer_dist - d_occ) / self.prefer_dist, 0, 1)
        near_o = np.clip((self.prefer_dist - obj_soft) / self.prefer_dist, 0, 1)
        cost = 1.0 + 4.0 * np.maximum(near, near_o)
        s_fix = d_occ + 0.5 * res - self.fixed_pass
        s_obj = d_obj - self.foreign_pass
        pass_ok = (free_or_speck & (s_fix >= -0.5 * res) & (s_obj >= -0.5 * res)
                   & (s_fix + s_obj >= 0) & ~hard_ok)
        # narrow passages the robot already failed to get through stay closed
        for (bx, by, br) in (closed_passages or []):
            r0, c0 = info.to_cell(bx - br, by - br)
            r1, c1 = info.to_cell(bx + br, by + br)
            r0, c0 = max(r0, 0), max(c0, 0)
            r1, c1 = min(r1 + 1, info.h), min(c1 + 1, info.w)
            if r0 < r1 and c0 < c1:
                cy = info.oy + (np.arange(r0, r1) + 0.5) * res
                cx = info.ox + (np.arange(c0, c1) + 0.5) * res
                pass_ok[r0:r1, c0:c1] &= np.hypot(cx[None, :] - bx, cy[:, None] - by) > br
        cost = np.where(soft_ok, cost, np.where(hard_ok, 25.0,
                                                np.where(pass_ok, 25.0 * self.narrow_cost,
                                                         400.0)))
        self.last = dict(grid=grid, info=info, occ=occ, unk=unk, free=free, foreign=fmask,
                         seen_hidden=seen_hidden, foreign_kept=int(fmask.sum()),
                         foreign_dropped=foreign_dropped,
                         d_occ=d_occ, hard_ok=hard_ok, soft_ok=soft_ok, pass_ok=pass_ok,
                         cost=cost)
        return self.last

    # ---------------------------------------------------------------- dijkstra
    def _graph(self, passable, cost, res):
        h, w = passable.shape
        idx = -np.ones((h, w), dtype=np.int64)
        cells = np.flatnonzero(passable.ravel())
        idx.ravel()[cells] = np.arange(cells.size)
        rows, cols, wts = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            # pair cell (r, c) with (r + dr, c + dc); dr is never negative
            sa = (slice(0, h - dr), slice(max(0, -dc), w - max(0, dc)))
            sb = (slice(dr, h), slice(max(0, dc), w - max(0, -dc)))
            both = passable[sa] & passable[sb]
            ia, ib = idx[sa][both], idx[sb][both]
            ca, cb = cost[sa][both], cost[sb][both]
            step = res * (math.sqrt(2) if dr and dc else 1.0)
            wt = step * 0.5 * (ca + cb)
            rows += [ia, ib]
            cols += [ib, ia]
            wts += [wt, wt]
        n = cells.size
        if n == 0:
            return idx, cells, None
        g = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n, n))
        return idx, cells, g

    def search(self, layers, start_xy):
        info = layers['info']
        sr, sc = info.to_cell(*start_xy)
        if not info.inside(sr, sc):
            return None
        h, w = layers['free'].shape
        rr, cc = np.ogrid[0:h, 0:w]
        near_start = (rr - sr) ** 2 + (cc - sc) ** 2 <= (self.escape_radius / info.res) ** 2
        passable = layers['hard_ok'] | layers['pass_ok'] | (near_start & ~layers['occ'])
        passable[sr, sc] = True
        idx, cells, g = self._graph(passable, layers['cost'], info.res)
        if g is None:
            return None
        s = idx[sr, sc]
        dist, pred = dijkstra(g, directed=True, indices=int(s), return_predecessors=True)
        dgrid = np.full((h, w), np.inf)
        dgrid.ravel()[cells] = dist
        return dict(idx=idx, cells=cells, pred=pred, dist=dgrid, start=(sr, sc), w=w,
                    passable=passable, s=int(s))

    def extract_path(self, search, goal_rc):
        idx, cells, pred = search['idx'], search['cells'], search['pred']
        w = search['w']
        node = idx[goal_rc]
        if node < 0 or not np.isfinite(search['dist'][goal_rc]):
            return []
        out = []
        while node >= 0:
            flat = cells[node]
            out.append((flat // w, flat % w))
            node = pred[node]
        out.reverse()
        return out

    # --------------------------------------------------------------- frontiers
    def frontiers(self, layers, blacklist):
        info = layers['info']
        fr = layers['free'] & ndimage.binary_dilation(layers['unk'], structure=np.ones((3, 3)))
        # ignore frontiers that touch only wall-hugging pixels inside obstacles
        if blacklist:
            h, w = fr.shape
            for (bx, by, br) in blacklist:
                r0, c0 = info.to_cell(bx - br, by - br)
                r1, c1 = info.to_cell(bx + br, by + br)
                r0, c0 = max(r0, 0), max(c0, 0)
                r1, c1 = min(r1 + 1, h), min(c1 + 1, w)
                if r0 >= r1 or c0 >= c1:
                    continue
                cy = info.oy + (np.arange(r0, r1) + 0.5) * info.res
                cx = info.ox + (np.arange(c0, c1) + 0.5) * info.res
                m = np.hypot(cx[None, :] - bx, cy[:, None] - by) <= br
                fr[r0:r1, c0:c1] &= ~m
        lab, n = ndimage.label(fr, structure=np.ones((3, 3)))
        return fr, lab, n

    def gain_at(self, xy):
        """View gain (cells) at a world point on the last map, 0 if unknown."""
        if self.last is None:
            return 0.0
        info = self.last['info']
        r, c = info.to_cell(*xy)
        if not info.inside(r, c):
            return 0.0
        return float(self.view_gain(self.last, np.array([[r, c]]))[0])

    def frontier_near(self, xy, radius=0.3):
        """True if the last frontier mask has a cell within radius of xy."""
        if self.last is None or 'frontier' not in self.last:
            return False
        info = self.last['info']
        fr = self.last['frontier']
        r0, c0 = info.to_cell(xy[0] - radius, xy[1] - radius)
        r1, c1 = info.to_cell(xy[0] + radius, xy[1] + radius)
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1 + 1, info.h), min(c1 + 1, info.w)
        return r0 < r1 and c0 < c1 and bool(fr[r0:r1, c0:c1].any())

    def plan(self, grid, info, robot_xy, foreign_cells, blacklist,
             keep_goal=None, keep_target=None, closed_passages=None, seen=None,
             endgame=None, observed=None, extra_fixed=None):
        """Coverage planning: unseen floor cells are the targets, viewpoints are spin-safe
        legal cells, a greedy set cover picks the fewest viewpoints that map every target a
        real scan could map, and an exact shortest tour orders them. The robot drives to the
        first one and keeps it while it is still useful.
        """
        res = PlanResult()
        args = dict(grid=grid, info=info, robot_xy=robot_xy, foreign_cells=foreign_cells,
                    blacklist=blacklist, closed_passages=closed_passages, seen=seen,
                    observed=observed, extra_fixed=extra_fixed)
        layers = self.build_layers(grid, info, foreign_cells, closed_passages, seen,
                                   extra_fixed)
        search = self.search(layers, robot_xy)
        if search is None:
            res.reason = 'robot outside map'
            return res, layers
        fr, lab, n = self.frontiers(layers, blacklist)
        layers['frontier'] = fr
        res.frontier_cells = int(fr.sum())
        if n:
            sizes = ndimage.sum(fr, lab, index=np.arange(1, n + 1))
            cents = ndimage.center_of_mass(fr, lab, index=np.arange(1, n + 1))
            for k in range(n):
                if sizes[k] >= self.min_frontier:
                    wx, wy = info.to_world(*cents[k])
                    res.clusters.append((wx, wy, int(sizes[k]), True))
                    res.reachable_frontiers += 1
        # ---- targets: unknown floor the robot has NOT already had a good look at
        targets = layers['unk'].copy()
        looked = 0
        if observed:
            lk = self.looked_at(layers, observed) & targets
            looked = int(lk.sum())
            targets &= ~lk
        layers['targets'] = targets
        dist = search['dist']
        # ---- stay committed to the current goal while it still maps something
        if keep_goal is not None:
            gr, gc = info.to_cell(*keep_goal)
            if (info.inside(gr, gc) and layers['hard_ok'][gr, gc]
                    and np.isfinite(dist[gr, gc])):
                kg = self.cover_gain(layers, np.array([[gr, gc]]), targets)[0]
                if kg >= self.keep_min:
                    cells = self.extract_path(search, (gr, gc))
                    if cells:
                        res.goal = keep_goal
                        res.target = keep_goal
                        res.path = [info.to_world(r, c) for (r, c) in cells]
                        res.narrow = [bool(layers['pass_ok'][r, c]) for (r, c) in cells]
                        res.target_size = -1
                        res.reachable_frontiers = -1
                        res.tour = list(self.last_tour or [])
                        return res, layers
        # ---- candidate viewpoints: reachable cells where the robot may stand & spin
        cand = layers['soft_ok'] & np.isfinite(dist)
        cand[1::2, :] = False
        cand[:, 1::2] = False
        if blacklist:
            for (bx, by, br) in blacklist:
                r0, c0 = info.to_cell(bx - br, by - br)
                r1, c1 = info.to_cell(bx + br, by + br)
                r0, c0 = max(r0, 0), max(c0, 0)
                r1, c1 = min(r1 + 1, info.h), min(c1 + 1, info.w)
                if r0 >= r1 or c0 >= c1:
                    continue
                cy = info.oy + (np.arange(r0, r1) + 0.5) * info.res
                cx = info.ox + (np.arange(c0, c1) + 0.5) * info.res
                cand[r0:r1, c0:c1] &= np.hypot(cx[None, :] - bx, cy[:, None] - by) > br
        rc = np.argwhere(cand)
        if len(rc) > self.max_candidates:
            step = int(np.ceil(len(rc) / self.max_candidates))
            rc = rc[::step]
        diag = ('unknown %d cells (%d hidden as recently seen, %d already looked at), '
                'object cells %d (%d dropped off clear floor), %d reachable candidates' % (
                    int(layers['unk'].sum()), int(layers.get('seen_hidden', 0)), looked,
                    layers.get('foreign_kept', 0), layers.get('foreign_dropped', 0), len(rc)))
        res.candidates = len(rc)
        if len(rc) == 0:
            res.reason = 'no reachable frontier'
            res.diag = diag
            self.last_tour = []
            if endgame is not None:
                return self._endgame(res, layers, search, args, endgame, rc, None, None)
            return res, layers
        cand_idx, tgt = self.cover_pairs(layers, rc, targets)
        gain = np.bincount(cand_idx, minlength=len(rc)).astype(float)
        cost = dist[rc[:, 0], rc[:, 1]]
        n_cov = int(np.unique(tgt).size)
        diag += (', targets %d (%d visible from some legal spot, %d from none), '
                 'best view %d cells (need %d)' % (
                     int(targets.sum()), n_cov, int(targets.sum()) - n_cov,
                     int(gain.max()) if len(gain) else 0, self.min_gain))
        res.diag = diag
        stops = self._set_cover(cand_idx, tgt, gain, cost, rc)
        if not stops:
            res.reason = 'no reachable frontier'
            self.last_tour = []
            if endgame is not None:
                return self._endgame(res, layers, search, args, endgame, rc, gain, cost)
            return res, layers
        order = self._order_tour(search, rc, stops)
        first = order[0]
        self.last_tour = [info.to_world(int(rc[j, 0]), int(rc[j, 1])) for j in order]
        res.tour = list(self.last_tour)
        res.best_gain_m2 = float(gain[first]) * info.res * info.res
        res.diag += ', tour of %d stops' % len(order)
        self._set_path(res, layers, search, (int(rc[first, 0]), int(rc[first, 1])),
                       int(gain[first]))
        return res, layers

    # ------------------------------------------------------- coverage model
    def _rays(self, res, max_range, n_rays):
        key = (res, max_range, n_rays)
        if self.__dict__.get('_ray_key') != key:
            steps = np.arange(3, int(max_range / res) + 1)
            ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
            self._ray_cache = (np.rint(np.sin(ang)[:, None] * steps[None, :]).astype(np.int32),
                               np.rint(np.cos(ang)[:, None] * steps[None, :]).astype(np.int32))
            self._ray_key = key
        return self._ray_cache

    def cover_pairs(self, layers, rc, targets, max_range=None):
        """(candidate index, target cell) pairs: target cells a scan taken at each candidate
        would actually map.
        """
        if 'occ_block' not in layers:
            layers['occ_block'] = ndimage.binary_dilation(
                layers['occ'] | layers['foreign'], structure=np.ones((3, 3)))
        occ = layers['occ_block']
        unk = layers['unk']
        h, w = occ.shape
        dr, dc = self._rays(layers['info'].res, max_range or self.cover_range,
                            self.n_cover_rays)
        out_c, out_t = [], []
        for i0 in range(0, len(rc), 48):
            blk = rc[i0:i0 + 48]
            rr = blk[:, 0, None, None] + dr[None]
            cc = blk[:, 1, None, None] + dc[None]
            inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            rr = np.clip(rr, 0, h - 1)
            cc = np.clip(cc, 0, w - 1)
            alive = np.cumsum(occ[rr, cc] | ~inside, axis=2) == 0
            u = unk[rr, cc] & alive
            u &= np.cumsum(u, axis=2) <= self.ray_cap
            u &= targets[rr, cc]
            b, _, _ = np.nonzero(u)
            key = b.astype(np.int64) * (h * w) + rr[u].astype(np.int64) * w + cc[u]
            key = np.unique(key)
            out_c.append(key // (h * w) + i0)
            out_t.append(key % (h * w))
        if not out_c:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(out_c), np.concatenate(out_t)

    def cover_gain(self, layers, rc, targets):
        ci, _ = self.cover_pairs(layers, rc, targets)
        return np.bincount(ci, minlength=len(rc))

    def looked_at(self, layers, points):
        """Unknown cells the robot already had a clear, close look at (from at least
        `look_min_views` places it actually stood at, within `look_range`) and that are STILL
        unknown: SLAM cannot map them (map-cell edges, grazing slivers).
        """
        info = layers['info']
        pts = []
        for p in points:
            r, c = info.to_cell(p[0], p[1])
            if info.inside(r, c):
                pts.append((r, c))
        if not pts:
            return np.zeros(layers['unk'].shape, bool)
        pts = np.unique(np.array(pts), axis=0)
        ci, t = self.cover_pairs(layers, pts, layers['unk'], max_range=self.look_range)
        cnt = np.bincount(t, minlength=layers['unk'].size)
        return (cnt >= self.look_min_views).reshape(layers['unk'].shape)

    def _set_cover(self, cand_idx, tgt, gain, cost, rc):
        """Greedy set cover (within (1 - 1/e) of the best possible): repeatedly take the
        viewpoint that maps the most still-uncovered target cells (path length only breaks
        near-ties), until no viewpoint adds `min_gain` cells or `max_stops` are chosen.
        """
        n_cand = len(rc)
        if len(tgt) == 0:
            return []
        sep2 = (self.stop_sep / self.last['info'].res) ** 2
        allowed = np.ones(n_cand, bool)
        uniq, tid = np.unique(tgt, return_inverse=True)
        from scipy.sparse import csr_matrix as _csr
        M = _csr((np.ones(len(tid)), (cand_idx, tid)), shape=(n_cand, len(uniq)))
        unc = np.ones(len(uniq))
        stops = []
        for _ in range(self.max_stops):
            g = M @ unc
            score = g - self.dist_weight * np.where(np.isfinite(cost), cost, 1e6)
            score[(g < self.min_gain) | ~allowed] = -np.inf
            j = int(np.argmax(score))
            if not np.isfinite(score[j]):
                break
            stops.append(j)
            unc[M[j].indices] = 0.0
            allowed &= ((rc[:, 0] - rc[j, 0]) ** 2 + (rc[:, 1] - rc[j, 1]) ** 2) > sep2
        return stops

    def _order_tour(self, search, rc, stops):
        """Shortest open tour robot -> all stops (real path lengths, exact dynamic programme for
        up to 10 stops), so the room is swept in one pass instead of zig-zagging between the
        single best spots.
        """
        k = len(stops)
        if k == 1:
            return stops
        lay = self.last
        tcost = np.where(lay['soft_ok'], 1.0, np.where(lay['hard_ok'], 1.5, 3.0))
        idx, _, g = self._graph(search['passable'], tcost, lay['info'].res)
        nodes = [int(idx[rc[j, 0], rc[j, 1]]) for j in stops]
        D = dijkstra(g, directed=True, indices=[search['s']] + nodes)   # (k+1) x n
        C = np.zeros((k + 1, k + 1))
        for a in range(k + 1):
            for b in range(k):
                C[a, b + 1] = D[a, nodes[b]]
        C = np.where(np.isfinite(C), C, 1e6)
        full = (1 << k) - 1
        dp = np.full((1 << k, k), np.inf)
        par = np.full((1 << k, k), -1, dtype=np.int64)
        for a in range(k):
            dp[1 << a, a] = C[0, a + 1]
        for m in range(1, full + 1):
            row = dp[m]
            for a in range(k):
                if not (m >> a) & 1 or not np.isfinite(row[a]):
                    continue
                for b in range(k):
                    if (m >> b) & 1:
                        continue
                    m2 = m | (1 << b)
                    v = row[a] + C[a + 1, b + 1]
                    if v < dp[m2, b]:
                        dp[m2, b] = v
                        par[m2, b] = a
        a = int(np.argmin(dp[full]))
        m = full
        seq = []
        while a >= 0:
            seq.append(a)
            pa = int(par[m, a])
            m &= ~(1 << a)
            a = pa
        seq.reverse()
        return [stops[i] for i in seq]

    # ------------------------------------------------------------- helpers
    def _set_path(self, res, layers, search, goal_rc, size):
        info = layers['info']
        cells = self._shortcut(self.extract_path(search, goal_rc), layers)
        res.goal = info.to_world(*goal_rc)
        res.target = res.goal
        res.target_size = size
        res.path = [info.to_world(r, c) for (r, c) in cells]
        res.narrow = [bool(layers['pass_ok'][r, c]) for (r, c) in cells]

    @staticmethod
    def _shortcut(cells, layers):
        """Straighten the grid path: skip points while the straight line stays in open, spin-
        safe space (no zig-zags along the 8 grid directions).
        """
        if len(cells) < 3:
            return cells
        ok = layers['hard_ok']
        out = [cells[0]]
        i = 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1:
                (r0, c0), (r1, c1) = cells[i], cells[j]
                n = max(abs(r1 - r0), abs(c1 - c0)) * 2 + 1
                rr = np.rint(np.linspace(r0, r1, n)).astype(int)
                cc = np.rint(np.linspace(c0, c1, n)).astype(int)
                if ok[rr, cc].all():
                    break
                j -= 1
            # re-insert the skipped cells along the straight line (pursuit
            # needs a dense path)
            (r0, c0), (r1, c1) = cells[i], cells[j]
            n = max(abs(r1 - r0), abs(c1 - c0))
            for k in range(1, n + 1):
                out.append((int(round(r0 + (r1 - r0) * k / n)),
                            int(round(c0 + (c1 - c0) * k / n))))
            i = j
        return out

    def _endgame(self, res, layers, search, args, eg, rc, gain, cost):
        """Nothing worth seeing is reachable any more."""
        info = layers['info']
        passable = layers['hard_ok'] | layers['pass_ok']
        relaxed = GridPlanner(pass_margin=self.pass_margin - 0.04, min_gain=self.min_gain,
                              max_candidates=self.max_candidates)
        r2, _ = relaxed.plan(**args)
        if r2.goal is not None and r2.target_size >= self.gap_min_gain and r2.path:
            idx = None
            for k, (x, y) in enumerate(r2.path):
                r, c = info.to_cell(x, y)
                if info.inside(r, c) and not passable[r, c]:
                    idx = k
                    break
            if idx is not None:
                back = 0.0
                for k in range(idx - 1, -1, -1):
                    if k < idx - 1:
                        back += math.hypot(r2.path[k + 1][0] - r2.path[k][0],
                                           r2.path[k + 1][1] - r2.path[k][1])
                    mr, mc = info.to_cell(*r2.path[k])
                    if back < 0.30 and k > 0:
                        continue
                    if info.inside(mr, mc) and np.isfinite(search['dist'][mr, mc]) and \
                            layers['hard_ok'][mr, mc]:
                        mouth = info.to_world(mr, mc)
                        if all(math.hypot(mouth[0] - gx, mouth[1] - gy) > 0.4
                               for gx, gy in eg.get('gap_tries', [])):
                            self._set_path(res, layers, search, (mr, mc), self.min_gain)
                            res.gap = mouth
                            res.mode = 'gap check'
                            res.reason = 'gap check'
                            res.diag += '; re-checking a near-passable gap at (%.2f, %.2f)' % mouth
                            return res, layers
                        break
        if eg.get('cleanup_left', 0) > 0 and gain is not None and len(rc):
            wx = info.ox + (rc[:, 1] + 0.5) * info.res
            wy = info.oy + (rc[:, 0] + 0.5) * info.res
            far = np.ones(len(rc), bool)
            for vx, vy in eg.get('visited', []):
                far &= np.hypot(wx - vx, wy - vy) > 0.6
            ok = far & (gain >= eg.get('cleanup_gain', 4))
            if ok.any():
                score = np.where(ok, gain - self.dist_weight * cost, -np.inf)
                j = int(np.argmax(score))
                self._set_path(res, layers, search, (int(rc[j, 0]), int(rc[j, 1])),
                               int(gain[j]))
                res.mode = 'cleanup'
                res.reason = 'cleanup'
                res.diag += '; clean-up view (%d cells)' % int(gain[j])
                return res, layers
        return res, layers

    def view_gain(self, layers, rc):
        """Unknown cells a 360 deg scan from each cell in rc (N, 2) would reveal."""
        if 'occ_block' not in layers:
            layers['occ_block'] = ndimage.binary_dilation(
                layers['occ'] | layers['foreign'], structure=np.ones((3, 3)))
        occ, unk = layers['occ_block'], layers['unk']
        h, w = occ.shape
        res = layers['info'].res
        if 'rays' not in self.__dict__ or self._ray_res != res:
            n_ray = self.n_rays
            steps = np.arange(3, int(self.view_range / res) + 1)      # skip min range
            ang = np.linspace(0, 2 * np.pi, n_ray, endpoint=False)
            self.rays = (np.rint(np.sin(ang)[:, None] * steps[None, :]).astype(np.int32),
                         np.rint(np.cos(ang)[:, None] * steps[None, :]).astype(np.int32))
            self._ray_res = res
        dr, dc = self.rays
        out = np.zeros(len(rc), dtype=np.float64)
        for i0 in range(0, len(rc), 64):
            blk = rc[i0:i0 + 64]
            rr = blk[:, 0, None, None] + dr[None]          # (B, R, S)
            cc = blk[:, 1, None, None] + dc[None]
            inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            rr = np.clip(rr, 0, h - 1)
            cc = np.clip(cc, 0, w - 1)
            o = occ[rr, cc] | ~inside
            alive = np.cumsum(o, axis=2) == 0               # before the first hit
            u = unk[rr, cc] & alive
            # at most ray_cap unknown cells per ray (a gap in a half-mapped wall
            # must not make the whole outside look valuable)
            u &= np.cumsum(u, axis=2) <= self.ray_cap
            b, _, _ = np.nonzero(u)
            key = b.astype(np.int64) * (h * w) + rr[u].astype(np.int64) * w + cc[u]
            ub = np.unique(key) // (h * w)
            out[i0:i0 + 64] = np.bincount(ub, minlength=len(blk))
        return out * self.gain_scale

    @staticmethod
    def line_of_sight(layers, a, b):
        """No occupied cell on the straight line between cells a and b."""
        (r0, c0), (r1, c1) = a, b
        n = int(max(abs(r1 - r0), abs(c1 - c0))) + 1
        rr = np.rint(np.linspace(r0, r1, n)).astype(int)
        cc = np.rint(np.linspace(c0, c1, n)).astype(int)
        if 'occ_fat' not in layers:
            layers['occ_fat'] = ndimage.binary_dilation(layers['occ'], structure=np.ones((3, 3)))
        # the ray must not graze an obstacle, and must cross known space
        return (not layers['occ_fat'][rr[:-1], cc[:-1]].any()
                and not layers['unk'][rr[:-2], cc[:-2]].any())

    @classmethod
    def sees_unknown(cls, layers, a, b):
        """Clear line from a to frontier cell b, continuing into unknown space."""
        if not cls.line_of_sight(layers, a, b):
            return False
        dr, dc = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dr, dc)
        if n < 1e-6:
            return False
        unk = layers['unk']
        for k in (1.0, 2.0):
            r = int(round(b[0] + dr / n * k))
            c = int(round(b[1] + dc / n * k))
            if 0 <= r < unk.shape[0] and 0 <= c < unk.shape[1] and unk[r, c]:
                return True
        return False

    @staticmethod
    def sees_unknown_batch(layers, a, tr, tc):
        """Vectorised sees_unknown for several frontier cells (tr[i], tc[i]) seen from cell a.
        Returns the index of the first one that is visible, or -1.
        """
        if 'occ_fat' not in layers:
            layers['occ_fat'] = ndimage.binary_dilation(layers['occ'], structure=np.ones((3, 3)))
        occ_fat, unk = layers['occ_fat'], layers['unk']
        h, w = unk.shape
        r0, c0 = a
        tr = np.asarray(tr, float)
        tc = np.asarray(tc, float)
        dr, dc = tr - r0, tc - c0
        L = np.maximum(np.abs(dr), np.abs(dc)).astype(int)            # samples i = 0..L
        idx = np.arange(int(L.max()) + 1 if L.size else 1)[None, :]  # (1, S)
        frac = np.minimum(idx / np.maximum(L[:, None], 1), 1.0)
        rr = np.rint(r0 + dr[:, None] * frac).astype(int)             # same as linspace
        cc = np.rint(c0 + dc[:, None] * frac).astype(int)
        inner1 = idx < L[:, None]            # all but the last cell
        inner2 = idx < L[:, None] - 1        # all but the last two cells
        blocked = (occ_fat[rr, cc] & inner1).any(axis=1) | (unk[rr, cc] & inner2).any(axis=1)
        norm = np.hypot(dr, dc)
        ok = ~blocked & (norm > 1e-6)
        beyond = np.zeros(ok.shape, bool)
        for k in (1.0, 2.0):
            br = np.rint(tr + dr / np.maximum(norm, 1e-6) * k).astype(int)
            bc = np.rint(tc + dc / np.maximum(norm, 1e-6) * k).astype(int)
            inside = (br >= 0) & (br < h) & (bc >= 0) & (bc < w)
            hit = np.zeros(ok.shape, bool)
            hit[inside] = unk[br[inside], bc[inside]]
            beyond |= hit
        good = np.nonzero(ok & beyond)[0]
        return int(good[0]) if good.size else -1

    def path_blocked(self, path, from_index=0, robot_xy=None):
        """True if the remaining path enters a cell that is no longer hard-safe. Cells within
        escape_radius of the robot are allowed (escape moves).
        """
        if self.last is None:
            return False
        info = self.last['info']
        ok = self.last['hard_ok'] | self.last['pass_ok']
        for (x, y) in path[from_index:]:
            near = robot_xy is not None and \
                math.hypot(x - robot_xy[0], y - robot_xy[1]) < self.escape_radius
            if near:
                continue
            r, c = info.to_cell(x, y)
            if info.inside(r, c) and not ok[r, c]:
                return True
        return False
