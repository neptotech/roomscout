"""Exact 2D distances between the chassis rectangle and world primitives.
Used by the clearance logger (ground truth) and the offline test simulator."""
import math

ROBOT_HEIGHT = 0.20   # top of the LDS sensor; anything starting higher is overhead


def _seg_point(ax, ay, bx, by, px, py):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(ax + t * vx - px, ay + t * vy - py)


def _inside(poly, px, py):
    sign = None
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        cr = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        if abs(cr) < 1e-12:
            continue
        s = cr > 0
        if sign is None:
            sign = s
        elif s != sign:
            return False
    return True


def _segs_intersect(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def poly_poly(p1, p2):
    for (x, y) in p1:
        if _inside(p2, x, y):
            return 0.0
    for (x, y) in p2:
        if _inside(p1, x, y):
            return 0.0
    n1, n2 = len(p1), len(p2)
    for i in range(n1):
        for j in range(n2):
            if _segs_intersect(p1[i], p1[(i + 1) % n1], p2[j], p2[(j + 1) % n2]):
                return 0.0
    best = 1e9
    for i in range(n1):
        a, b = p1[i], p1[(i + 1) % n1]
        for (x, y) in p2:
            best = min(best, _seg_point(a[0], a[1], b[0], b[1], x, y))
    for j in range(n2):
        a, b = p2[j], p2[(j + 1) % n2]
        for (x, y) in p1:
            best = min(best, _seg_point(a[0], a[1], b[0], b[1], x, y))
    return best


def poly_circle(poly, cx, cy, r):
    if _inside(poly, cx, cy):
        return 0.0
    n = len(poly)
    d = min(_seg_point(poly[i][0], poly[i][1], poly[(i + 1) % n][0], poly[(i + 1) % n][1], cx, cy)
            for i in range(n))
    return max(d - r, 0.0)


def box_poly(p):
    c, s = math.cos(p.get('yaw', 0.0)), math.sin(p.get('yaw', 0.0))
    hx, hy = p['sx'] / 2, p['sy'] / 2
    return [(p['x'] + c * dx - s * dy, p['y'] + s * dx + c * dy)
            for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def robot_prim_distance(robot_poly, p):
    """Horizontal distance chassis edge -> primitive; None if the primitive is entirely above
    the robot (e.g. a table top) so it can never be touched.
    """
    if p['z0'] >= ROBOT_HEIGHT:
        return None
    if p['z1'] - p['z0'] < 0.01 and p['z0'] < 0.01:
        return None   # flat floor covering (play mat): driven over
    if p['type'] == 'box':
        return poly_poly(robot_poly, box_poly(p))
    r = p['r']
    if p['type'] == 'sphere':
        # widest horizontal slice below the robot top
        zc = p['z0'] + r
        if zc > ROBOT_HEIGHT:
            dz = zc - ROBOT_HEIGHT
            r = math.sqrt(max(r * r - dz * dz, 0.0))
    return poly_circle(robot_poly, p['x'], p['y'], r)
