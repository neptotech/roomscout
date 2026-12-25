"""Seeded Gazebo world generator for the four RoomScout rooms."""
import argparse
import json
import math
import os
import random

import numpy as np

try:
    from .core import robot as R
except ImportError:   # run as a plain script
    from roomscout_autonomy.core import robot as R

WALL_T = 0.10
WALL_H = 1.0
LIDAR_H = R.LIDAR_Z

COL = {
    'wall': '0.85 0.85 0.82 1', 'sofa': '0.25 0.35 0.55 1', 'wood': '0.55 0.38 0.22 1',
    'white': '0.93 0.93 0.93 1', 'dark': '0.2 0.2 0.22 1', 'bed': '0.75 0.72 0.65 1',
    'steel': '0.6 0.62 0.65 1', 'pink': '0.95 0.7 0.8 1', 'mat': '0.5 0.8 0.6 1',
    'red': '0.85 0.2 0.2 1', 'blue': '0.2 0.4 0.9 1', 'yellow': '0.95 0.8 0.2 1',
    'green': '0.2 0.7 0.3 1', 'brown': '0.45 0.3 0.2 1', 'glass': '0.3 0.7 0.5 1',
}


# --------------------------------------------------------------- primitives
def box(x, y, sx, sy, z0, z1, yaw=0.0, color='wood'):
    return dict(type='box', x=x, y=y, sx=sx, sy=sy, z0=z0, z1=z1, yaw=yaw, color=color)


def cyl(x, y, r, z0, z1, color='steel'):
    return dict(type='cyl', x=x, y=y, r=r, z0=z0, z1=z1, color=color)


def sphere(x, y, r, color='red'):
    return dict(type='sphere', x=x, y=y, r=r, z0=0.0, z1=2 * r, color=color)


def legged_table(cx, cy, sx, sy, top_h, leg=0.04, color='wood'):
    """Table with four square legs; the robot (0.19 m tall) fits under the top."""
    prims = [box(cx, cy, sx, sy, top_h - 0.04, top_h, color=color)]
    for dx in (-1, 1):
        for dy in (-1, 1):
            prims.append(box(cx + dx * (sx / 2 - leg), cy + dy * (sy / 2 - leg), leg, leg,
                             0.0, top_h - 0.04, color=color))
    return prims


def chair(cx, cy, yaw=0.0):
    s = 0.44
    prims = []
    c, sn = math.cos(yaw), math.sin(yaw)
    for dx in (-1, 1):
        for dy in (-1, 1):
            lx, ly = dx * (s / 2 - 0.02), dy * (s / 2 - 0.02)
            prims.append(box(cx + c * lx - sn * ly, cy + sn * lx + c * ly, 0.03, 0.03, 0.0, 0.43,
                             color='dark'))
    prims.append(box(cx, cy, s, s, 0.43, 0.47, yaw=yaw, color='dark'))
    bx, by = -s / 2 + 0.02, 0.0
    prims.append(box(cx + c * bx - sn * by, cy + sn * bx + c * by, 0.03, s, 0.47, 0.9,
                     yaw=yaw, color='dark'))
    return prims


def stool(cx, cy):
    prims = [cyl(cx, cy, 0.17, 0.62, 0.66, color='dark')]
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        prims.append(cyl(cx + 0.12 * math.cos(a), cy + 0.12 * math.sin(a), 0.0125, 0.0, 0.62))
    return prims


# --------------------------------------------------------------- foreign objects
def obj_catalog():
    # name -> builder(x, y, yaw) returning prims; all tops >= 0.25 m
    return {
        'toy_block': lambda x, y, a: [box(x, y, 0.15, 0.15, 0, 0.26, a, 'red')],
        'ball': lambda x, y, a: [sphere(x, y, 0.13, 'blue')],
        'boot': lambda x, y, a: [box(x, y, 0.28, 0.11, 0, 0.28, a, 'brown')],
        'bottle': lambda x, y, a: [cyl(x, y, 0.04, 0, 0.30, 'glass')],
        'book_stack': lambda x, y, a: [box(x, y, 0.23, 0.16, 0, 0.26, a, 'green')],
        'teddy': lambda x, y, a: [cyl(x, y, 0.12, 0, 0.32, 'yellow')],
        'toy_truck': lambda x, y, a: [box(x, y, 0.32, 0.16, 0, 0.25, a, 'yellow')],
        'bucket': lambda x, y, a: [cyl(x, y, 0.11, 0, 0.27, 'pink')],
    }


def prim_radius(p):
    if p['type'] == 'box':
        return 0.5 * math.hypot(p['sx'], p['sy'])
    return p['r']


# --------------------------------------------------------------- rooms
def walls_rect(W, L, door=None):
    """Four walls around [0,W]x[0,L]. door=(side, a, b) leaves an opening."""
    t = WALL_T
    segs = {
        'S': ((-t, -t), (W + t, 0)), 'N': ((-t, L), (W + t, L + t)),
        'W': ((-t, 0), (0, L)), 'E': ((W, 0), (W + t, L)),
    }
    prims = []
    for side, ((x0, y0), (x1, y1)) in segs.items():
        pieces = [((x0, y0), (x1, y1))]
        if door and door[0] == side:
            a, b = door[1], door[2]
            if side in 'SN':
                pieces = [((x0, y0), (a, y1)), ((b, y0), (x1, y1))]
            else:
                pieces = [((x0, y0), (x1, a)), ((x0, b), (x1, y1))]
        for (ax, ay), (bx, by) in pieces:
            if bx - ax > 1e-3 and by - ay > 1e-3:
                prims.append(box((ax + bx) / 2, (ay + by) / 2, bx - ax, by - ay, 0, WALL_H,
                                 color='wall'))
    return prims


def room_living():
    W, L = 5.0, 6.0
    walls = walls_rect(W, L, door=('E', 2.0, 2.9))
    # hallway stub behind the doorway (closed, so the run stays bounded)
    hx0, hx1, hy0, hy1 = W + WALL_T, W + WALL_T + 1.2, 1.5, 3.4
    t = WALL_T
    walls += [box((hx0 + hx1) / 2, hy0 - t / 2, hx1 - hx0 + t, t, 0, WALL_H, color='wall'),
              box((hx0 + hx1) / 2, hy1 + t / 2, hx1 - hx0 + t, t, 0, WALL_H, color='wall'),
              box(hx1 + t / 2, (hy0 + hy1) / 2, t, hy1 - hy0 + 2 * t, 0, WALL_H, color='wall'),
              box(W + t / 2, (hy0 + 2.0) / 2, t, 2.0 - hy0, 0, WALL_H, color='wall'),
              box(W + t / 2, (2.9 + hy1) / 2, t, hy1 - 2.9, 0, WALL_H, color='wall')]
    furniture = {
        'sofa': [box(0.45, 3.0, 0.9, 2.2, 0, 0.8, color='sofa')],
        'coffee_table': [box(1.75, 3.0, 0.6, 1.1, 0, 0.45, color='wood')],
        'tv_unit': [box(2.5, L - 0.225, 1.8, 0.45, 0, 0.55, color='dark')],
        'armchair': [box(4.4, 0.5, 0.8, 0.8, 0, 0.75, color='sofa')],
        'bookshelf': [box(0.9, 0.2, 1.4, 0.4, 0, 1.8, color='wood')],
    }
    floor = [(0, 0, W, L), (hx0 - t, hy0, hx1, hy1)]
    return dict(name='living_room', W=W, L=L, walls=walls, furniture=furniture,
                floor=floor, n_obj=(4, 6), keepout=[(W - 0.6, 1.9, W + 1.4, 3.0)])


def room_bedroom():
    W, L = 4.0, 4.5
    walls = walls_rect(W, L)
    furniture = {
        # 0.70 m gap between bed and west wall
        'bed': [box(1.5, 3.5, 1.6, 2.0, 0, 0.55, color='bed')],
        'wardrobe': [box(W - 0.3, 3.4, 0.6, 1.2, 0, 2.0, color='wood')],
        'study_table': legged_table(3.2, 0.9, 1.2, 0.6, 0.75),   # 0.6 m from the wall
        'chair': chair(3.2, 1.5, yaw=math.pi / 2),
    }
    return dict(name='bedroom', W=W, L=L, walls=walls, furniture=furniture,
                floor=[(0, 0, W, L)], n_obj=(5, 8), keepout=[(0.0, 2.4, 0.7, L)])


def room_kitchen():
    W, L = 4.0, 5.0
    walls = walls_rect(W, L)
    furniture = {
        'counter_west': [box(0.3, L / 2, 0.6, L, 0, 0.9, color='white')],
        'counter_north': [box((0.6 + W) / 2, L - 0.3, W - 0.6, 0.6, 0, 0.9, color='white')],
        # 0.90 m aisle between west counter (x=0.6) and island (x=1.5)
        'island': [box(1.9, 2.3, 0.8, 1.4, 0, 0.9, color='wood')],
        'stool_1': stool(2.65, 1.85), 'stool_2': stool(2.65, 2.3), 'stool_3': stool(2.65, 2.75),
    }
    return dict(name='kitchen', W=W, L=L, walls=walls, furniture=furniture,
                floor=[(0, 0, W, L)], n_obj=(4, 6), keepout=[(0.6, 1.4, 1.5, 3.2)])


def room_baby():
    W, L = 4.0, 4.5
    walls = walls_rect(W, L)
    furniture = {
        'crib': [box(0.95, L - 0.4, 1.3, 0.75, 0, 0.95, color='white')],
        'toy_shelf': [box(W - 0.18, 1.5, 0.35, 1.0, 0, 0.8, color='pink')],
        'dresser': [box(3.0, L - 0.25, 0.9, 0.5, 0, 0.9, color='white')],
    }
    mat = box(2.0, 1.9, 1.4, 1.4, 0, 0.003, color='mat')   # flat, LiDAR can't see it
    return dict(name='baby_room', W=W, L=L, walls=walls, furniture=furniture,
                floor=[(0, 0, W, L)], n_obj=(10, 15), keepout=[], mat=mat)


ROOMS = {'living_room': room_living, 'living': room_living, 'bedroom': room_bedroom,
         'kitchen': room_kitchen, 'baby_room': room_baby, 'baby': room_baby}


# --------------------------------------------------------------- rasterising
def footprint_mask(prims, xs, ys, pad=0.0, only_below=None):
    """Boolean mask of grid points within `pad` of any primitive's 2D shape."""
    X, Y = np.meshgrid(xs, ys)
    m = np.zeros(X.shape, bool)
    for p in prims:
        if only_below is not None and p['z0'] > only_below:
            continue
        m |= shape_distance(p, X, Y) <= pad
    return m


def shape_distance(p, X, Y):
    """Distance from points to the 2D projection of a primitive (0 inside)."""
    if p['type'] == 'box':
        c, s = math.cos(p['yaw']), math.sin(p['yaw'])
        qx = c * (X - p['x']) + s * (Y - p['y'])
        qy = -s * (X - p['x']) + c * (Y - p['y'])
        dx = np.maximum(np.abs(qx) - p['sx'] / 2, 0)
        dy = np.maximum(np.abs(qy) - p['sy'] / 2, 0)
        return np.hypot(dx, dy)
    return np.maximum(np.hypot(X - p['x'], Y - p['y']) - p['r'], 0)


def generate(world, seed):
    room = ROOMS[world]()
    rng = random.Random(int(seed))
    res = 0.05
    xs = np.arange(-0.2, room['W'] + 1.6, res)
    ys = np.arange(-0.2, room['L'] + 0.2, res)
    X, Y = np.meshgrid(xs, ys)
    floor = np.zeros(X.shape, bool)
    for (x0, y0, x1, y1) in room['floor']:
        floor |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    fixed_prims = room['walls'] + [p for v in room['furniture'].values() for p in v]
    # floor objects keep >= 0.30 m from walls/furniture (see README limitations)
    blocked = footprint_mask(fixed_prims, xs, ys, pad=0.25, only_below=0.3)
    keep = np.zeros(X.shape, bool)
    for (x0, y0, x1, y1) in room['keepout']:
        keep |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)

    # ---- floor objects
    cat = obj_catalog()
    names = sorted(cat)
    n_obj = rng.randint(*room['n_obj'])
    objects = {}
    placed = []
    tries = 0
    hx1 = room['W'] if room['name'] != 'living_room' else room['W']  # objects stay in the room
    while len(objects) < n_obj and tries < 4000:
        tries += 1
        kind = rng.choice(names)
        x = rng.uniform(0.25, hx1 - 0.25)
        y = rng.uniform(0.25, room['L'] - 0.25)
        a = rng.uniform(-math.pi, math.pi)
        prims = cat[kind](x, y, a)
        rad = max(prim_radius(p) for p in prims)
        ci, cj = int(round((y - ys[0]) / res)), int(round((x - xs[0]) / res))
        if not floor[ci, cj]:
            continue
        local = footprint_mask(prims, xs, ys, pad=0.05)
        if (local & (blocked | keep | ~floor)).any():
            continue
        if any(math.hypot(x - px, y - py) < rad + pr + 0.30 for (px, py, pr) in placed):
            continue
        placed.append((x, y, rad))
        objects['%s_%d' % (kind, len(objects))] = prims

    # ---- robot start: in the largest region where the planner could move
    obj_prims = [p for v in objects.values() for p in v]
    from scipy import ndimage
    d_fixed = ndimage.distance_transform_edt(~footprint_mask(fixed_prims, xs, ys, 0.0, 0.3)) * res
    d_obj = (ndimage.distance_transform_edt(~footprint_mask(obj_prims, xs, ys, 0.0)) * res
             if obj_prims else np.full(X.shape, 99.0))
    free_nav = floor & (d_fixed >= R.SWEEP_RADIUS + 0.15) & (d_obj >= R.SWEEP_RADIUS + 0.35)
    lab, n = ndimage.label(free_nav)
    if n == 0:
        raise RuntimeError('no free space for the robot, try another seed')
    sizes = ndimage.sum(free_nav, lab, index=np.arange(1, n + 1))
    big = lab == (int(np.argmax(sizes)) + 1)
    # never start under a table or chair top
    tops = [p for p in fixed_prims if p['type'] == 'box' and p['z0'] > 0.3]
    big &= ~footprint_mask(tops, xs, ys, 0.15)
    start_ok = big & (d_fixed >= 0.55) & (d_obj >= 0.7)
    if not start_ok.any():
        # most open cells of the region
        score = np.where(big, np.minimum(d_fixed - 0.25, d_obj - 0.45), -9)
        start_ok = score >= score.max() - 0.05
    cand = np.argwhere(start_ok)
    ci, cj = cand[rng.randrange(len(cand))]
    spawn = dict(x=float(xs[cj]), y=float(ys[ci]), yaw=rng.uniform(-math.pi, math.pi))

    manifest = dict(world=room['name'], seed=int(seed), W=room['W'], L=room['L'],
                    spawn=spawn, entities=[])
    manifest['entities'].append(dict(name='walls', cls='fixed', prims=room['walls']))
    for k, v in room['furniture'].items():
        manifest['entities'].append(dict(name=k, cls='fixed', prims=v))
    for k, v in objects.items():
        manifest['entities'].append(dict(name=k, cls='foreign', prims=v))
    if 'mat' in room:
        manifest['entities'].append(dict(name='play_mat', cls='floor', prims=[room['mat']]))
    return manifest


# --------------------------------------------------------------- SDF output
def _geom(p):
    if p['type'] == 'box':
        return '<box><size>%.4f %.4f %.4f</size></box>' % (p['sx'], p['sy'], p['z1'] - p['z0'])
    if p['type'] == 'cyl':
        return '<cylinder><radius>%.4f</radius><length>%.4f</length></cylinder>' % (
            p['r'], p['z1'] - p['z0'])
    return '<sphere><radius>%.4f</radius></sphere>' % p['r']


def _model(name, prims):
    out = ['<model name="%s"><static>true</static><link name="link">' % name]
    for i, p in enumerate(prims):
        zc = 0.5 * (p['z0'] + p['z1'])
        pose = '%.4f %.4f %.4f 0 0 %.4f' % (p['x'], p['y'], zc, p.get('yaw', 0.0))
        g = _geom(p)
        out.append('<collision name="c%d"><pose>%s</pose><geometry>%s</geometry></collision>'
                   % (i, pose, g))
        col = COL.get(p.get('color', 'wood'), COL['wood'])
        out.append('<visual name="v%d"><pose>%s</pose><geometry>%s</geometry>'
                   '<material><ambient>%s</ambient><diffuse>%s</diffuse></material></visual>'
                   % (i, pose, g, col, col))
    out.append('</link></model>')
    return '\n'.join(out)


def to_sdf(manifest):
    w = manifest['world']
    parts = ['<?xml version="1.0"?>', '<sdf version="1.9">', '<world name="%s">' % w,
             '<physics name="4ms" type="ode"><max_step_size>0.004</max_step_size>'
             '<real_time_factor>1.0</real_time_factor></physics>',
             '<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>',
             '<plugin filename="gz-sim-user-commands-system" '
             'name="gz::sim::systems::UserCommands"/>',
             '<plugin filename="gz-sim-scene-broadcaster-system" '
             'name="gz::sim::systems::SceneBroadcaster"/>',
             '<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">'
             '<render_engine>ogre2</render_engine></plugin>',
             '<plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>',
             '<scene><ambient>0.6 0.6 0.6 1</ambient><background>0.8 0.85 0.9 1</background>'
             '<grid>false</grid></scene>',
             '<light type="directional" name="sun"><cast_shadows>false</cast_shadows>'
             '<pose>0 0 10 0 0 0</pose><diffuse>0.9 0.9 0.9 1</diffuse>'
             '<specular>0.2 0.2 0.2 1</specular><direction>-0.3 0.2 -0.9</direction></light>',
             '<model name="ground_plane"><static>true</static><link name="link">'
             '<collision name="c"><geometry><plane><normal>0 0 1</normal><size>40 40</size>'
             '</plane></geometry><surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode>'
             '</friction></surface></collision>'
             '<visual name="v"><geometry><plane><normal>0 0 1</normal><size>40 40</size></plane>'
             '</geometry><material><ambient>0.7 0.68 0.62 1</ambient>'
             '<diffuse>0.7 0.68 0.62 1</diffuse></material></visual></link></model>']
    for e in manifest['entities']:
        parts.append(_model(e['name'], e['prims']))
    parts += ['</world>', '</sdf>']
    return '\n'.join(parts)


def write(world, seed, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    m = generate(world, seed)
    base = os.path.join(out_dir, '%s_%s' % (m['world'], seed))
    with open(base + '.sdf', 'w') as f:
        f.write(to_sdf(m))
    with open(base + '.json', 'w') as f:
        json.dump(m, f, indent=1)
    return base + '.sdf', base + '.json', m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--world', default='bedroom', choices=sorted(ROOMS))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='/tmp/roomscout')
    a, _ = ap.parse_known_args()
    sdf, js, m = write(a.world, a.seed, a.out)
    n = sum(1 for e in m['entities'] if e['cls'] == 'foreign')
    print('world: %s\nmanifest: %s\nfloor objects: %d\nspawn: %s' % (sdf, js, n, m['spawn']))


if __name__ == '__main__':
    main()
