"""Save the live ROS node graph (what rqt_graph shows) plus node and topic lists.

    ros2 run roomscout_autonomy graph_snapshot [output_dir]
"""
import os
import shutil
import subprocess
import sys
import time

import rclpy

# plumbing that rqt_graph hides too, plus /clock which every node listens to
HIDDEN_TOPICS = {'/rosout', '/parameter_events', '/clock'}
HIDDEN_NODE_PREFIXES = ('graph_snapshot', 'launch_ros_', 'transform_listener_impl_', '_')


def _visible(name):
    return not name.startswith(HIDDEN_NODE_PREFIXES)


def collect(node):
    """Publishers/subscriptions per visible node, plus every topic someone reads."""
    pubs, subs, read = {}, {}, set()
    for name, ns in node.get_node_names_and_namespaces():
        if name.startswith('graph_snapshot'):
            continue
        s = [t for t, _ in node.get_subscriber_names_and_types_by_node(name, ns)]
        read.update(s)       # tf listeners sit in hidden helper nodes but still count
        if not _visible(name):
            continue
        full = ns.rstrip('/') + '/' + name
        pubs[full] = [t for t, _ in node.get_publisher_names_and_types_by_node(name, ns)]
        subs[full] = s
    return pubs, subs, read


def to_dot(pubs, subs, read):
    lines = ['digraph rosgraph {', '  rankdir=LR;', '  node [fontname="sans", fontsize=11];',
             '  edge [fontname="sans", fontsize=9];']
    for n in sorted(pubs):
        lines.append('  "%s" [shape=ellipse];' % n)
    topics = set()
    for n, ts in pubs.items():
        for t in ts:
            if t in HIDDEN_TOPICS:
                continue
            if t not in read:
                continue
            topics.add(t)
            lines.append('  "%s" -> "t:%s";' % (n, t))
    for n, ts in subs.items():
        for t in ts:
            if t in topics:
                lines.append('  "t:%s" -> "%s";' % (t, n))
    for t in sorted(topics):
        lines.append('  "t:%s" [label="%s", shape=box, fontsize=9];' % (t, t))
    lines.append('}')
    return '\n'.join(lines) + '\n'


def main():
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else '.'
    os.makedirs(out, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('graph_snapshot')
    t_end = time.time() + 3.0          # let discovery settle
    while time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.2)
    pubs, subs, read = collect(node)
    topics = sorted(node.get_topic_names_and_types())
    node.destroy_node()
    rclpy.shutdown()

    with open(os.path.join(out, 'nodes.txt'), 'w') as f:
        f.write(''.join(n + '\n' for n in sorted(pubs)))
    with open(os.path.join(out, 'topics.txt'), 'w') as f:
        f.write(''.join('%s [%s]\n' % (t, ', '.join(ty)) for t, ty in topics))
    gv = os.path.join(out, 'node_graph.gv')
    with open(gv, 'w') as f:
        f.write(to_dot(pubs, subs, read))
    if shutil.which('dot'):
        subprocess.run(['dot', '-Tpng', '-Gdpi=110', gv, '-o',
                        os.path.join(out, 'node_graph.png')], check=False)
    print('node graph saved in %s (%d nodes)' % (out, len(pubs)))


if __name__ == '__main__':
    main()
