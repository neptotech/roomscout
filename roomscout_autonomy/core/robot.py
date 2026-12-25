"""Robot geometry shared by every node (TurtleBot3 Burger, see README)."""
import math

# Chassis outer edge in the base_footprint frame (x forward, y left), metres.
FOOT_XMIN = -0.105
FOOT_XMAX = 0.042
FOOT_YMIN = -0.092
FOOT_YMAX = 0.092

# Radius of the circle swept when the robot spins about base_footprint.
SWEEP_RADIUS = max(math.hypot(x, y) for x in (FOOT_XMIN, FOOT_XMAX)
                   for y in (FOOT_YMIN, FOOT_YMAX))  # ~0.140 m

# LiDAR mount in base_footprint (base_link is 0.010 above base_footprint).
LIDAR_X = -0.032
LIDAR_Y = 0.0
LIDAR_Z = 0.182

# Clearance rules from the problem statement.
CLEAR_FOREIGN = 0.30   # loose floor objects
CLEAR_FIXED = 0.10     # walls and fixed furniture

MAX_LIN = 0.20         # m/s (Burger hardware limit 0.22)
MAX_ANG = 1.2          # rad/s


def footprint_polygon(x, y, yaw):
    """Chassis rectangle corners in the world frame."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for fx, fy in ((FOOT_XMIN, FOOT_YMIN), (FOOT_XMAX, FOOT_YMIN),
                   (FOOT_XMAX, FOOT_YMAX), (FOOT_XMIN, FOOT_YMAX)):
        pts.append((x + c * fx - s * fy, y + s * fx + c * fy))
    return pts
