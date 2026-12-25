"""Small helpers shared by the ROS nodes."""
import math

from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time

MAP_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
LATCHED_QOS = MAP_QOS
SCAN_QOS = qos_profile_sensor_data


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw):
    from geometry_msgs.msg import Quaternion
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def lookup_pose2d(buffer, target, source, stamp=None, timeout=0.05):
    """(x, y, yaw) of frame `source` expressed in frame `target`, or None."""
    try:
        t = buffer.lookup_transform(target, source, stamp if stamp is not None else Time(),
                                    timeout=Duration(seconds=timeout))
    except Exception:
        if stamp is None:
            return None
        try:
            t = buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=timeout))
        except Exception:
            return None
    tr = t.transform.translation
    return tr.x, tr.y, yaw_from_quat(t.transform.rotation)


def pt(x, y, z=0.0):
    p = Point()
    p.x, p.y, p.z = float(x), float(y), float(z)
    return p


def compose2d(a, b):
    """Pose b given in the frame of pose a, expressed in a's parent frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1],
            math.atan2(math.sin(a[2] + b[2]), math.cos(a[2] + b[2])))


def scan_pose2d(buffer, map_frame, odom_frame, sensor_frame, stamp, timeout=0.05,
                fallback_latest=False):
    """Pose of the sensor in the map frame at the time a scan was taken."""
    try:
        t = buffer.lookup_transform(odom_frame, sensor_frame, stamp,
                                    timeout=Duration(seconds=timeout))
    except Exception:
        if not fallback_latest:
            return None      # odom is 20 Hz: a miss means a stale scan, skip it
        return lookup_pose2d(buffer, map_frame, sensor_frame)
    tr = t.transform.translation
    o_s = (tr.x, tr.y, yaw_from_quat(t.transform.rotation))
    m_o = lookup_pose2d(buffer, map_frame, odom_frame)
    if m_o is None:
        return None
    return compose2d(m_o, o_s)
