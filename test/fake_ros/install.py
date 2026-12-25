"""Minimal in-process stand-ins for rclpy, message packages and tf2_ros.

Only for the offline node test (test/node_sim.py): lets the real ROS node
classes run inside the 2D simulator without a ROS installation. It is NOT
part of the robot software.
"""
import sys
import types


class Msg:
    """Message with auto-created nested fields."""
    _consts = {}

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        if name in ('points', 'markers', 'poses', 'ranges', 'data_list'):
            v = []
        else:
            v = Msg()
        object.__setattr__(self, name, v)
        return v


def msgtype(name, **consts):
    return type(name, (Msg,), dict(consts))


# ------------------------------------------------------------------ clock / time
class FakeTime:
    def __init__(self, ns=0):
        self.nanoseconds = int(ns)

    def __sub__(self, other):
        return FakeTime(self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return Msg(sec=self.nanoseconds // 10 ** 9, nanosec=self.nanoseconds % 10 ** 9)

    @staticmethod
    def from_msg(m):
        return FakeTime(m.sec * 10 ** 9 + m.nanosec)


class World:
    """Shared fake ROS graph."""
    t = 0.0
    subs = {}       # topic -> [callbacks]
    pubs = {}       # topic -> last message
    timers = []     # [period, next_t, cb]
    tf = {}         # (target, source) -> (x, y, yaw)
    services = {}

    @classmethod
    def reset(cls):
        cls.t = 0.0
        cls.subs, cls.pubs, cls.timers, cls.tf, cls.services = {}, {}, [], {}, {}

    @classmethod
    def publish(cls, topic, msg):
        cls.pubs[topic] = msg
        for cb in list(cls.subs.get(topic, [])):
            cb(msg)

    @classmethod
    def run_timers(cls):
        for tm in cls.timers:
            if cls.t + 1e-9 >= tm[1]:
                tm[1] = cls.t + tm[0]
                tm[2]()


class Clock:
    def now(self):
        return FakeTime(World.t * 1e9)


class Logger:
    def __init__(self, name):
        self.name = name

    def info(self, s, **kw):
        print('[%6.1f] [%s] %s' % (World.t, self.name, s))

    warn = warning = error = info

    def debug(self, s, **kw):
        pass


class Param:
    def __init__(self, v):
        self.value = v


class Publisher:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        World.publish(self.topic, msg)


class Future:
    def __init__(self, res):
        self._res = res

    def done(self):
        return True

    def result(self):
        return self._res


class Client:
    def __init__(self, name):
        self.name = name

    def wait_for_service(self, timeout_sec=0):
        return self.name in World.services

    def call_async(self, req):
        return Future(World.services[self.name](req))


class Node:
    def __init__(self, name):
        self._name = name
        self._params = {}
        self._overrides = World.params.get(name, {}) if hasattr(World, 'params') else {}

    def declare_parameter(self, name, default=None):
        self._params[name] = self._overrides.get(name, default)

    def get_parameter(self, name):
        return Param(self._params[name])

    def get_clock(self):
        return Clock()

    def get_logger(self):
        return Logger(self._name)

    def create_publisher(self, typ, topic, qos):
        return Publisher(topic)

    def create_subscription(self, typ, topic, cb, qos, callback_group=None):
        World.subs.setdefault(topic, []).append(cb)

    def create_timer(self, period, cb, callback_group=None):
        World.timers.append([period, World.t + period, cb])

    def create_client(self, typ, name, callback_group=None):
        return Client(name)

    def destroy_node(self):
        pass


class Buffer:
    def lookup_transform(self, target, source, stamp, timeout=None):
        key = (target, source)
        if key not in World.tf:
            raise LookupError(key)
        x, y, yaw = World.tf[key]
        import math
        t = Msg()
        t.transform.translation = Msg(x=x, y=y, z=0.0)
        t.transform.rotation = Msg(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
        return t


def install():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class QoSProfile:
        def __init__(self, **kw):
            pass

    enum = type('E', (), {'TRANSIENT_LOCAL': 1, 'RELIABLE': 1, 'KEEP_LAST': 1, 'VOLATILE': 0,
                          'BEST_EFFORT': 0})
    rclpy = mod('rclpy', init=lambda args=None: None, ok=lambda: True,
                shutdown=lambda: None, spin=lambda n: None)
    mod('rclpy.node', Node=Node)
    mod('rclpy.qos', QoSProfile=QoSProfile, DurabilityPolicy=enum, HistoryPolicy=enum,
        ReliabilityPolicy=enum, qos_profile_sensor_data=None)
    mod('rclpy.time', Time=lambda *a, **k: None)
    sys.modules['rclpy.time'].Time.from_msg = FakeTime.from_msg
    tmod = sys.modules['rclpy.time']

    class Time:
        def __init__(self, *a, **k):
            pass
        from_msg = staticmethod(FakeTime.from_msg)
    tmod.Time = Time
    mod('rclpy.duration', Duration=lambda **k: None)
    mod('rclpy.callback_groups', MutuallyExclusiveCallbackGroup=lambda: None,
        ReentrantCallbackGroup=lambda: None)

    class ExternalShutdownException(Exception):
        pass
    mod('rclpy.executors', MultiThreadedExecutor=lambda **k: None,
        SingleThreadedExecutor=lambda **k: None,
        ExternalShutdownException=ExternalShutdownException)
    rclpy.time = tmod
    rclpy.executors = sys.modules['rclpy.executors']
    rclpy.node = sys.modules['rclpy.node']

    mod('geometry_msgs'), mod('nav_msgs'), mod('sensor_msgs'), mod('std_msgs')
    mod('visualization_msgs'), mod('slam_toolbox')
    mod('geometry_msgs.msg', Twist=msgtype('Twist'), PoseStamped=msgtype('PoseStamped'),
        Point=msgtype('Point'), Quaternion=msgtype('Quaternion'))
    mod('nav_msgs.msg', OccupancyGrid=msgtype('OccupancyGrid'), Path=msgtype('Path'),
        Odometry=msgtype('Odometry'))
    mod('sensor_msgs.msg', LaserScan=msgtype('LaserScan'))
    mod('std_msgs.msg', Bool=msgtype('Bool'), Float32=msgtype('Float32'),
        Float32MultiArray=msgtype('Float32MultiArray'),
        String=msgtype('String'), ColorRGBA=msgtype('ColorRGBA'))
    mod('visualization_msgs.msg',
        Marker=msgtype('Marker', LINE_STRIP=4, SPHERE=2, CYLINDER=3, ADD=0, DELETEALL=3),
        MarkerArray=msgtype('MarkerArray'))

    class SaveMap:
        Request = msgtype('SaveMapRequest')

    class SerializePoseGraph:
        Request = msgtype('SerializeRequest')
    mod('slam_toolbox.srv', SaveMap=SaveMap, SerializePoseGraph=SerializePoseGraph)
    mod('tf2_ros', Buffer=Buffer, TransformListener=lambda buf, node: None)
    return World
