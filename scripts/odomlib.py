"""Shared functions: read a ROS 1 bag without ROS, load the map, register a scan to the map, compute leg errors."""
import csv, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

TOPICS = {'WO': '/odom_wheel', 'SRF_deskew': '/odom_srf', 'no_lidar': '/odometry/filtered_wi', 'no_wheel': '/odometry/filtered_si', 'DA_LIW': '/odometry/filtered'}
CONFIGS = list(TOPICS)
LABEL = {'WO': 'WO', 'SRF_deskew': 'SRF + deskew', 'no_lidar': 'DA-LIW w/o LiDAR', 'no_wheel': 'DA-LIW w/o wheel', 'DA_LIW': 'DA-LIW'}
RANGE = (0.15, 12.0)                       # m, beams used for the registration
LIDAR_XY = (-1.0e-5, 0.0)                  # scanner in the robot frame, from /tf_static


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def rel(a, b):
    """Pose b seen from pose a (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2]); dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def comp(a, d):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * d[0] - s * d[1], a[1] + s * d[0] + c * d[1], a[2] + d[2]])


def leg_error(ref_a, ref_b, odo_a, odo_b):
    """Align at the start of the leg; return length, position error, along-axis error (+ = too far) and heading error (deg)."""
    d, w = rel(ref_a, ref_b), rel(odo_a, odo_b); L = float(np.hypot(*d[:2])); u = d[:2] / L; e = w[:2] - d[:2]
    return L, float(np.hypot(*e)), float(e @ u), float(np.degrees(wrap(w[2] - d[2])))


def rms(v): v = np.asarray(v, float); return float(np.sqrt(np.mean(v ** 2)))


def read_csv(p):
    with open(p, newline='', encoding='utf-8') as f: return list(csv.DictReader(f))


# ---------------------------------------------------------------- map
def load_map(yaml_path):
    y = {}
    for ln in Path(yaml_path).read_text().splitlines():
        if ':' in ln: k, v = ln.split(':', 1); y[k.strip()] = v.strip()
    raw = (Path(yaml_path).parent / y['image']).read_bytes(); tok, i = [], 0
    while len(tok) < 4:                                       # P5 header, comments allowed
        while raw[i:i + 1].isspace(): i += 1
        if raw[i:i + 1] == b'#': i = raw.index(b'\n', i) + 1; continue
        j = i
        while not raw[j:j + 1].isspace(): j += 1
        tok.append(raw[i:j]); i = j
    w, h = int(tok[1]), int(tok[2]); img = np.frombuffer(raw, np.uint8, w * h, i + 1).reshape(h, w)
    res = float(y['resolution']); ox, oy = [float(v) for v in y['origin'].strip('[]').split(',')[:2]]
    r, c = np.nonzero(1 - img / float(tok[3]) >= float(y['occupied_thresh']))
    return dict(img=img, res=res, ox=ox, oy=oy, h=h, pts=np.c_[ox + (c + .5) * res, oy + (h - r - .5) * res])


class Matcher:
    """Point-to-line ICP between one scan and the occupied cells of the map (gates and acceptance as in the paper)."""
    def __init__(s, m):
        P = m['pts']; s.tree = cKDTree(P); s.P = P; N = np.full_like(P, np.nan)
        for i, nb in enumerate(s.tree.query_ball_point(P, .2)):
            if len(nb) < 4: continue
            q = P[nb] - P[nb].mean(0); N[i] = np.linalg.eigh(q.T @ q)[1][:, 0]
        s.N = N

    def match(s, X, seed, gate=.3, iters=15):
        p = np.array(seed, float); ok = False
        for k in range(iters):
            c, sn = math.cos(p[2]), math.sin(p[2]); W = X @ np.array([[c, sn], [-sn, c]]) + p[:2]
            d, j = s.tree.query(W, distance_upper_bound=gate if k < 5 else min(gate, .15)); g = np.isfinite(d); g[g] = np.isfinite(s.N[j[g], 0])
            if g.sum() < 40: return None
            Wg, q, n = W[g], s.P[j[g]], s.N[j[g]]; r = ((Wg - q) * n).sum(1); Y = Wg - p[:2]
            J = np.c_[n, n[:, 1] * Y[:, 0] - n[:, 0] * Y[:, 1]]; w = np.where(abs(r) < .05, 1, .05 / np.maximum(abs(r), 1e-9))
            dx = -np.linalg.lstsq((J * w[:, None]).T @ J, (J * w[:, None]).T @ r, rcond=None)[0]; p += dx
            if abs(dx).max() < 1e-4: break
        return p, s.share(X, p), float(np.sqrt(np.mean(r ** 2)))

    def share(s, X, p):
        """Share of the points of a scan that lie within 0.15 m of an occupied cell."""
        c, sn = math.cos(p[2]), math.sin(p[2]); d, _ = s.tree.query(X @ np.array([[c, sn], [-sn, c]]) + p[:2]); return float(np.mean(d < .15))

    def from_grid(s, X, goal):
        """Register from a grid of poses around the goal (+-0.4 m, +-8 deg), no odometry, and keep the solution that matches most points.
        If less than 97 % of the points match, the robot may have halted far from the goal: the grid is widened to +-1.6 m."""
        found = []
        for off in ((-.4, 0, .4), np.arange(-1.6, 1.61, .4)):
            for dx in off:
                for dy in off:
                    for da in (-8, 0, 8):
                        q = s.match(X, (goal[0] + dx, goal[1] + dy, goal[2] + math.radians(da)), gate=.6, iters=30)
                        if q: found.append(q)
            top = [s.match(X, q[0], iters=100) or q for q in sorted(found, key=lambda q: -q[1])[:8]]       # run the best ones to convergence
            best = max(top, key=lambda q: (round(q[1], 2), -q[2])) if top else None
            if best is not None and best[1] >= .97: break
        return best


# ---------------------------------------------------------------- bag
def scan_xy(msg):
    r = np.asarray(msg.ranges, float); a = msg.angle_min + msg.angle_increment * np.arange(len(r)); g = np.isfinite(r) & (r >= RANGE[0]) & (r <= RANGE[1]); g &= r < RANGE[1] - 1e-3
    return np.c_[r[g] * np.cos(a[g]) + LIDAR_XY[0], r[g] * np.sin(a[g]) + LIDAR_XY[1]]


def stamp(h): return h.stamp.sec + h.stamp.nanosec * 1e-9


def yaw(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


def messages(paths, topics):
    """Yield (topic, message, receive time in s) from one or several bags, bag after bag."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS1_NOETIC)
    for p in paths:
        with Reader(p) as r:
            con = [c for c in r.connections if c.topic in topics]
            for c, t, raw in r.messages(connections=con): yield c.topic, ts.deserialize_ros1(raw, c.msgtype), t * 1e-9


def read_run(paths, scans='/scan_deskewed', extra=()):
    """Return the odometry tracks {config: (t, x, y, yaw)}, the scans [(t, points)] and any extra topics [(topic, message, t)]."""
    inv = {v: k for k, v in TOPICS.items()}; O = {k: [] for k in CONFIGS}; S, X = [], []
    for tp, m, t in messages(paths, set(inv) | {scans} | set(extra)):
        if tp in inv: q = m.pose.pose; O[inv[tp]].append((stamp(m.header), q.position.x, q.position.y, yaw(q.orientation)))
        if tp == scans: S.append((stamp(m.header), scan_xy(m)))
        if tp in extra: X.append((tp, m, t))
    T = {}
    for k, v in O.items():
        if v: a = np.array(sorted(v)); a = a[np.r_[True, np.diff(a[:, 0]) > 0]]; a[:, 3] = np.unwrap(a[:, 3]); T[k] = a.T
    S.sort(key=lambda z: z[0]); return T, S, X


def at(track, t): return np.array([np.interp(t, track[0], track[i]) for i in (1, 2, 3)])


def median_between(track, a, b):
    g = (track[0] >= a) & (track[0] <= b); return np.median(track[1:, g], axis=1) if g.sum() >= 3 else at(track, (a + b) / 2)
