"""Find people walking near the robot in the laser scans of a run, without a camera and without ROS.
A scan point belongs to a candidate if it lies in the free space of the map, away from every wall. Candidates are grouped, followed from scan to scan, and kept only if they walk.
Usage: python scripts/people.py E3on [more runs]   writes data/people.csv (run, person, time, position and direction of walking in the map)"""
import csv, math, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from odomlib import Matcher, at, comp, load_map, read_csv, read_run, rel

WALL, REACH, GAP, WIDE = .22, 8., .45, 1.0          # m: least distance from a wall, range used, gap between two groups, widest group
LEG = .07                                           # m: the laser hits the near side of the legs, the body is a little further away
GATE, LOST = .55, 1.2                               # m around the predicted position; s without a point before a track ends
WALK, TIME, SEEN = 1.5, 1.5, .9                     # a person: extent of the path (m), duration (s), share of the scans that show the candidate


def reference(T, scans, S, M):
    """Path between the stops: scan-to-map registration, followed from scan to scan and seeded by the odometry increment.
    Each leg is followed forwards from its first stop and, if that does not arrive at the next stop, backwards from there; the two are joined where they agree."""
    st = np.array([t for t, _ in scans]); K = T['DA_LIW' if 'DA_LIW' in T else 'no_wheel']; pose = lambda r: np.array([float(r['ref_' + c]) for c in ('x', 'y', 'yaw')]); mid = [(float(r['t_from']) + float(r['t_to'])) / 2 for r in S]; mid[0], mid[-1] = float(S[0]['t_from']), float(S[-1]['t_to'])

    def follow_scan(idx, p):
        out = []; last = st[idx[0]]
        for i in idx: g = comp(p, rel(at(K, last), at(K, st[i]))); q = M.match(scans[i][1], g); p = q[0] if q and q[1] > .35 and q[2] < .1 else g; out.append(p); last = st[i]
        out = np.array(out); out[:, 2] = np.unwrap(out[:, 2]); return out
    R = []
    for a, b, ta, tb in zip(S[:-1], S[1:], mid[:-1], mid[1:]):
        i0, i1 = np.searchsorted(st, [ta, tb]); idx = np.arange(i0, i1, 2); F = follow_scan(idx, pose(a)); miss = np.hypot(*(F[-1] - pose(b))[:2])
        if miss > .15:
            B = follow_scan(idx[::-1], pose(b))[::-1]; d = np.hypot(*(F - B)[:, :2].T); near = np.flatnonzero(d < .05); j = near[-1] if len(near) else int(np.argmin(d)); print(f"  leg {a['stop']}-{b['stop']}: joined at {st[idx[j]] - ta:.0f} s of {tb - ta:.0f} s, {d[j]:.3f} m apart (forward path misses the stop by {miss:.2f} m)"); F = np.r_[F[:j], B[j:]]
        R += [(st[i], *p) for i, p in zip(idx, F)]
    R = np.array(R).T; R[3] = np.unwrap(R[3]); return R


def groups(P):
    """Single-linkage groups of points closer than GAP."""
    n = len(P); lab = -np.ones(n, int); k = 0
    for i in range(n):
        if lab[i] >= 0: continue
        todo = [i]; lab[i] = k
        while todo:
            j = todo.pop(); nb = np.flatnonzero((lab < 0) & (np.hypot(*(P - P[j]).T) < GAP)); lab[nb] = k; todo += list(nb)
        k += 1
    return [P[lab == j] for j in range(k)]


def candidates(scans, R, m, wall=WALL):
    D = distance_transform_edt(m['img'] >= 90) * m['res']; free = m['img'] > 250; out = []
    for t, X in scans:
        if not R[0, 0] <= t <= R[0, -1]: continue
        p = at(R, t); c, s = math.cos(p[2]), math.sin(p[2]); X = X[np.hypot(*X.T) < REACH]; W = X @ np.array([[c, s], [-s, c]]) + p[:2]
        u = ((W[:, 0] - m['ox']) / m['res']).astype(int); v = (m['h'] - 1 - (W[:, 1] - m['oy']) / m['res']).astype(int); g = (u >= 0) & (u < free.shape[1]) & (v >= 0) & (v < m['h']); W, u, v = W[g], u[g], v[g]
        W = W[free[v, u] & (D[v, u] > wall)]
        out.append((t, p, [q for q in groups(W) if len(q) >= 3 and np.ptp(q, 0).max() < WIDE]))
    return out


def follow(C):
    live, done = [], []
    for t, p, G in C:
        z = [q.mean(0) for q in G]; free = set(range(len(z)))
        for k in sorted(live, key=lambda k: -len(k['t'])):
            dt = t - k['t'][-1]; e = k['x'][-1] + k['v'] * dt; d = {j: np.hypot(*(z[j] - e)) for j in free}
            j = min(d, key=d.get) if d else None
            if j is not None and d[j] < GATE + .3 * dt:
                free.discard(j); k['t'].append(t); k['x'].append(z[j]); a = max(0, len(k['t']) - 8)
                if k['t'][-1] - k['t'][a] > .25: k['v'] = np.clip((k['x'][-1] - k['x'][a]) / (k['t'][-1] - k['t'][a]), -2, 2)
        done += [k for k in live if t - k['t'][-1] > LOST]; live = [k for k in live if t - k['t'][-1] <= LOST]
        live += [dict(t=[t], x=[z[j]], v=np.zeros(2)) for j in free]
    return done + live


def smooth(k, w=.35):
    t = np.array(k['t']); X = np.array(k['x']); tt = np.arange(t[0], t[-1] + 1e-6, .08); K = np.exp(-.5 * ((tt[:, None] - t) / w) ** 2); Y = []
    for i, ti in enumerate(tt):                      # local straight-line fit
        A = np.c_[np.ones(len(t)), t - ti]; WA = A * K[i][:, None]; Y.append(np.linalg.lstsq(WA.T @ A + 1e-9 * np.eye(2), WA.T @ X, rcond=None)[0].ravel())
    return tt, np.array(Y)                           # x, y, vx, vy


def people(run, root, bags=None):
    S = [r for r in read_csv(root / 'data' / 'stops.csv') if r['run'] == run]; T, scans, _ = read_run([str(b) for b in bags or [root / 'bags' / f'{run}.bag']]); m = load_map(root / 'map' / 'map.yaml'); R = reference(T, scans, S, Matcher(m)); st = np.array([t for t, _ in scans]); out = []
    for k in follow(candidates(scans, R, m)):
        n = np.sum((st >= k['t'][0]) & (st <= k['t'][-1]))
        if k['t'][-1] - k['t'][0] < TIME or len(k['t']) < SEEN * n: continue
        t, Y = smooth(k); d = Y[:, :2] - np.array([at(R, z)[:2] for z in t]); Y[:, :2] += LEG * d / np.hypot(*d.T)[:, None]
        if np.hypot(*np.ptp(Y[:, :2], 0)) >= WALK: out.append((t, Y, len(k['t']) / n))
    return S, R, sorted(out, key=lambda o: o[0][0])


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent; rows = []
    for run in sys.argv[1:]:
        S, R, P = people(run, root); t0 = R[0, 0]; print(run, len(P), 'tracks')
        for n, (t, Y, k) in enumerate(P):
            d = np.array([np.hypot(*(Y[i, :2] - at(R, t[i])[:2])) for i in range(len(t))]); print(f'  {n + 1:2d}  {t[0] - t0:6.1f}-{t[-1] - t0:6.1f} s  from ({Y[0, 0]:6.2f},{Y[0, 1]:6.2f}) to ({Y[-1, 0]:6.2f},{Y[-1, 1]:6.2f})  seen in {100 * k:.0f} % of the scans  closest to the robot {d.min():.2f} m')
            rows += [(run, n + 1, f'{a:.3f}', *(f'{b:.3f}' for b in y[:2]), f'{math.atan2(y[3], y[2]):.3f}') for a, y in zip(t, Y)]
    with open(root / 'data' / 'people.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['run', 'person', 't', 'x', 'y', 'direction']); w.writerows(rows)
