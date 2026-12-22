"""Replay the fusion of DA-LIW on the recordings of Experiments 4 and 5, without ROS, and recompute the paragraph "Covariance and wheel scale" of the paper.
Usage: python scripts/filter_replay.py [bags/E4.bag bags/E5.bag]        (a few minutes)

The filter follows robot_localization: state [x y yaw vx vy wz ax ay], process noise times the time step, Joseph update, Mahalanobis gates, 50 Hz cycles that take the
measurements that have ARRIVED and process them in the order of their stamps. It reads the velocity, yaw and covariance that SRF published during the run (SRF itself is not
run again), the wheel speeds and the gyroscope. It is a separate implementation of the filter used on the robot, so small differences from the live runs are expected."""
import math, sys
from pathlib import Path
import numpy as np
from odomlib import leg_error, median_between, messages, read_csv, rms, stamp, wrap, yaw

root = Path(__file__).resolve().parent.parent
Q = np.diag([.14, .14, .1, .05, .05, .025, .03, .03])                                    # process noise per second
WHEELS = ['front_left_wheel_link_joint', 'rear_left_wheel_link_joint', 'rear_right_wheel_link_joint', 'front_right_wheel_link_joint']
RADIUS, S_WHEEL = .0635, .03                                                             # wheel radius (m), standard deviation of the wheel velocity (m/s)
ALPHA, S_MIN, S_MAX, ALONG = 3., .015, .5, 1e-5                                          # inflation and limits of the SRF covariance; small coupling of the solver's yaw
GATE = {'gyro': 3., 'velocity': 2.5, 'yaw': 8.}                                          # Mahalanobis distances


def load(bag):
    """Every measurement with its stamp and the time at which it arrived."""
    D = dict(srf=[], cov={}, wheel=[], gyro=[])
    for topic, m, t in messages([bag], {'/odom_srf', '/srf_cov_odo', '/wheel_encoder_joint_states', '/zed_imu'}):
        if topic == '/odom_srf': D['srf'].append((stamp(m.header), t, m.twist.twist.linear.x, m.twist.twist.linear.y, yaw(m.pose.pose.orientation), m.pose.covariance[35]))
        elif topic == '/srf_cov_odo': s = m.data[0] + m.data[1] * 1e-9; D['cov'][int(round(s * 1e6))] = (t, m.data[2:8])
        elif topic == '/zed_imu': D['gyro'].append((stamp(m.header), t, m.angular_velocity.z, m.angular_velocity_covariance[8]))
        else:
            ix = {n: i for i, n in enumerate(m.name)}
            if len(m.effort) >= len(m.name) and any(m.effort[ix[n]] < .5 for n in WHEELS): continue      # a wheel did not report
            fl, rl, rr, fr = (m.velocity[ix[n]] for n in WHEELS); r = RADIUS / (4 * .7071)
            D['wheel'].append((stamp(m.header), t, r * (fl + rl - rr - fr), r * (-fl + rl + rr - fr)))
    return D


def srf_velocity(D, sigma=None):
    """Velocity of SRF with its covariance: along the eigenvectors of the solve (DA-LIW), or a constant isotropic standard deviation sigma."""
    out, last = [], None
    for s, t, vx, vy, *_ in D['srf']:
        c = D['cov'].get(int(round(s * 1e6)))
        if c is None: continue
        if last is None or s <= last: last = s; continue
        dt, last = s - last, s; c00, c01, c02, c11, c12, c22 = c[1]
        if sigma: S = np.eye(2) * sigma ** 2
        else:
            J = np.array([[1, 0, 0.], [0, 1, ALONG]]); S = J @ np.array([[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]]) @ J.T / dt ** 2
            l, V = np.linalg.eigh(.5 * (S + S.T)); S = V @ np.diag(np.clip(ALPHA * np.maximum(l, 0), S_MIN ** 2, S_MAX ** 2)) @ V.T
        out.append((s, max(t, c[0]) + .002, np.array([vx, vy]), S))
    return out


def fuse(D, velocity=None, wheel_scale=1., tick=.02):
    """Track [t, x, y, yaw] of the filter. velocity=None leaves the laser out (DA-LIW w/o LiDAR)."""
    M = [(s, t, (5,), np.array([w]), np.array([[max(v, 1e-9)]]), GATE['gyro']) for s, t, w, v in D['gyro']]
    if velocity is not None:
        M += [(s, t, (3, 4), z, S, GATE['velocity']) for s, t, z, S in velocity] + [(s, t, (2,), np.array([a]), np.array([[max(v, 1e-9)]]), GATE['yaw']) for s, t, _, _, a, v in D['srf']]
    M += [(s, t + .002, (3, 4), wheel_scale * np.array([vx, vy]), np.eye(2) * S_WHEEL ** 2, GATE['velocity']) for s, t, vx, vy in D['wheel']]
    M.sort(key=lambda z: z[1]); x, P, I, last, track, i, now = np.zeros(8), np.eye(8) * 1e-9, np.eye(8), None, [], 0, M[0][1]
    while i < len(M):
        now += tick; ready = []
        while i < len(M) and M[i][1] <= now: ready.append(M[i]); i += 1
        for s, _, ix, z, S, gate in sorted(ready, key=lambda q: q[0]):
            ix = list(ix)
            if last is None: x[ix] = z; P[np.ix_(ix, ix)] = S; last = s; continue
            d = s - last
            if d > 0:
                c, n = math.cos(x[2]), math.sin(x[2]); vx, vy, ax, ay = x[3], x[4], x[6], x[7]; h = .5 * d * d; F = I.copy()
                F[0, 3], F[0, 4], F[0, 6], F[0, 7] = c * d, -n * d, c * h, -n * h; F[1, 3], F[1, 4], F[1, 6], F[1, 7] = n * d, c * d, n * h, c * h; F[2, 5] = F[3, 6] = F[4, 7] = d
                G = F.copy(); G[0, 2] = (-n * vx - c * vy) * d + (-n * ax - c * ay) * h; G[1, 2] = (c * vx - n * vy) * d + (c * ax - n * ay) * h
                x = F @ x; x[2] = wrap(x[2]); P = G @ P @ G.T + Q * d; last = s
            r = z - x[ix]
            if ix == [2]: r = wrap(r)
            HP = P[ix, :]; W = np.linalg.inv(HP[:, ix] + S)
            if r @ W @ r >= gate ** 2: continue
            K = HP.T @ W; x = x + K @ r; x[2] = wrap(x[2]); A = I.copy(); A[:, ix] -= K; P = A @ P @ A.T + K @ S @ K.T
        if ready: track.append((last, *x[:3]))
    T = np.array(track); T = T[np.r_[True, np.diff(T[:, 0]) > 0]]; T[:, 3] = np.unwrap(T[:, 3]); return T.T


STOPS = {r: [s for s in read_csv(root / 'data' / 'stops.csv') if s['run'] == r] for r in ('E4', 'E5')}; LEGS = {r: [s for s in read_csv(root / 'data' / 'legs.csv') if s['run'] == r] for r in ('E4', 'E5')}


def poses(track, run):
    return [np.array([float(s['ref_' + c]) for c in ('x', 'y', 'yaw')]) for s in STOPS[run]], [median_between(track, float(s['t_from']), float(s['t_to'])) for s in STOPS[run]]


def errors(track, run):
    ref, odo = poses(track, run); return [(g['group'], leg_error(a, b, c, d)[1]) for g, a, b, c, d in zip(LEGS[run], ref[:-1], ref[1:], odo[:-1], odo[1:])]


def table(tracks):
    e = {r: errors(tracks[r], r) for r in tracks}; pick = lambda r, g: [v for k, v in e[r] if k == g]
    return dict(wide=rms(pick('E4', 'wide')), narrow=rms(pick('E5', 'narrow')), other=rms(pick('E4', 'other') + pick('E5', 'other')), E4_other=rms(pick('E4', 'other')), E5_other=rms(pick('E5', 'other')))


if __name__ == '__main__':
    files = sys.argv[1:3] if len(sys.argv) > 2 else [root / 'bags' / 'E4.bag', root / 'bags' / 'E5.bag']; bad = 0
    D = {r: load(f) for r, f in zip(('E4', 'E5'), files)}; vel = {r: srf_velocity(D[r]) for r in D}

    def show(name, t, paper):
        global bad; s = ''
        for k in ('wide', 'narrow', 'other'):
            ok = paper.get(k) is None or f'{t[k]:.2f}' == f'{paper[k]:.2f}'; bad += not ok; s += f'  {k} {t[k]:.4f}' + ('' if paper.get(k) is None else f' (paper {paper[k]:.2f}{"" if ok else ", DIFFERENT"})')
        print(f'{name:44s}{s}')

    print('RMS end-of-leg position error (m): 6 legs in wide corridors (E4), 5 in narrow ones (E5), 30 elsewhere (both)')
    base = table({r: fuse(D[r], vel[r]) for r in D}); show('DA-LIW, replayed', base, dict(wide=.60, narrow=.84, other=.28))
    live = dict(wide=.60, narrow=.89, E4_other=.28, E5_other=.31); far = max(abs(base[k] - v) for k, v in live.items()); print(f'  largest difference from the live values of Table 1: {far:.3f} m (paper: within 0.05 m)'); bad += far > .05
    v = np.concatenate([[math.sqrt(np.trace(S) / 2) for _, _, _, S in vel[r]] for r in D]); print(f'  median size of the covariance: {np.median(v):.3f} m/s'); bad += f'{np.median(v):.2f}' != '0.04'
    for s, paper in ((.04, dict(wide=.68, narrow=.66)), (.15, dict(wide=1.20, narrow=1.13))): show(f'constant standard deviation {s} m/s', table({r: fuse(D[r], srf_velocity(D[r], s)) for r in D}), paper)
    ratio = {}
    for r in D:                                                                          # how much longer the wheels measure a leg, from DA-LIW w/o LiDAR
        ref, odo = poses(fuse(D[r]), r); ratio[r] = np.median([np.hypot(*(b - a)[:2]) / np.hypot(*(d - c)[:2]) for a, b, c, d in zip(odo[:-1], odo[1:], ref[:-1], ref[1:])])
    k = {'E4': 1 / ratio['E5'], 'E5': 1 / ratio['E4']}; print(f"  wheel scale found on the other run: {k['E4']:.3f} for E4, {k['E5']:.3f} for E5")
    show('DA-LIW, wheel scale from the other run', table({r: fuse(D[r], vel[r], k[r]) for r in D}), dict(wide=.36, narrow=.64, other=.21))
    print('ALL NUMBERS AGREE WITH THE PAPER' if not bad else f'{bad} value(s) differ from the paper'); raise SystemExit(bool(bad))
