"""From the raw recording of one run to its leg errors, without ROS and without any intermediate file of the authors.
1. At each stop the deskewed scans are registered to the map from 27 poses around the waypoint (no odometry is used); the pose is the median over the stop.
2. Each odometry is read from the bag at the same stops, aligned at the start of every leg and compared at its end.
Usage: python scripts/bag_to_table.py E5 bags/E5.bag"""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from odomlib import CONFIGS, LABEL, Matcher, at, leg_error, load_map, median_between, read_csv, read_run, rms, wrap

root = Path(__file__).resolve().parent.parent; run, bags = sys.argv[1], sys.argv[2:]
S = [r for r in read_csv(root / 'data' / 'stops.csv') if r['run'] == run]
print(f'{run}: {len(S)} stops; reading {len(bags)} bag(s) ...'); T, scans, _ = read_run(bags); ts = np.array([t for t, _ in scans]); M = Matcher(load_map(root / 'map' / 'map.yaml'))
print('odometries in the bag:', ', '.join(LABEL[c] for c in T)); ref, far = [], []
for r in S:
    a, b = float(r['t_from']), float(r['t_to']); k = np.where((ts >= a) & (ts <= b))[0]; first = M.from_grid(scans[k[len(k) // 2]][1], [float(r['goal_' + c]) for c in ('x', 'y', 'yaw')])
    P = [M.match(scans[i][1], first[0]) for i in k]; P = np.array([p[0] for p in P if p]); P[:, 2] = np.unwrap(P[:, 2]); p = np.median(P, 0); ref.append(p)
    d = 100 * np.hypot(p[0] - float(r['ref_x']), p[1] - float(r['ref_y'])); far.append(d)
    print(f"  stop {r['stop']:>2s} lap {r['lap']}: x {p[0]:8.3f}  y {p[1]:8.3f}  yaw {np.degrees(wrap(p[2])):7.2f} deg  points matched {100 * first[1]:3.0f} %  distance to data/stops.csv {d:5.1f} cm")
print(f'reference poses: median distance to data/stops.csv {np.median(far):.1f} cm, largest {max(far):.1f} cm\n')

INFO = [r for r in read_csv(root / 'data' / 'legs.csv') if r['run'] == run]; old = {}        # the values behind the paper, only for the comparison in brackets
q = lambda r, k: [float(r[f'{k}_{c}']) for c in ('x', 'y', 'yaw')]
for a, b, i in zip(S[:-1], S[1:], INFO): old[(i['leg'], a['lap'])] = dict({c: leg_error(q(a, 'ref'), q(b, 'ref'), q(a, c), q(b, c))[1] for c in CONFIGS if a[c + '_x']}, group=i['group'])
if run == 'E2b' and 'DA_LIW' in T: T['no_wheel'] = T.pop('DA_LIW')      # E2b was navigated with DA-LIW w/o wheel, on the topic that carries DA-LIW elsewhere
print(f"{'leg':>5s} {'lap':>3s} {'length':>7s}" + ''.join(f'{LABEL[c]:>19s}' for c in T) + '   position error (m); in brackets: paper'); G = defaultdict(list)
for i in range(len(S) - 1):
    a, b = S[i], S[i + 1]; nm = (f"{a['stop']}-{b['stop']}", a['lap']); o = old[nm]; ln = ''
    for c in T:
        pa, pb = [median_between(T[c], float(q['t_from']), float(q['t_to'])) for q in (a, b)]; L, e, al, _ = leg_error(ref[i], ref[i + 1], pa, pb); ln += f'{e:9.2f}' + (f' ({o[c]:.2f})' if c in o else '       ') + '   '
        G[o['group'], c].append((e, o.get(c, np.nan)))
    print(f'{nm[0]:>5s} {nm[1]:>3s} {L:7.2f}{ln}  {o["group"]}')
print()
for g in dict.fromkeys(k[0] for k in G):
    print(f'RMS {g} ({max(len(v) for k, v in G.items() if k[0] == g)} legs): ' + '; '.join(f'{LABEL[c]} {rms([e for e, _ in G[g, c]]):.2f} ({rms([p for _, p in G[g, c]]):.2f})' for c in T))
