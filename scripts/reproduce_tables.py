"""Recompute Tables 1 and 2 and the numbers of the text from the CSV files in data/, and compare them with the paper.
A number passes only if the recomputed value rounds to the printed one.
Usage: python scripts/reproduce_tables.py        (exit code 0 if every number agrees)"""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
from odomlib import CONFIGS, LABEL, leg_error, read_csv, rel, rms
D = Path(__file__).resolve().parent.parent / 'data'; bad = 0


def check(got, paper, digits=2):
    global bad; ok = abs(got - paper) <= .5 * 10 ** -digits + 1e-9; bad += not ok
    return f'{got:.{digits}f}' + ('' if ok else f' [paper {paper}]')


def count(got, paper):
    global bad; bad += got != paper
    return f'{got}' + ('' if got == paper else f' [paper {paper}]')


stops, info = defaultdict(list), defaultdict(list)
for r in read_csv(D / 'stops.csv'): stops[r['run']].append(r)
for r in read_csv(D / 'legs.csv'): info[r['run']].append(r)
pose = lambda r, k: np.array([float(r[f'{k}_{c}']) for c in ('x', 'y', 'yaw')])


def legs(run):
    out = []
    for a, b, i in zip(stops[run][:-1], stops[run][1:], info[run]):
        assert i['leg'] == f"{a['stop']}-{b['stop']}"; z = dict(leg=i['leg'], group=i['group'], towards=i['person_direction'] == 'towards the robot', seen=float(i['person_seen_s'] or 0))
        for c in CONFIGS:
            if a[c + '_x']: z['length'], z[c], z[c + '_al'], _ = leg_error(pose(a, 'ref'), pose(b, 'ref'), pose(a, c), pose(b, c)); z[c + '_len'] = float(np.hypot(*(pose(b, c) - pose(a, c))[:2]))
        out.append(z)
    return out


def columns():
    E4, E5 = legs('E4'), legs('E5'); pick = lambda q, g: [z for z in q if z['group'] == g]
    return [('E2 static', legs('E2')), ('E3 off', legs('E3off')), ('E3 on', legs('E3on')), ('E4 wide', pick(E4, 'wide')), ('E4 other', pick(E4, 'other')), ('E5 narrow', pick(E5, 'narrow')), ('E5 other', pick(E5, 'other'))]


def drift(run, c):
    """Distance from the reference at every stop when the odometry is aligned once, at the first stop."""
    a = stops[run][0]; return [float(np.hypot(*(rel(pose(a, c), pose(b, c)) - rel(pose(a, 'ref'), pose(b, 'ref')))[:2])) for b in stops[run]]


COL = columns(); wide, other4, narrow, other5 = [q for _, q in COL[3:]]; pct = lambda z, c: 100 * z[c + '_al'] / z['length']; R = lambda q, c: rms([z[c] for z in q])
PAPER1 = {'WO': (1.84, 2.28, 1.65, 3.09, 1.70, 4.83, 3.70), 'SRF_deskew': (.31, 1.92, 1.12, .84, .07, 2.81, .10), 'no_lidar': (.64, .72, .48, 1.18, .72, 1.45, 1.86), 'no_wheel': (.26, 2.07, 1.05, .71, .10, 2.32, .18), 'DA_LIW': (.26, 1.03, .74, .60, .28, .89, .31)}
print('TABLE 1  RMS end-of-leg position error (m); number of legs in the first line'); print(f"{'':18s}" + ''.join(f'{n + f" ({len(q)})":>16s}' for n, q in COL))
for c in CONFIGS: print(f'{LABEL[c]:18s}' + ''.join(f'{check(R(q, c), PAPER1[c][j]):>16s}' for j, (_, q) in enumerate(COL)))

print('\nTABLE 2  Recording of E3on replayed with the dynamic scan filter off and on (m)'); F = read_csv(D / 'filter_replay_E3on.csv')
P2 = {('SRF_deskew', 'off'): (2.86, 1.32, 2.61, 1.94, 2.26), ('SRF_deskew', 'on'): (.54, .51, 2.06, .44, 1.12), ('DA_LIW', 'off'): (.47, .33, 1.52, 1.60, 1.14), ('DA_LIW', 'on'): (.39, .23, 1.37, .24, .73)}
print(f"{'':18s}{'filter':>7s}" + ''.join(f'{h:>8s}' for h in ('leg 1', 'leg 2', 'leg 3', 'leg 4', 'RMS')))
for (c, f), p in P2.items(): v = [float(r[c + '_err_m']) for r in F if r['filter'] == f]; print(f'{LABEL[c]:18s}{f:>7s}' + ''.join(f'{check(x, y):>8s}' for x, y in zip(v + [rms(v)], p)))

print('\nEXPERIMENT 1  slope of the heading error against the turn rate, line through the origin (deg per rad/s); prediction for the mean sweep time of 0.084 s', check(np.degrees(.084), 4.81)); T = read_csv(D / 'turns.csv')
for s, k, p, q in (('1', 'SRF_raw', (4.73, 4.46, 5.00), 3.30), ('1', 'SRF_deskew', (.20, .01, .40), .25), ('2', 'SRF_raw', (4.61, 4.32, 4.90), 3.22), ('2', 'SRF_deskew', (.33, -.02, .67), .43), ('live', 'SRF_deskew', (.27, -.05, .59), None)):
    w, e = np.array([(abs(float(r['rate_rad_s'])), float(r[k + '_deg'])) for r in T if r['session'] == s]).T; b = (w @ e) / (w @ w); h = stats.t.ppf(.975, len(w) - 1) * np.sqrt(((e - b * w) ** 2).sum() / (len(w) - 1) / (w @ w)); f = stats.linregress(w, e)
    print(f'  session {s:5s}{k:11s} {len(w):2d} turns: slope', check(b, p[0]), '[', check(b - h, p[1]), ',', check(b + h, p[2]), ']  RMS', check(rms(e), q) if q else f'{rms(e):.2f} (not in the paper)', f'deg;  for comparison, with a free intercept: slope {f.slope:.2f} +- {stats.t.ppf(.975, len(w) - 2) * f.stderr:.2f}, intercept {f.intercept:.2f} deg')
print('  gyroscope, session 1: RMS', check(rms([float(r['gyro_deg']) for r in T if r['gyro_deg']]), 1.59), 'deg')

print('\nEXPERIMENTS 2 AND 3'); e2b = legs('E2b'); both = [pct(z, 'SRF_deskew') for z in COL[0][1] + e2b]; v = [z['SRF_deskew_al'] for z in COL[1][1]]
print('  second run, nobody walking (E2b): SRF + deskew', check(R(e2b, 'SRF_deskew'), .35), 'm, DA-LIW w/o wheel', check(R(e2b, 'no_wheel'), .33), 'm')
print('  SRF + deskew, nobody walking: too long by', check(min(both), 1.6, 1), 'to', check(max(both), 2.6, 1), '%'); print('  SRF + deskew, person, filter off: too long by', check(min(v), 1.0, 1), 'to', check(max(v), 2.8, 1), 'm')

E4, E5 = legs('E4'), legs('E5'); v = [pct(z, 'SRF_deskew') for z in wide if z['towards']]
print(f"\nEXPERIMENT 4\n  {count(len(E4), 24)} legs, {check(sum(z['length'] for z in E4), 206, 0)} m; SRF + deskew on the legs of the wide corridors with a person who walks towards the robot:", ', '.join(check(x, p, 1) for x, p in zip(v, (9.9, 5.9, 1.6))), '% too long')
print('  DA-LIW closer than SRF + deskew on', count(sum(z['DA_LIW'] < z['SRF_deskew'] for z in wide), 2), 'of', len(wide), 'legs of the wide corridors')
for c, p in (('DA_LIW', .82), ('SRF_deskew', 1.65)): print(f'  largest error of a leg, {LABEL[c]}:', check(max(z[c] for z in E4), p), 'm')
for c, p, d in (('DA_LIW', .75, 2), ('SRF_deskew', 1.86, 2), ('WO', 24.8, 1)): print(f'  error at the last stop, {LABEL[c]}:', check(drift('E4', c)[-1], p, d), 'm')

v = sorted(pct(z, 'SRF_deskew') for z in narrow)
print(f"\nEXPERIMENT 5\n  {count(len(E5), 17)} legs, {check(sum(z['length'] for z in E5), 184, 0)} m; SRF + deskew in the narrow corridors:", ', '.join(f'{x:.1f}' for x in v), f'% of the leg; four of them short by {check(-v[3], 17, 0)} to {check(-v[0], 40, 0)} %')
print('  DA-LIW closer than SRF + deskew on', count(sum(z['DA_LIW'] < z['SRF_deskew'] for z in narrow), 4), 'of', len(narrow), 'narrow legs; closer than DA-LIW w/o LiDAR on', count(sum(z['DA_LIW'] < z['no_lidar'] for z in E5), 17), 'of', len(E5), 'legs')
v = [z['DA_LIW_al'] for z in narrow]; print('  DA-LIW in the narrow corridors: too long by', check(min(v), .73), 'to', check(max(v), 1.01), 'm')
for c, p in (('SRF_deskew', 11.8), ('no_wheel', 8.8), ('DA_LIW', 4.3)): print(f'  largest error at a stop when aligned once, {LABEL[c]}:', check(max(drift('E5', c)), p, 1), 'm')
print('  error at the last stop, DA-LIW w/o LiDAR:', check(drift('E5', 'no_lidar')[-1], 2.4, 1), 'm')
q = other4 + other5; print('  outside the corridors: SRF + deskew closer than DA-LIW on', count(sum(z['SRF_deskew'] < z['DA_LIW'] for z in q), 30), f'of {len(q)} legs; RMS', check(R(q, 'SRF_deskew'), .09), 'and', check(R(q, 'DA_LIW'), .29), 'm')
for c, p in (('no_lidar', 10.5), ('DA_LIW', 2.7)): print(f'  {LABEL[c]}: leg length against the reference, median over the {len(E4 + E5)} legs of E4 and E5: +' + check(float(np.median([100 * (z[c + '_len'] / z['length'] - 1) for z in E4 + E5])), p, 1), '%')

G = read_csv(D / 'reference_grid_check.csv'); print('\nREFERENCE\n  grid registration within 5 cm of the first one at', count(sum(float(r['distance_cm']) <= 5 for r in G), 56), 'of', count(len(G), 63), 'stops'); seen = defaultdict(int)
for r in G:
    s = stops[r['run']][seen[r['run']]]; seen[r['run']] += 1; assert s['stop'] == r['stop']
    if float(r['share_grid']) > float(r['share_first']) and s['ref_corrected'] == '0': s.update(ref_x=r['grid_x'], ref_y=r['grid_y'], ref_yaw=r['grid_yaw'])
w = max(abs(R(a, c) - R(b, c)) for (_, a), (_, b) in zip(COL, columns()) for c in CONFIGS); bad += w > .05; print(f'  taking the grid pose wherever it matches more points changes no value of Table 1 by more than {w:.3f} m (paper: 0.05 m)')
print('\nALL NUMBERS AGREE WITH THE PAPER' if not bad else f'\n{bad} NUMBERS DIFFER'); sys.exit(bool(bad))
