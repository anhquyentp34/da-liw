"""Recompute the errors behind Fig. 3 of the paper: Experiments 4 and 5 with the dynamic scan filter off and on, without ROS.
Usage: python scripts/figure3.py        (about a minute)

WO, SRF + deskew (filter on) and DA-LIW (filter on) are the odometries recorded during the runs. For "filter off", SRF was run again on the deskewed scans of the same
recordings, without removing any beam; its output is in data/figure3/*_srf_filter_off.csv and this script fuses it with the recorded wheels and gyroscope."""
import numpy as np
from filter_replay import fuse, load, root, srf_velocity
from odomlib import leg_error, median_between, read_csv, read_run, rms

wrong = 0
PAPER = {('E4', 'WO', 'wide'): 3.09, ('E4', 'DA-LIW, filter on', 'wide'): .60, ('E5', 'WO', 'narrow'): 4.83, ('E5', 'DA-LIW, filter on', 'narrow'): .89}      # Table 1
for run in ('E4', 'E5'):
    bag = str(root / 'bags' / f'{run}.bag'); live = read_run([bag])[0]; D = dict(load(bag)); D['srf'], D['cov'] = [], {}
    A = np.genfromtxt(root / 'data' / 'figure3' / f'{run}_srf_filter_off.csv', delimiter=',', names=True)
    for r in A: D['srf'].append((r['t'], r['t_arrival'], r['vx'], r['vy'], r['yaw'], r['yaw_var'])); D['cov'][int(round(r['t'] * 1e6))] = (r['t_arrival'], [r[c] for c in ('c00', 'c01', 'c02', 'c11', 'c12', 'c22')])
    tracks = {'WO': live['WO'], 'SRF + deskew, filter off': np.vstack([A['t'], A['x'], A['y'], np.unwrap(A['yaw'])]), 'SRF + deskew, filter on (Table 1)': live['SRF_deskew'],
              'DA-LIW, filter off': fuse(D, srf_velocity(D)), 'DA-LIW, filter on': live['DA_LIW']}
    S = [r for r in read_csv(root / 'data' / 'stops.csv') if r['run'] == run]; L = [r for r in read_csv(root / 'data' / 'legs.csv') if r['run'] == run]; g = np.array([r['group'] for r in L])
    print(f'{run}: RMS end-of-leg position error (m) | largest error and its leg')
    for name, T in tracks.items():
        P = [median_between(T, float(r['t_from']), float(r['t_to'])) for r in S]; R = [np.array([float(r['ref_' + c]) for c in ('x', 'y', 'yaw')]) for r in S]
        e = np.array([leg_error(R[i], R[i + 1], P[i], P[i + 1])[1] for i in range(len(L))]); k = int(e.argmax())
        print(f'  {name:36s}', '  '.join(f'{q} {rms(e[g == q]):.2f}' for q in sorted(set(g), reverse=True)), f'| {e[k]:.2f} on {L[k]["leg"]}, lap {L[k]["lap"]}')
        for (r_, n_, q_), v in PAPER.items(): wrong += r_ == run and n_ == name and abs(rms(e[g == q_]) - v) > .0051
        if run == 'E4' and name == 'SRF + deskew, filter off': wrong += abs(e[k] - 8.4) > .051                                                                    # text of Experiment 4
print('ALL NUMBERS AGREE WITH THE PAPER' if not wrong else f'{wrong} NUMBERS DIFFER FROM THE PAPER')
