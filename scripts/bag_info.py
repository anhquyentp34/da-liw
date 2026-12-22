"""What was recorded, when, at which rate, and how noisy the sensors are while the robot waits at the stops.
Usage: python scripts/bag_info.py E5 bags/E5.bag"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from odomlib import messages, read_csv, stamp

run, bag = sys.argv[1], Path(sys.argv[2]); LOCAL = timezone(timedelta(hours=7)); kind, times = {}, {}
with AnyReader([bag]) as r:
    t0, t1 = r.start_time * 1e-9, r.end_time * 1e-9
    for c, t, _ in r.messages(): kind[c.topic] = c.msgtype.split('/')[-1]; times.setdefault(c.topic, []).append(t * 1e-9)
print(f'{bag.name}: {datetime.fromtimestamp(t0, LOCAL):%d %B %Y, %H:%M:%S} to {datetime.fromtimestamp(t1, LOCAL):%H:%M:%S} (UTC+7), {t1 - t0:.0f} s\n')
print(f'{"topic":32s}{"type":26s}{"messages":>9s}{"rate (Hz)":>11s}')                     # mean rate, without gaps longer than three periods
for k in sorted(kind):
    d = np.diff(times[k]); rate = f'{1 / np.mean(d[d < 3 * np.median(d)]):.1f}' if len(d) > 50 else ''
    print(f'{k:32s}{kind[k]:26s}{len(times[k]):9d}{rate:>11s}')

s = [q for q in read_csv(Path(__file__).resolve().parent.parent / 'data' / 'stops.csv') if q['run'] == run]; w = [(float(q['t_from']), float(q['t_to'])) for q in s]; rest = lambda t: next((i for i, (a, b) in enumerate(w) if a <= t <= b), None)
gyro, scan = {}, {}
for topic, m, _ in messages([bag], {'/zed_imu', '/scan'}):
    i = rest(stamp(m.header))
    if i is None: continue
    if topic == '/zed_imu': gyro.setdefault(i, []).append(m.angular_velocity.z)
    else: scan.setdefault(i, []).append(np.asarray(m.ranges, float))
sd, lost = [], []
for v in scan.values():
    k = min(map(len, v)); a = np.array([x[:k] for x in v]); a[~np.isfinite(a) | (a <= 0)] = np.nan; lost.append(np.isnan(a).mean()); ok = np.isfinite(a).sum(0) > .8 * len(a)
    if len(a) > 10 and ok.any(): sd.append(np.nanmedian(np.nanstd(a[:, ok], 0)))
print(f'\nWhile the robot waits at its {len(w)} stops (median over the stops):')
print(f'  yaw rate of the gyroscope: standard deviation {np.degrees(np.median([np.std(v) for v in gyro.values()])):.2f} deg/s')
print(f'  range of one laser beam: standard deviation {1000 * np.median(sd):.0f} mm; {100 * np.median(lost):.0f} % of the beams have no return')
