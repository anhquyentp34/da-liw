"""Merge the recordings of one run into one small bag that holds only what the evaluation needs. The original files are opened for reading only.
Camera data, body tracking, log messages and commands are NOT copied; the script stops if an image topic would end up in the output.
Usage: python scripts/make_release_bag.py bags/E5.bag main.bag ekfcmp.bag extra.bag"""
import hashlib, heapq, sys
from pathlib import Path
from rosbags.rosbag1 import Reader, Writer
KEEP = ['/scan', '/scan_deskewed', '/scan_srf', '/zed_imu', '/wheel_encoder_joint_states', '/odom_wheel', '/odom_srf', '/srf_cov_odo', '/odometry/filtered', '/odometry/filtered_si', '/odometry/filtered_wi', '/tf_static', '/move_base/goal', '/move_base/result']
out, src = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]; assert src and not out.exists(), f'{out} exists already, or no input'
rd = [Reader(p) for p in src]; [r.open() for r in rd]; seen, pairs = set(), []
for i, r in enumerate(rd):
    for c in r.connections:
        if c.topic in KEEP and (c.topic, 'x') not in {(t, 'x') for t, j in seen if j != i}: pairs.append((i, c)); seen.add((c.topic, i))   # a topic recorded twice is taken from the first bag
w = Writer(out); w.set_compression(Writer.CompressionFormat.BZ2); w.open(); cid, n = {}, {}
for i, c in pairs:
    assert 'Image' not in c.msgtype and 'image' not in c.topic, c.topic
    if c.topic not in cid: cid[c.topic] = w.add_connection(c.topic, c.msgtype, msgdef=getattr(c.msgdef, 'data', c.msgdef), md5sum=c.digest)


def stream(i):
    con = [c for j, c in pairs if j == i]
    if con: yield from ((t, i, k, c.topic, bytes(raw)) for k, (c, t, raw) in enumerate(rd[i].messages(connections=con)))


for t, _, _, topic, raw in heapq.merge(*(stream(i) for i in range(len(rd)))): w.write(cid[topic], t, raw); n[topic] = n.get(topic, 0) + 1
w.close(); [r.close() for r in rd]
for k in KEEP: print(f'  {k:32s}{n.get(k, 0):8d}' + ('' if k in n else '   not recorded'))
print(f'{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}  {out.stat().st_size / 1e6:.0f} MB (inputs {sum(p.stat().st_size for p in src) / 1e6:.0f} MB)')
