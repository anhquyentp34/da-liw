"""Play back the recording of one run as a video, without ROS: map, scan, reference path and three odometries, the people around the robot, the error against the reference and the degeneracy of the range-flow solve.
Every odometry is aligned with the reference again at every stop, as for Table 1 of the paper; with --once it is aligned only at the first stop, which shows how the errors add up over the run.
Usage: python scripts/bag_to_video.py E5 video/E5.mp4 bags/E5.bag [--speed 6] [--from S] [--to S] [--title TEXT] [--filter-bag FILE] [--once]
--filter-bag: a bag that holds /scan_srf, the scan after the dynamic scan filter; the removed points are drawn in red. Nothing else is read from it.
The reference path between the stops is the scan-to-map registration, tracked from scan to scan; the paper uses it only at the stops.
People are read from data/people.csv, which people.py computes from the same scans. An ellipse shows where a person is; its size is fixed (0.70 x 0.35 m)."""
import argparse, math, subprocess
from pathlib import Path
import cv2, matplotlib, numpy as np
from PIL import Image, ImageDraw, ImageFont
from odomlib import LABEL, Matcher, at, comp, load_map, messages, read_csv, read_run, rel, scan_xy, stamp
from people import reference
from symbols import I, SH, person, robot

A = argparse.ArgumentParser(); A.add_argument('run'); A.add_argument('out'); A.add_argument('bags', nargs='+'); A.add_argument('--speed', type=float, default=6); A.add_argument('--from', dest='a', type=float); A.add_argument('--to', dest='b', type=float)
A.add_argument('--title', default=''); A.add_argument('--fps', type=int, default=25); A.add_argument('--once', action='store_true'); A.add_argument('--filter-bag'); A.add_argument('--still', type=float, help='write one frame at this time as PNG instead of the video'); A = A.parse_args()
root = Path(__file__).resolve().parent.parent; W, H = 1600, 900; INK, GREY, LINE, BG = (35, 35, 35), (110, 110, 110), (205, 205, 205), (255, 255, 255)
SHOW = {'WO': (0xE6, 0x9F, 0x00), 'SRF_deskew': (0x00, 0x72, 0xB2), 'DA_LIW': (0x00, 0x9E, 0x73)}
FT = Path(matplotlib.get_data_path()) / 'fonts/ttf'; font = lambda s, b=False: ImageFont.truetype(str(FT / ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')), s); F = {k: font(*k) for k in ((16, False), (17, False), (18, False), (18, True), (25, True), (34, True))}

# ---------------------------------------------------------------- data
S = [r for r in read_csv(root / 'data' / 'stops.csv') if r['run'] == A.run]; t0 = float(S[0]['t_from']); tN = float(S[-1]['t_to'])
T, scans, X = read_run(A.bags, extra=('/srf_cov_odo',)); m = load_map(root / 'map' / 'map.yaml'); M = Matcher(m); st = np.array([t for t, _ in scans])
if A.run == 'E2b' and 'DA_LIW' in T: T['no_wheel'] = T.pop('DA_LIW'); SHOW['no_wheel'] = (0xCC, 0x79, 0xA7)      # E2b was navigated with DA-LIW w/o wheel, on the topic that carries DA-LIW elsewhere
used = {k: v for k, v in T.items() if k in SHOW}
kept = {round(stamp(q.header), 4): scan_xy(q) for _, q, _ in messages([A.filter_bag], {'/scan_srf'})} if A.filter_bag else {}
C = np.array([q.data for tp, q, _ in X if tp == '/srf_cov_odo'], float); lt = C[:, 0] + C[:, 1] * 1e-9; a_, b_, c_ = C[:, 2], C[:, 3], C[:, 5]; h_ = np.hypot((a_ - c_) / 2, b_); e1, e2 = (a_ + c_) / 2 + h_, (a_ + c_) / 2 - h_
lam = e1 / np.maximum(e2, 1e-15); ax_ = .5 * np.arctan2(2 * b_, a_ - c_)
R = reference(T, scans, S, M)
CUT = [t0 + .5] if A.once else [t0 + .5] + [(float(r['t_from']) + float(r['t_to'])) / 2 for r in S[1:-1]]           # times at which every odometry starts again from the reference
seg = np.clip(np.searchsorted(CUT, R[0], side='right') - 1, 0, None); ref0 = [at(R, c) for c in CUT]; P = {}
for k in used: o0 = [at(T[k], c) for c in CUT]; P[k] = np.array([comp(ref0[g], rel(o0[g], at(T[k], t)))[:2] for g, t in zip(seg, R[0])])
E = {k: np.hypot(v[:, 0] - R[1], v[:, 1] - R[2]) for k, v in P.items()}; PP = {}
for q in read_csv(root / 'data' / 'people.csv') if (root / 'data' / 'people.csv').exists() else []:
    if q['run'] == A.run: PP.setdefault(q['person'], []).append([float(q[c]) for c in ('t', 'x', 'y', 'direction')])
PP = [np.array(v).T for v in PP.values()]
for v in PP: v[3] = np.unwrap(v[3])
print(len(PP), 'person tracks; reference path:', len(R[0]), 'poses; error at the end (m):', {k: round(float(v[-1]), 2) for k, v in E.items()})

# ---------------------------------------------------------------- static picture
MX, MY, MW, MH = 24, 92, 600, 784; x0, x1, y0, y1 = R[1].min() - 2.2, R[1].max() + 2.2, R[2].min() - 2.2, R[2].max() + 2.2; sc = min(MW / (x1 - x0), MH / (y1 - y0)); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
U = lambda x, y: (MX + MW / 2 + (np.asarray(x) - cx) * sc, MY + MH / 2 - (np.asarray(y) - cy) * sc); ICON = sc if sc > 38 else 44.; SCAN = (178, 58, 38)
base = np.full((H, W, 3), 255, np.uint8); s_ = m['res'] * sc; o = U(m['ox'], m['oy'] + m['h'] * m['res']); gm = np.where(m['img'] < 90, 125, np.where(m['img'] > 250, 255, 234)).astype(np.uint8)
mp = cv2.warpAffine(gm, np.float32([[s_, 0, o[0] + s_ / 2 - .5 - MX], [0, s_, o[1] + s_ / 2 - .5 - MY]]), (MW, MH), flags=cv2.INTER_AREA if s_ < 1 else cv2.INTER_LINEAR, borderValue=234); base[MY:MY + MH, MX:MX + MW] = mp[..., None]


def text(img, x, y, s, k=(17, False), col=INK, anchor='la'):
    f = F[k]; b = f.getbbox(s, anchor='la'); tw, th = b[2] + 2, b[3] + 3; X_ = max(0, int(x - (tw if anchor[0] == 'r' else tw / 2 if anchor[0] == 'm' else 0))); Y_ = int(y); y2, x2 = min(H, Y_ + th), min(W, X_ + tw)
    im = Image.fromarray(img[Y_:y2, X_:x2]); ImageDraw.Draw(im).text((0, 0), s, font=f, fill=col); img[Y_:y2, X_:x2] = np.asarray(im)


SX, SY, SR, FAR = 1108, 326, 234, 4.; K = SR / FAR; GX, GY, GW, GH = 730, 676, 840, 180               # close-up in the robot frame (FAR metres), error plot
text(base, 24, 14, A.title or f'Run {A.run}', (25, True)); text(base, 24, 54, f'Playback of the recorded sensor data at {A.speed:g}x. ' + ('Every odometry is aligned with the reference once, at the first stop.' if A.once else 'At every stop, every odometry starts again from the reference, as for Table 1.') + (' Symbols on the map are enlarged.' if ICON > sc else ''), (16, False), GREY)
cv2.rectangle(base, (MX, MY), (MX + MW, MY + MH), LINE, 1); text(base, GX, GY - 66, 'Distance from the reference' + (' (m)' if A.once else ' since the last stop (m)'), (18, True)); ym = max(2, max(v[(R[0] <= tN)].max() for k, v in E.items() if k != 'WO') * 1.25); step = 1 if ym < 5 else 2 if ym < 12 else 5
for v in np.arange(0, ym, step): yy = int(GY + GH - v / ym * GH); cv2.line(base, (GX, yy), (GX + GW, yy), LINE, 1); text(base, GX - 8, yy - 10, f'{v:g}', (16, False), GREY, 'ra')
text(base, GX + GW, GY + GH + 8, 'time', (16, False), GREY, 'ra')
for r in S: xx = int(GX + (float(r['t_from']) - t0) / (tN - t0) * GW); cv2.line(base, (xx, GY + GH), (xx, GY + GH + 6), GREY, 1)
ly = 112
for lab, col in [('Reference', (0, 0, 0))] + [(LABEL[k], SHOW[k]) for k in used]: cv2.line(base, (650, ly + 11), (680, ly + 11), col, 4, cv2.LINE_AA); text(base, 690, ly, lab, (18, False)); ly += 32
text(base, 650, ly + 20, 'Degeneracy of', (17, False), GREY); text(base, 650, ly + 42, 'the range-flow solve', (17, False), GREY); LY = ly + 70
cv2.circle(base, (SX, SY), SR, (250, 250, 250), -1, cv2.LINE_AA); cv2.circle(base, (SX, SY), SR, LINE, 2, cv2.LINE_AA)
for q in (1, 2, 3): cv2.circle(base, (SX, SY), int(K * q), (228, 228, 228), 1, cv2.LINE_AA)
text(base, SX, SY + SR + 8, f'Close-up in the robot frame, heading up, radius {FAR:g} m, to scale', (16, False), GREY, 'ma')
KX = 1388; ky = 112; robot(base, KX, ky + 10, math.pi / 2, 52); text(base, KX + 32, ky, 'robot', (17, False), GREY); ky += 52                    # key of the symbols
if PP: person(base, KX, ky + 10, math.pi / 2, 52, False); text(base, KX + 32, ky - 8, 'person, position', (17, False), GREY); text(base, KX + 32, ky + 13, 'from the laser', (17, False), GREY); ky += 58
for q in (-9, -2, 5, 12): cv2.circle(base, (KX + q, ky + 11), 2, (40, 40, 40), -1, cv2.LINE_AA)
text(base, KX + 32, ky, 'laser scan', (17, False), GREY); ky += 40
if kept: cv2.circle(base, (KX, ky + 11), 5, (230, 0, 40), -1, cv2.LINE_AA); text(base, KX + 32, ky, 'removed by the', (17, False), GREY); text(base, KX + 32, ky + 21, 'dynamic filter', (17, False), GREY); ky += 62
cv2.ellipse(base, (KX, ky + 20), (20, 7), 0, 0, 360, (122, 79, 191), 2, cv2.LINE_AA); text(base, KX + 32, ky, 'shape of the', (17, False), GREY); text(base, KX + 32, ky + 21, 'velocity covariance', (17, False), GREY)
trail = base.copy(); NM = {}
for r in S: NM.setdefault(r['stop'], U(float(r['ref_x']), float(r['ref_y'])))
for n, (u, v) in NM.items(): cv2.circle(trail, (int(u), int(v)), 6, INK, -1, cv2.LINE_AA)


# ---------------------------------------------------------------- frames
def dynamic(t, j):
    f = trail.copy(); p = at(R, t); i = int(np.clip(np.searchsorted(st, t), 1, len(st) - 1)); xy = scans[i][1]; c, s = math.cos(p[2]), math.sin(p[2]); w = xy @ np.array([[c, s], [-s, c]]) + p[:2]; u, v = U(w[:, 0], w[:, 1]); g = (u > MX + 2) & (u < MX + MW - 3) & (v > MY + 2) & (v < MY + MH - 3)
    for a, b in zip(u[g].astype(int), v[g].astype(int)): f[b - 1:b + 2, a - 1:a + 2] = SCAN
    here = [(np.interp(t, q[0], q[1]), np.interp(t, q[0], q[2]), np.interp(t, q[0], q[3]), math.hypot(np.interp(t + .3, q[0], q[1]) - np.interp(t - .3, q[0], q[1]), np.interp(t + .3, q[0], q[2]) - np.interp(t - .3, q[0], q[2])) / .6 > .2) for q in PP if q[0][0] <= t <= q[0][-1]]
    a, b = U(*p[:2]); robot(f, float(a), float(b), p[2], ICON); r = .25 * ICON + 13; cv2.line(f, tuple(I((a + .17 * ICON * c, b - .17 * ICON * s)).tolist()), tuple(I((a + r * c, b - r * s)).tolist()), (0, 0, 0), 2, cv2.LINE_AA, SH)
    for k in used:
        a, b = U(P[k][j, 0], P[k][j, 1])
        if MX < a < MX + MW and MY < b < MY + MH: cv2.circle(f, (int(a), int(b)), 5, SHOW[k], -1, cv2.LINE_AA); cv2.circle(f, (int(a), int(b)), 5, BG, 1, cv2.LINE_AA)
    for x, y, d, go in here:
        a, b = U(x, y)
        if MX + 20 < a < MX + MW - 20 and MY + 20 < b < MY + MH - 20: person(f, float(a), float(b), d, ICON, go)
    for n, (a, b) in NM.items(): text(f, a + 18, b - 32, n, (18, True))
    q = xy[np.hypot(*xy.T) < FAR - .08]; pu, pv = SX - q[:, 1] * K, SY - q[:, 0] * K
    k = np.searchsorted(lt, t); g = slice(max(0, k - 6), k + 1); l = float(np.median(lam[g])) if k else 1.; an = float(np.median(np.unwrap(2 * ax_[g])) / 2); big = min(150, 13 * math.sqrt(l))
    robot(f, SX, SY, math.pi / 2, K); cv2.ellipse(f, (SX, SY), (int(big), 13), -(90 + math.degrees(an)), 0, 360, (122, 79, 191), 2, cv2.LINE_AA)
    for x, y, d, go in here:
        z = rel((*p[:2], p[2]), (x, y, d))
        if math.hypot(*z[:2]) < FAR - .35: person(f, SX - z[1] * K, SY - z[0] * K, z[2] + math.pi / 2, K, go)
    for a, b in zip(pu.astype(int), pv.astype(int)): f[b - 1:b + 2, a - 1:a + 2] = (40, 40, 40)
    kp = kept.get(round(st[i], 4))
    if kp is not None and len(kp) < len(xy):
        from scipy.spatial import cKDTree
        z = q[cKDTree(kp).query(q)[0] > 1e-6]
        for a, b in zip(SX - z[:, 1] * K, SY - z[:, 0] * K): cv2.circle(f, (int(a), int(b)), 5, (230, 0, 40), -1, cv2.LINE_AA)
    text(f, 650, LY, f'\u03bb = {l:.0f}', (34, True), (190, 40, 30) if l > 50 else INK); text(f, 650, LY + 46, 'degenerate' if l > 50 else 'well conditioned' if l < 10 else 'intermediate', (17, False), (190, 40, 30) if l > 50 else GREY)
    done = R[0] <= t; xs = GX + (R[0][done] - t0) / (tN - t0) * GW
    for k_ in used:
        e = E[k_][done]; y_ = GY + GH - e / ym * GH; ok = e <= ym; cut = np.flatnonzero(np.diff(ok.astype(int))) + 1        # values above the axis are not drawn
        cut = np.union1d(cut, np.flatnonzero(np.diff(seg[done])) + 1)
        for a_i in np.split(np.arange(len(e)), cut):
            if len(a_i) > 1 and ok[a_i[0]]: cv2.polylines(f, [np.c_[I(xs[a_i]), I(y_[a_i])].reshape(-1, 1, 2)], False, SHOW[k_], 3, cv2.LINE_AA, SH)
    lx = GX
    for n_, k_ in enumerate(used): text(f, lx, GY - 38, f'{LABEL[k_]}: {E[k_][j]:.2f} m', (18, True), SHOW[k_]); lx += 170 if k_ == 'WO' else 260
    text(f, W - 24, 18, f'{t - t0:5.0f} s of {tN - t0:.0f} s', (18, False), GREY, 'ra'); return f


LAP = [float(r['t_from']) for r in S if r['stop'] == S[0]['stop'] and float(r['t_from']) > t0 + 5 and float(r['t_to']) < tN - 5]; clean = trail.copy()


def grow(j0, j1):
    global trail
    for j in range(j0, j1):                                   # a new lap starts: the older paths fade
        if any(R[0, j] <= z < R[0, j + 1] for z in LAP): draw(j0, j); trail = cv2.addWeighted(trail, .22, clean, .78, 0); j0 = j
    draw(j0, j1)


def draw(j0, j1):
    for col, a in [((0, 0, 0), np.c_[R[1], R[2]])] + [(SHOW[k], P[k]) for k in used]:
        z = a[max(0, j0 - 1):j1 + 1]; u, v = U(z[:, 0], z[:, 1]); g = (u > MX) & (u < MX + MW) & (v > MY) & (v < MY + MH)
        for n in range(1, len(z)):
            if g[n] and g[n - 1] and (col == (0, 0, 0) or seg[max(0, j0 - 1) + n] == seg[max(0, j0 - 1) + n - 1]): cv2.line(trail, (int(I(u[n - 1])), int(I(v[n - 1]))), (int(I(u[n])), int(I(v[n]))), col, 2, cv2.LINE_AA, SH)


a, b = t0 + (A.a or 0), min(tN, t0 + A.b if A.b else tN)
if A.still is not None:
    t = t0 + A.still; j = int(np.clip(np.searchsorted(R[0], t), 0, len(R[0]) - 1)); grow(0, j); cv2.imwrite(A.out, dynamic(t, j)[..., ::-1]); print('wrote', A.out); raise SystemExit
Path(A.out).parent.mkdir(parents=True, exist_ok=True); ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(A.fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', A.out], stdin=subprocess.PIPE)
j = int(np.searchsorted(R[0], a)); grow(0, j); n = 0; hold = A.fps * 2
for t in np.arange(a, b, A.speed / A.fps):
    k = int(np.clip(np.searchsorted(R[0], t), 0, len(R[0]) - 1)); grow(j, k); j = k; f = dynamic(t, j); ff.stdin.write(f.tobytes()); n += 1
for _ in range(hold): ff.stdin.write(f.tobytes())
ff.stdin.close(); assert ff.wait() == 0; print('wrote', A.out, f'({(n + hold) / A.fps:.0f} s of video)')
