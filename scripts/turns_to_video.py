"""Play back the twelve in-place turns of the second session of Experiment 1 as a video, without ROS.
Every recording holds the deskewed scan and the headings of SRF computed twice from the same turn: from the raw scan and from the deskewed scan. The reference is the registration of the scan to the map.
The points of the lower plot are the errors used in the paper (data/turns.csv). The curves are computed here from the recordings.
Usage: python scripts/turns_to_video.py video/E1.mp4 bags/E1 [--speed 3] [--still TURN:SECONDS]"""
import argparse, math, subprocess
from pathlib import Path
import cv2, matplotlib, numpy as np
from PIL import Image, ImageDraw, ImageFont
from odomlib import Matcher, load_map, messages, read_csv, scan_xy, stamp, yaw
from symbols import I, SH, robot

A = argparse.ArgumentParser(); A.add_argument('out'); A.add_argument('bags'); A.add_argument('--speed', type=float, default=3); A.add_argument('--fps', type=int, default=25); A.add_argument('--still'); A = A.parse_args()
root = Path(__file__).resolve().parent.parent; W, H = 1600, 900; INK, GREY, LINE = (35, 35, 35), (110, 110, 110), (205, 205, 205); RAW, DESK = (86, 180, 233), (0x00, 0x72, 0xB2); TURN = 4.81                 # deg per rad/s: slope predicted from the sweep time
FT = Path(matplotlib.get_data_path()) / 'fonts/ttf'; font = lambda s, b=False: ImageFont.truetype(str(FT / ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')), s); F = {k: font(*k) for k in ((16, False), (17, False), (18, False), (18, True), (25, True), (30, True))}
m = load_map(root / 'map' / 'map.yaml'); M = Matcher(m); TAB = [r for r in read_csv(root / 'data' / 'turns.csv') if r['session'] == '2']


def load(path):
    sc, O, g = [], {'raw': [], 'desk': []}, []
    for tp, q, _ in messages([path], {'/scan_deskewed', '/re/odom_srf_raw', '/re/odom_srf_desk', '/zed_imu'}):
        if tp == '/scan_deskewed': sc.append((stamp(q.header), scan_xy(q)))
        elif tp == '/zed_imu': g.append((stamp(q.header), q.angular_velocity.z))
        else: O[tp.split('_')[-1]].append((stamp(q.header), yaw(q.pose.pose.orientation)))
    sc.sort(key=lambda z: z[0]); g = np.array(sorted(g)); R = []; p = M.from_grid(sc[0][1], (-1.7, -28.5, .08))[0]
    for t, X in sc:
        if R: q = M.match(X, (p[0], p[1], p[2] + np.interp(t, g[:, 0], g[:, 1]) * (t - R[-1][0]))); p = q[0] if q else p
        R.append((t, *p))
    R = np.array(R); R[:, 3] = np.unwrap(R[:, 3]); mv = g[np.abs(g[:, 1]) > .05, 0]; a, b = mv[0] - .8, mv[-1] + .8; T = {}
    still = lambda t, y: np.median(y[(t > a - .7) & (t < a + .6)])
    for k, v in O.items(): v = np.array(sorted(v)); y = np.unwrap(v[:, 1]); T[k] = (v[:, 0], y - still(v[:, 0], y))
    y0 = still(R[:, 0], R[:, 3]); return dict(scans=sc, R=R, T=T, a=a, b=b, y0=y0)


def text(img, x, y, s, k=(17, False), col=INK, anchor='la'):
    f = F[k]; b = f.getbbox(s, anchor='la'); tw, th = b[2] + 2, b[3] + 3; X_ = max(0, int(x - (tw if anchor[0] == 'r' else tw / 2 if anchor[0] == 'm' else 0))); Y_ = int(y); y2, x2 = min(H, Y_ + th), min(W, X_ + tw)
    im = Image.fromarray(img[Y_:y2, X_:x2]); ImageDraw.Draw(im).text((0, 0), s, font=f, fill=col); img[Y_:y2, X_:x2] = np.asarray(im)


MX, MY, MS = 24, 92, 784; K = MS / 7.0; LX = 860; AX, AY, AW, AH = 910, 372, 650, 176; BX, BY, BW, BH = 910, 662, 650, 176; LO, HI = -1., 6.
ay = lambda e: AY + AH - (np.asarray(e, float) - LO) / (HI - LO) * AH; by = lambda e: BY + BH - (np.asarray(e, float) - LO) / (HI - LO) * BH; ax = lambda d: AX + np.asarray(d, float) / 375 * AW; bx = lambda w: BX + (np.asarray(w, float) + 1.15) / 2.3 * BW


def dash(img, p, q, col, w, on=12, off=8):
    p, q = np.array(p, float), np.array(q, float); L = np.hypot(*(q - p)); u = (q - p) / L
    for s in np.arange(0, L, on + off): cv2.line(img, tuple(I(p + s * u).tolist()), tuple(I(p + min(L, s + on) * u).tolist()), col, w, cv2.LINE_AA, SH)


def ring(img, p, col): cv2.circle(img, tuple(I(p).tolist()), int(I(6)), (255, 255, 255), -1, cv2.LINE_AA, SH); cv2.circle(img, tuple(I(p).tolist()), int(I(6)), col, 2, cv2.LINE_AA, SH)
def dot(img, p, col): cv2.circle(img, tuple(I(p).tolist()), int(I(6.5)), col, -1, cv2.LINE_AA, SH)


page = np.full((H, W, 3), 255, np.uint8); text(page, 24, 14, 'Experiment 1: turning in place, second session, twelve turns', (25, True)); text(page, 24, 54, f'Playback of the recorded sensor data at {A.speed:g}x. All headings start together before each turn; the pauses between the turns are cut.', (16, False), GREY)
y = 176
cv2.line(page, (LX, y + 11), (LX + 40, y + 11), (0, 0, 0), 4, cv2.LINE_AA); text(page, LX + 54, y, 'Reference: the scan registered to the map', (18, False)); y += 32
dash(page, (LX, y + 11), (LX + 40, y + 11), RAW, 4); text(page, LX + 54, y, 'SRF, raw scan: heading, and the scan drawn at that heading', (18, False)); y += 32
cv2.line(page, (LX, y + 11), (LX + 40, y + 11), DESK, 4, cv2.LINE_AA); text(page, LX + 54, y, 'SRF + deskew: heading, and the scan drawn at that heading', (18, False))
text(page, LX, AY - 48, 'Heading error while the robot turns (°)', (18, True)); text(page, LX, BY - 48, 'Heading error after the turn (°)', (18, True)); text(page, AX + AW, AY + AH + 10, 'angle turned (°)', (16, False), GREY, 'ra'); text(page, BX + BW, BY + BH + 30, 'commanded turn rate (rad/s)', (16, False), GREY, 'ra')
for f, X0, X1 in ((ay, AX, AX + AW), (by, BX, BX + BW)):
    for e in (0, 2, 4, 6): cv2.line(page, (X0, int(f(e))), (X1, int(f(e))), (150, 150, 150) if e == 0 else LINE, 1); text(page, X0 - 8, int(f(e)) - 10, str(e), (16, False), GREY, 'ra')
for d in (0, 90, 180, 270, 360): cv2.line(page, (int(ax(d)), AY + AH), (int(ax(d)), AY + AH + 5), GREY, 1); text(page, ax(d), AY + AH + 8, str(d), (16, False), GREY, 'ma') if d < 270 else None
for w in (-1, -.6, -.3, 0, .3, .6, 1): text(page, bx(w), BY + BH + 6, f'{w:g}'.replace('-', '−'), (16, False), GREY, 'ma')
for s in (-1, 1): dash(page, (bx(0), by(0)), (bx(1.1 * s), by(1.1 * TURN)), (120, 120, 120), 2, 8, 6)
text(page, bx(0), by(5.6), 'dashed: predicted from the sweep time', (16, False), GREY, 'ma')
gm = np.where(m['img'] < 90, 125, np.where(m['img'] > 250, 255, 234)).astype(np.uint8)


def scene(D, n):
    """Everything that does not change during turn n."""
    f = page.copy(); c = np.median(D['R'][:, 1:3], 0); s_ = m['res'] * K; U = lambda x, y: (MX + MS / 2 + (np.asarray(x) - c[0]) * K, MY + MS / 2 - (np.asarray(y) - c[1]) * K); o = U(m['ox'], m['oy'] + m['h'] * m['res'])
    f[MY:MY + MS, MX:MX + MS] = cv2.warpAffine(gm, np.float32([[s_, 0, o[0] + s_ / 2 - .5 - MX], [0, s_, o[1] + s_ / 2 - .5 - MY]]), (MS, MS), flags=cv2.INTER_LINEAR, borderValue=234)[..., None]; cv2.rectangle(f, (MX, MY), (MX + MS, MY + MS), LINE, 1)
    w = float(TAB[n]['rate_rad_s']); text(f, LX, 92, f'Turn {n + 1} of {len(TAB)}', (30, True)); text(f, LX, 136, f'{abs(w):g} rad/s, {"counter-clockwise" if w > 0 else "clockwise"}', (18, False), GREY); return f, U


def points(f, k):
    for r in TAB[:k]: w = float(r['rate_rad_s']); ring(f, (bx(w), by(float(r['SRF_raw_deg']))), RAW); dot(f, (bx(w), by(float(r['SRF_deskew_deg']))), DESK)


def frame(D, base, U, t, n):
    f = base.copy(); R = D['R']; i = int(np.clip(np.searchsorted(R[:, 0], t), 0, len(R) - 1)); x, y, _ = R[i, 1:]; ts = R[i, 0]; h = R[i, 3]; H_ = {k: np.interp(ts, *D['T'][k]) + D['y0'] for k in ('raw', 'desk')}; X = D['scans'][i][1]; a, b = U(x, y)
    for k, col, r in (('raw', RAW, 2), ('desk', DESK, 1)):
        c, s = math.cos(H_[k]), math.sin(H_[k]); w = X @ np.array([[c, s], [-s, c]]) + (x, y); u, v = U(w[:, 0], w[:, 1]); g = (u > MX + 4) & (u < MX + MS - 5) & (v > MY + 4) & (v < MY + MS - 5)
        for p, q in zip(u[g], v[g]): cv2.circle(f, tuple(I((p, q)).tolist()), int(I(2.6 if r == 2 else 2.2)), col, -1, cv2.LINE_AA, SH)
    tip = lambda g, L: (a + L * math.cos(g), b - L * math.sin(g)); at0 = lambda z: tuple(I(z).tolist())
    cv2.line(f, at0((a, b)), at0(tip(h, 268)), (0, 0, 0), 3, cv2.LINE_AA, SH); cv2.line(f, at0((a, b)), at0(tip(H_['desk'], 268)), DESK, 3, cv2.LINE_AA, SH); dash(f, (a, b), tip(H_['raw'], 268), RAW, 4); dot(f, tip(H_['desk'], 268), DESK); ring(f, tip(H_['raw'], 268), RAW)
    robot(f, float(a), float(b), h, K, w=2); done = (R[:, 0] >= D['a']) & (R[:, 0] <= t); d = np.degrees(np.abs(R[done, 3] - D['y0']))
    for k, col in (('raw', RAW), ('desk', DESK)):
        e = np.degrees(np.interp(R[done, 0], *D['T'][k]) + D['y0'] - R[done, 3]); e = np.convolve(np.pad(e, 3, 'edge'), np.ones(7) / 7, 'valid') if len(e) > 7 else e
        if len(e) > 1: cv2.polylines(f, [np.c_[I(ax(d)), I(ay(np.clip(e, LO, HI)))].reshape(-1, 1, 2)], False, col, 3, cv2.LINE_AA, SH)
    text(f, W - 30, 100, f'turned {np.degrees(abs(h - D["y0"])):.0f}°', (25, True), INK, 'ra'); return f


order = [Path(A.bags) / f'turn{n + 1:02d}.bag' for n in range(len(TAB))]                     # in the order of data/turns.csv
if A.still:
    n, s = A.still.split(':'); n = int(n) - 1; D = load(order[n]); b, U = scene(D, n); points(b, n + (float(s) > D['b'] - D['a'])); cv2.imwrite(A.out, frame(D, b, U, min(D['b'], D['a'] + float(s)), n)[..., ::-1]); raise SystemExit
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(A.fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', A.out], stdin=subprocess.PIPE); k = 0
for n, q in enumerate(order):
    D = load(q); b, U = scene(D, n); points(b, n)
    for t in np.arange(D['a'], D['b'], A.speed / A.fps): ff.stdin.write(frame(D, b, U, t, n).tobytes()); k += 1
    points(b, n + 1); f = frame(D, b, U, D['b'], n); hold = int(A.fps * (5 if n == len(order) - 1 else .8))
    for _ in range(hold): ff.stdin.write(f.tobytes()); k += 1
    print(f'turn {n + 1}: ends at {k / A.fps:.1f} s of the video', flush=True)
ff.stdin.close(); assert ff.wait() == 0; print('wrote', A.out)
