"""Drawing symbols shared by the videos: the robot as in Fig. 1 of the paper and a person seen from above."""
import math
import cv2, numpy as np

HALF, WHEEL_L, WHEEL_W = .177, .127, .05          # m: half side of the base; the wheel centres lie 0.25 m from the middle, the wheels measure 0.127 m
BODY = (.50, .30)                                 # m: width and depth of a body seen from above, fixed for every person
PERSON, EDGE = (0xCC, 0x79, 0xA7), (0, 0, 0)
SH = 4; I = lambda u: np.round(np.asarray(u, float) * 2 ** SH).astype(np.int32)


def poly(img, P, fill, edge=None, w=1):
    q = I(P).reshape(-1, 1, 2)
    if fill is not None: cv2.fillPoly(img, [q], fill, cv2.LINE_AA, SH)
    if edge is not None: cv2.polylines(img, [q], True, edge, w, cv2.LINE_AA, SH)


def robot(img, u, v, yaw, k, col=(0, 0, 0), w=1, fill=(255, 255, 255), wheels=True):
    """Top view of the four-wheel omni base at pixel (u, v); yaw counter-clockwise from the picture's x axis, k pixels per metre."""
    c, s = math.cos(yaw), math.sin(yaw); f = lambda P: np.array([(u + k * (c * x - s * y), v - k * (s * x + c * y)) for x, y in P])
    poly(img, f([(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF)]), fill, col, w)
    if wheels:
        for cx, cy, a in ((1, 1, -45), (-1, 1, 45), (-1, -1, -45), (1, -1, 45)):
            a = math.radians(a); d, n = np.array([math.cos(a), math.sin(a)]) * WHEEL_L / 2, np.array([-math.sin(a), math.cos(a)]) * WHEEL_W / 2; m = np.array([cx, cy]) * HALF
            poly(img, f([m - d - n, m + d - n, m + d + n, m - d + n]), col, col if k > 40 else None, 1)
        cv2.circle(img, tuple(int(z) for z in I((u, v))), int(I(max(1.8, .035 * k))), col, -1, cv2.LINE_AA, SH)


def person(img, u, v, direction, k, moving=True):
    """A body seen from above: an ellipse, wide across the direction of walking; the arrow points where the person walks."""
    a = np.linspace(0, 2 * math.pi, 40); c, s = math.cos(direction), math.sin(direction); x, y = BODY[1] / 2 * np.cos(a), BODY[0] / 2 * np.sin(a)
    if moving:
        r0, r1 = .5 * BODY[1] * k, .5 * BODY[1] * k + 20; p0, p1 = (u + r0 * c, v - r0 * s), (u + r1 * c, v - r1 * s); cv2.line(img, tuple(I(p0).tolist()), tuple(I(p1).tolist()), EDGE, 2, cv2.LINE_AA, SH)
        h = [(p1[0] + 5 * c, p1[1] - 5 * s), (p1[0] - 5 * c - 5 * s, p1[1] + 5 * s - 5 * c), (p1[0] - 5 * c + 5 * s, p1[1] + 5 * s + 5 * c)]; poly(img, h, EDGE)
    poly(img, np.c_[u + k * (c * x - s * y), v - k * (s * x + c * y)], PERSON, EDGE, 2)
