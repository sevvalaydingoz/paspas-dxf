"""Kubik Bezier oturtma (Schneider, Graphics Gems I, 1990) ve yardimcilar."""
from __future__ import annotations

import numpy as np


def _q(b, t):
    t = np.asarray(t)[..., None]
    mt = 1 - t
    return mt ** 3 * b[0] + 3 * mt ** 2 * t * b[1] + 3 * mt * t ** 2 * b[2] + t ** 3 * b[3]


def _q1(b, t):
    t = np.asarray(t)[..., None]
    mt = 1 - t
    return 3 * mt ** 2 * (b[1] - b[0]) + 6 * mt * t * (b[2] - b[1]) + 3 * t ** 2 * (b[3] - b[2])


def _q2(b, t):
    t = np.asarray(t)[..., None]
    return 6 * (1 - t) * (b[2] - 2 * b[1] + b[0]) + 6 * t * (b[3] - 2 * b[2] + b[1])


def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def straight(p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return np.array([p0, p0 + (p1 - p0) / 3, p0 + 2 * (p1 - p0) / 3, p1])


def _chord_u(pts):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _generate(pts, u, tl, tr):
    p0, p3 = pts[0], pts[-1]
    A0 = tl[None] * (3 * (1 - u) ** 2 * u)[:, None]
    A1 = tr[None] * (3 * (1 - u) * u ** 2)[:, None]
    C = np.array([[np.sum(A0 * A0), np.sum(A0 * A1)], [np.sum(A0 * A1), np.sum(A1 * A1)]])
    tmp = pts - _q(np.array([p0, p0, p3, p3]), u)
    X = np.array([np.sum(A0 * tmp), np.sum(A1 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg = np.linalg.norm(p3 - p0)
    eps = 1e-6 * seg
    if abs(det) > 1e-12:
        al = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        ar = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    else:
        al = ar = 0
    if al < eps or ar < eps:
        al = ar = seg / 3.0
    return np.array([p0, p0 + tl * al, p3 + tr * ar, p3])


def _reparam(b, pts, u):
    d = _q(b, u) - pts
    d1, d2 = _q1(b, u), _q2(b, u)
    num = np.sum(d * d1, axis=1)
    den = np.sum(d1 * d1 + d * d2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = u - np.where(np.abs(den) > 1e-12, num / den, 0)
    return np.clip(nu, 0, 1)


def _max_err(b, pts, u):
    d = np.linalg.norm(_q(b, u) - pts, axis=1)
    i = int(np.argmax(d))
    return d[i], i


def _polish(b, pts, u, tl, tr, e, iters=6):
    """Tolerans saglandiktan sonra segment sayisini artirmadan hatayi azaltir."""
    best, best_e = b, e
    for _ in range(iters):
        u = _reparam(b, pts, u)
        b = _generate(pts, u, tl, tr)
        e2, _ = _max_err(b, pts, u)
        if e2 < best_e - 1e-6:
            best, best_e = b, e2
        else:
            break
    return best


def fit_cubic(pts, tl, tr, err, depth=0, allow_straight=True):
    """allow_straight=False: duz kisayol kullanilmaz (egri boyunca teget surekli kalir; kenar duzeltme)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    if n == 2:
        return [straight(pts[0], pts[1])]
    # tamamen duz mu?
    p0, p1 = pts[0], pts[-1]
    ch = p1 - p0
    L = np.linalg.norm(ch)
    if L > 1e-9 and allow_straight:
        dist = np.abs((pts[:, 0] - p0[0]) * ch[1] - (pts[:, 1] - p0[1]) * ch[0]) / L
        proj = ((pts - p0) @ ch) / (L * L)
        if dist.max() <= err and proj.min() >= -1e-6 and proj.max() <= 1 + 1e-6:
            return [straight(p0, p1)]
    u = _chord_u(pts)
    b = _generate(pts, u, tl, tr)
    e, split = _max_err(b, pts, u)
    if e < err:
        return [_polish(b, pts, u, tl, tr, e)]
    if e < err * 4:
        for _ in range(20):
            u2 = _reparam(b, pts, u)
            b = _generate(pts, u2, tl, tr)
            e, split = _max_err(b, pts, u2)
            if e < err:
                return [_polish(b, pts, u2, tl, tr, e)]
            u = u2
    if depth > 40 or n <= 3:
        return [b]
    split = min(max(split, 1), n - 2)
    tc = _norm(pts[split - 1] - pts[split + 1])
    return (fit_cubic(pts[:split + 1], tl, tc, err, depth + 1, allow_straight) +
            fit_cubic(pts[split:], -tc, tr, err, depth + 1, allow_straight))


def end_tangents(pts, k=3):
    pts = np.asarray(pts, float)
    n = len(pts)
    j = min(k, n - 1)
    tl = _norm(pts[j] - pts[0])
    tr = _norm(pts[n - 1 - j] - pts[-1])
    return tl, tr


def flatten(segs, tol=0.05):
    """Bezier segmentlerini cokgene acar (kiris hatasi ~ tol)."""
    out = []
    for b in segs:
        L = np.linalg.norm(b[1] - b[0]) + np.linalg.norm(b[2] - b[1]) + np.linalg.norm(b[3] - b[2])
        dd = np.linalg.norm(b[0] - 2 * b[1] + b[2]) + np.linalg.norm(b[1] - 2 * b[2] + b[3])
        n = max(1, int(np.ceil(np.sqrt(max(dd, 1e-12) * 0.75 / max(tol, 1e-9)))))
        n = min(max(n, 1), 400)
        if np.allclose(b[1], b[0] + (b[3] - b[0]) / 3) and np.allclose(b[2], b[0] + 2 * (b[3] - b[0]) / 3):
            n = 1
        t = np.linspace(0, 1, n + 1)
        p = _q(b, t)
        out.append(p if not out else p[1:])
    return np.vstack(out) if out else np.zeros((0, 2))


def reverse(segs):
    return [b[::-1].copy() for b in segs[::-1]]


def exact_bbox(loops):
    """Kubik Bezier halkalarinin tam (analitik) kutusu: uc noktalar + turev kokleri."""
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    for segs in loops:
        for b in segs:
            pts = [b[0], b[3]]
            for ax in (0, 1):
                p0, p1, p2, p3 = b[:, ax]
                a = -p0 + 3 * p1 - 3 * p2 + p3
                bq = 2 * (p0 - 2 * p1 + p2)
                c = p1 - p0
                if abs(a) < 1e-12:
                    ts = [-c / bq] if abs(bq) > 1e-12 else []
                else:
                    disc = bq * bq - 4 * a * c
                    ts = [] if disc < 0 else [(-bq + s * np.sqrt(disc)) / (2 * a) for s in (1, -1)]
                pts += [_q(b, np.array([t]))[0] for t in ts if 0 < t < 1]
            P = np.array(pts)
            x0, y0 = min(x0, P[:, 0].min()), min(y0, P[:, 1].min())
            x1, y1 = max(x1, P[:, 0].max()), max(y1, P[:, 1].max())
    return x0, y0, x1, y1
