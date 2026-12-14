import numpy as np, cv2, subprocess, sys, math
from PIL import Image, ImageDraw, ImageFont

IMG = '/root/.claude/uploads/6d4c209d-1df2-565e-a2d7-52ee9481eb2b/7236d8cb-image.jpg'
S = '/tmp/claude-0/s/678422144995/scratchpad'
W, H, FPS, DUR = 1080, 1920, 30, 10.0
NF = int(FPS * DUR)
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{S}/video_noaudio.mp4'
ONLY = [float(a) for a in sys.argv[2:]]
# optional frame range for parallel rendering: env FR=start:end
import os
FR = os.environ.get('FR')

rng = np.random.default_rng(7)

def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
def sss(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)
def lerp(a, b, t): return a + (b - a) * t

# ---------------- plates ----------------
orig = cv2.imread(IMG)[:, :, ::-1].astype(np.float32)
mask = cv2.imread(f'{S}/mask.png', 0).astype(np.float32) / 255
dil = cv2.dilate((mask > 0.05).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(np.float32)
dil = cv2.GaussianBlur(dil, (0, 0), 6)
cols = np.arange(orig.shape[1]); src = np.where(cols + 360 <= orig.shape[1] - 1, cols + 360, cols + 280)
fill = orig[:, np.clip(src, 0, orig.shape[1] - 1)]
clean = orig * (1 - dil[..., None]) + fill * dil[..., None]

x0, cw = 282, 439
def crop(a, interp=cv2.INTER_LANCZOS4):
    return cv2.resize(a[:, x0:x0 + cw], (W, H), interpolation=interp)
def sharpen(a):
    b = cv2.GaussianBlur(a, (0, 0), 2.0)
    return np.clip(a + 0.6 * (a - b), 0, 255)
ORIG = sharpen(np.clip(crop(orig), 0, 255))
CLEAN = sharpen(np.clip(crop(clean), 0, 255))
MASK = np.clip(crop(mask, cv2.INTER_LINEAR), 0, 1)
ratio = cv2.GaussianBlur(np.clip((ORIG + 8) / (CLEAN + 8), 0.25, 1.0).mean(axis=2), (0, 0), 4)
SHADOW = np.where(MASK > 0.3, 1.0, ratio)

ys, xs = np.where(MASK > 0.5)
BY0, BY1 = ys.min(), ys.max()
ENG = np.array([549.0, 1235.0])
GY = 1452.0
CX = 540.0
EC = (540.0, 1478.0); ERX, ERY = 250.0, 80.0   # emblem on the road

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

def noise(scale, seed, shape):
    r = np.random.default_rng(seed).random((shape[0] // scale + 3, shape[1] // scale + 3)).astype(np.float32)
    r = cv2.resize(r, (shape[1] + 3 * scale, shape[0] + 3 * scale), interpolation=cv2.INTER_CUBIC)
    r = r[scale:scale + shape[0], scale:scale + shape[1]]
    return (r - r.mean()) / r.std()
N1 = noise(60, 1, (H, W)) * 0.6 + noise(20, 2, (H, W)) * 0.3 + noise(8, 3, (H, W)) * 0.1
N1 /= N1.std()
def ridged(n, width):  # thin vein lines where noise crosses zero
    return np.exp(-(n / width) ** 2)

# veins on the bike coat (static, surface-attached)
BVEIN = np.clip(ridged(noise(40, 11, (H, W)), 0.07) * 0.8 + ridged(noise(14, 12, (H, W)), 0.05) * 0.5, 0, 1)
BPATCH = ss(-0.2, 0.6, noise(120, 13, (H, W)))
# strands that linger while the symbiote lets go
STRAND = ridged(noise(30, 14, (H, W)), 0.09)

# ---------------- emblem decal (generic RE ring) ----------------
def make_emblem():
    s = 800
    im = Image.new('L', (s, s), 0); d = ImageDraw.Draw(im)
    d.ellipse((20, 20, s - 20, s - 20), outline=255, width=46)
    d.ellipse((110, 110, s - 110, s - 110), outline=255, width=14)
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf', 300)
    bb = d.textbbox((0, 0), 'RE', font=f)
    d.text(((s - (bb[2] - bb[0])) / 2 - bb[0], (s - (bb[3] - bb[1])) / 2 - bb[1]), 'RE', font=f, fill=255)
    for a in range(0, 360, 30):  # notches on ring
        r0, r1 = s / 2 - 60, s / 2 - 20
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        d.line((s / 2 + ca * r0, s / 2 + sa * r0, s / 2 + ca * r1, s / 2 + sa * r1), fill=0, width=18)
    a = np.array(im).astype(np.float32) / 255
    src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
    # ground perspective: far edge narrower
    cx, cy = EC
    dst = np.float32([[cx - ERX * 0.9, cy - ERY], [cx + ERX * 0.9, cy - ERY], [cx + ERX * 1.08, cy + ERY], [cx - ERX * 1.08, cy + ERY]])
    M = cv2.getPerspectiveTransform(src, dst)
    e = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_AREA)
    return cv2.GaussianBlur(e, (0, 0), 0.8)
EMB = make_emblem()
road_l = CLEAN.mean(axis=2, keepdims=True) / 140
EMB_COL = np.array([168, 22, 30], np.float32) * np.clip(road_l, 0.6, 1.3)

# coated (symbiote) version of the bike: black, red sheen, silver highlights, red veins
L = (ORIG @ np.array([0.299, 0.587, 0.114], np.float32)) / 255
spec = np.clip((L - 0.55) / 0.4, 0, 1) ** 1.4
base = 0.03 + 0.18 * L ** 1.6
SILVER = np.array([225, 228, 235], np.float32)
REDS = np.array([190, 18, 30], np.float32)
COAT = (base[..., None] * np.array([255, 235, 240], np.float32)
        + spec[..., None] * lerp(SILVER, REDS, BPATCH[..., None] * 0.8) * 0.9
        + (0.06 * L ** 1.2 * BPATCH)[..., None] * REDS)

# ---------------- symbiote field (half res metaballs) ----------------
HS = 2
gh, gw = H // HS, W // HS
gy, gx = np.mgrid[0:gh, 0:gw].astype(np.float32)
GN = noise(30, 21, (gh + 400, gw + 400)); GN2 = noise(10, 22, (gh + 400, gw + 400))
GP = noise(90, 23, (gh + 400, gw + 400))

def add_blob(F, cx, cy, rx, ryu, ryd, w=1.0):
    cx, cy, rx, ryu, ryd = cx / HS, cy / HS, rx / HS, ryu / HS, ryd / HS
    if rx < 0.5 or ryu < 0.3: return
    x0_ = int(max(cx - 3 * rx, 0)); x1_ = int(min(cx + 3 * rx + 1, gw))
    y0_ = int(max(cy - 3 * ryu, 0)); y1_ = int(min(cy + 3 * ryd + 1, gh))
    if x0_ >= x1_ or y0_ >= y1_: return
    X = gx[y0_:y1_, x0_:x1_]; Y = gy[y0_:y1_, x0_:x1_]
    dy = Y - cy
    ry = np.where(dy < 0, ryu, ryd)
    F[y0_:y1_, x0_:x1_] += w * np.exp(-(((X - cx) / rx) ** 2 + (dy / ry) ** 2))

def chain(F, pts, r0, r1, flat=1.0, bulb=0.0, w=0.9):
    n = len(pts)
    for i, (px, py) in enumerate(pts):
        s = i / max(n - 1, 1)
        r = lerp(r0, r1, s) + bulb * math.exp(-((s - 0.97) / 0.06) ** 2)
        add_blob(F, px, py, r, r * flat, r * flat * 0.9, w)

GT = [(a + rng.uniform(-0.2, 0.2), rng.uniform(0.75, 1.15), rng.uniform(0, 6.28)) for a in np.linspace(0, 2 * np.pi, 11, endpoint=False)]
UT = [(rng.uniform(-1, 1), rng.uniform(0.7, 1.2), rng.uniform(0, 6.28)) for _ in range(8)]
DROPS = [(rng.uniform(0, 2 * np.pi), rng.uniform(0.6, 1.4), rng.uniform(4, 11)) for _ in range(26)]
# bike anchor points the symbiote strands grab while building it
ANCH = [(300, 1330), (830, 1330), (470, 1140), (640, 1180), (405, 1020), (760, 1100), (560, 1300), (860, 1220)]
ANCH_ROOT = [(260, GY + 20), (880, GY + 15), (420, GY + 30), (700, GY + 30), (350, GY + 25), (800, GY + 30), (560, GY + 35), (930, GY + 10)]

# crawl path from off-screen left/front to the emblem
P0 = np.array([-140.0, 1640.0]); P1 = np.array([EC[0], EC[1]])
def path(u):
    u = min(max(u, 0.0), 1.0)
    p = P0 + (P1 - P0) * u
    return p[0], p[1] + math.sin(u * math.pi) * 45 + math.sin(u * 9) * 10

T_ARR = 2.7
def head_u(t):
    s = sss(0.0, T_ARR, t)
    return s + 0.025 * math.sin(t * 7.0) * (1 - s) * s * 4  # surging inchworm motion

def fields(t):
    Fb = np.zeros((gh, gw), np.float32)   # behind the bike
    Ff = np.zeros((gh, gw), np.float32)   # strands in front of the bike
    # ---- crawl ----
    uh = head_u(t)
    merge = sss(T_ARR - 0.3, T_ARR + 0.6, t)
    if t < T_ARR + 0.7:
        n = 15
        for i in range(n):
            s = i / (n - 1)
            u = uh - s * 0.42 * (1 - merge)
            px, py = path(u)
            peri = 1 + 0.28 * math.sin(i * 0.9 - t * 11)
            r = lerp(62, 18, s ** 0.8) * peri * (1 - 0.4 * merge)
            add_blob(Fb, px, py - r * 0.25, r, r * 0.95, r * 0.45, 1.0)
        hx, hy = path(uh)
        dirx, diry = (P1 - P0) / np.linalg.norm(P1 - P0)
        legs = 1 - merge
        for k in range(7):
            a0 = (k - 3) * 0.42 + 0.15 * math.sin(t * 3 + k)
            reach = (60 + 110 * (0.5 + 0.5 * math.sin(t * 7.5 + k * 1.9))) * legs
            ca, sa = math.cos(a0), math.sin(a0)
            fx, fy = dirx * ca - diry * sa, dirx * sa + diry * ca
            pts = []
            for j in range(12):
                s = j / 11
                curl = math.sin(s * 3 + t * 6 + k) * 20 * s
                pts.append((hx + fx * reach * s - fy * curl, hy - 10 + (fy * reach * s + fx * curl) * 0.45 - math.sin(s * math.pi) * 25 * legs))
            chain(Fb, pts, 18, 7, bulb=5)
        # thin tendrils lashing upward from the back while crawling
        for k in range(3):
            bx, by = path(uh - 0.12 - 0.08 * k)
            pts = [(bx + math.sin(s * 4 - t * 8 + k * 2) * 30 * s, by - 30 - s * (90 + 40 * math.sin(t * 4 + k)) * legs) for s in np.linspace(0, 1, 10)]
            chain(Fb, pts, 13, 5, bulb=3)
    # ---- grab the emblem ring ----
    ring = sss(T_ARR - 0.2, T_ARR + 0.8, t) * (1 - sss(T_ARR + 1.6, T_ARR + 2.1, t))
    if ring > 0.01:
        span = math.pi * ring
        for sgn in (1, -1):
            n = 26
            pts = []
            for j in range(n):
                a = math.pi / 2 + sgn * span * j / (n - 1)
                pts.append((EC[0] + math.cos(a) * ERX * 0.95, EC[1] + math.sin(a) * ERY * 0.95 - 6))
            chain(Fb, pts, 22, 14, flat=0.6, bulb=6)
    # ---- mound / rise / dome / splash ----
    grow = sss(T_ARR - 0.4, T_ARR + 1.2, t)
    spread = sss(T_ARR + 0.8, T_ARR + 1.4, t)
    mound = sss(T_ARR + 1.2, T_ARR + 2.2, t)
    dome = sss(5.0, 5.7, t)
    collapse = sss(5.85, 6.25, t)
    shrink = sss(8.6, 9.6, t)
    rx = lerp(60, 150, grow)
    rx = lerp(rx, 255, spread * (1 - mound))
    rx = lerp(rx, 160, mound)
    rx = lerp(rx, 215, dome)
    rx = lerp(rx, 380, collapse)
    rx *= (1 - shrink)
    ryu = lerp(0.45 * rx, 0.3 * rx, spread)
    ryu = lerp(ryu, 170, mound)
    ryu = lerp(ryu, 235, dome)
    ryu = lerp(ryu, 0.2 * rx + 6, collapse)
    ryd = lerp(0.3 * rx + 8, 70, max(mound, dome))
    ryd = lerp(ryd, 0.25 * rx + 6, collapse)
    cy = EC[1] - 10 + 8 * math.sin(t * 3.3) * mound * (1 - dome)
    if grow > 0.01 and rx > 2:
        wob = 1 + 0.06 * math.sin(t * 5.1) * (1 - collapse) * (1 - dome * 0.7)
        add_blob(Fb, CX, cy, rx * wob, ryu / wob, ryd, 1.0)
        lump = (1 - dome) * grow * (1 - collapse)
        for k in range(8):
            a = k * 0.9 + t * (0.7 + 0.12 * k)
            add_blob(Fb, CX + math.cos(a) * rx * 0.55, cy - abs(math.sin(a * 1.3)) * ryu * 0.5,
                     rx * 0.33, ryu * 0.35, ryd * 0.4, 0.55 * lump)
    pl = collapse * (1 - shrink)
    if pl > 0.01:
        for ang, sv, r0 in DROPS[:14]:
            d = rx * (0.45 + 0.4 * sv)
            add_blob(Fb, CX + math.cos(ang) * d, GY - 4 + math.sin(ang) * d * 0.28, r0 * 9 * pl, r0 * 2.2 * pl, r0 * 2.2 * pl, 0.8)
        hug = sss(6.3, 7.0, t) * (1 - sss(8.6, 9.4, t))
        for wxp in (300.0, 830.0):
            add_blob(Fb, wxp, GY - 6, 120 * hug, 26 * hug, 22 * hug, 0.9)
    # ground tendrils (writhing on the road)
    gl = sss(T_ARR + 1.3, T_ARR + 2.0, t) * (1 - sss(4.9, 5.4, t))
    gl = max(gl, sss(5.9, 6.3, t) * (1 - sss(6.5, 8.3, t)))
    if gl > 0.01:
        for ang, ln, ph in GT:
            Ln = gl * ln * (320 if t < 5.5 else 420)
            pts = []
            for s in np.linspace(0.05, 1, 22):
                d = s * Ln
                wv = math.sin(5 * s - 5 * t + ph) * 30 * s
                pts.append((CX + math.cos(ang) * (rx * 0.6 + d) - math.sin(ang) * wv,
                            GY - 5 + (math.sin(ang) * (rx * 0.6 + d) + math.cos(ang) * wv) * 0.3))
            chain(Fb, pts, 22 * (0.6 + 0.4 * gl), 11, flat=0.55, bulb=6)
    # rising tendrils
    ul = sss(T_ARR + 1.5, T_ARR + 2.1, t) * (1 - sss(4.8, 5.3, t))
    if ul > 0.01:
        for ox, ln, ph in UT:
            Ln = ul * ln * 340
            pts = [(CX + ox * 110 + ox * 160 * s + math.sin(4 * s - 6 * t + ph) * 40 * s, cy - ryu * 0.5 - s * Ln) for s in np.linspace(0, 1, 20)]
            chain(Fb, pts, 24, 9, bulb=6)
    # splash droplets
    sp = (t - 5.9) / 0.9
    if 0 < sp < 1:
        for ang, sv, r in DROPS:
            d = 120 + sp * 420 * sv
            hop = math.sin(min(sp, 1) * math.pi) * 150 * sv * (0.5 + 0.5 * math.sin(ang * 3))
            add_blob(Fb, CX + math.cos(ang) * d, GY - 5 + math.sin(ang) * d * 0.3 - hop, r * (1 - sp * 0.5), r, r, 1.0)
    # ---- strands that climb onto the bike and pull it together ----
    for k, ((ax, ay), (rxp, ryp)) in enumerate(zip(ANCH, ANCH_ROOT)):
        st = 6.15 + k * 0.12
        g = sss(st, st + 0.6, t) * (1 - sss(7.6 + k * 0.08, 8.4 + k * 0.08, t))
        if g < 0.01: continue
        pts = []
        for s in np.linspace(0, g, 45):
            px = lerp(rxp, ax, s) + math.sin(s * 6 - t * 9 + k) * 28 * math.sin(s * math.pi)
            py = lerp(ryp, ay, s) - math.sin(s * math.pi) * 60
            pts.append((px, py))
        chain(Ff, pts, 16, 8, bulb=5)
    return Fb, Ff

SILV_ENV = np.array([215, 218, 226], np.float32)
RED_ENV = np.array([150, 8, 18], np.float32)
DARK_ENV = np.array([28, 14, 16], np.float32)
LDIR = np.array([-0.35, -0.65, 0.68], np.float32); LDIR /= np.linalg.norm(LDIR)

def shade(F, t):
    A = ss(0.47, 0.53, F)
    if A.max() < 0.01: return None, None
    Hh = cv2.GaussianBlur(np.sqrt(np.clip(F - 0.3, 0, 4)) * 55.0, (0, 0), 1.0)
    gy_, gx_ = np.gradient(Hh)
    nx, ny, nz = -gx_, -gy_, np.ones_like(gx_)
    nl = np.sqrt(nx * nx + ny * ny + 1)
    nx, ny, nz = nx / nl, ny / nl, nz / nl
    rx_, ry_, rz_ = 2 * nz * nx, 2 * nz * ny, -1 + 2 * nz * nz
    up = np.clip(-ry_, -1, 1)
    # living texture: noise drifting over the surface
    ox, oy = int(200 + 60 * math.sin(t * 0.7)), int(200 + t * 25) % 200
    n1 = GN[oy:oy + gh, ox:ox + gw]; n2 = GN2[oy:oy + gh, ox:ox + gw]
    patch = ss(-0.3, 0.5, GP[oy:oy + gh, ox:ox + gw] + 0.25 * np.sin(t * 2.0))
    upper = ss(0.05, 0.6, up)
    env = lerp(SILV_ENV, RED_ENV * 1.5, patch[..., None] * 0.4) * upper[..., None] + DARK_ENV * (1 - upper)[..., None]
    fres = 0.04 + 0.96 * (1 - np.clip(nz, 0, 1)) ** 3.5
    refl = 0.07 + 0.8 * fres
    sp = np.clip(rx_ * LDIR[0] + ry_ * LDIR[1] + rz_ * LDIR[2], 0, 1) ** 70
    veins = np.clip(ridged(n1, 0.12) * 0.9 + ridged(n2, 0.05) * 0.25, 0, 1)
    pulse = 0.65 + 0.35 * math.sin(t * 6.0)
    col = (np.array([7, 3, 4], np.float32) + env * refl[..., None]
           + (RED_ENV * 0.25) * (fres * patch)[..., None]
           + np.array([200, 18, 28], np.float32) * (veins * pulse * 0.6 * (1 - fres))[..., None]
           + SILVER * 1.25 * sp[..., None])
    return col, A

def up(a, interp=cv2.INTER_CUBIC):
    return cv2.resize(a, (W, H), interpolation=interp)

def frame(t):
    img = CLEAN.copy()
    # emblem paint, eaten by the symbiote
    emb_a = EMB * (1 - sss(T_ARR + 1.2, T_ARR + 1.6, t))
    if emb_a.max() > 0:
        img = img * (1 - 0.92 * emb_a[..., None]) + EMB_COL * (0.92 * emb_a[..., None])
    # slime trail from crawling
    tr = sss(0.3, 1.0, t) * (1 - sss(4.5, 6.0, t))
    if tr > 0:
        trail = np.zeros((H, W), np.float32)
        uh = head_u(t)
        pts = np.array([path(u) for u in np.linspace(0, uh, 40)], np.int32)
        cv2.polylines(trail, [pts], False, 1.0, 50)
        trail = cv2.GaussianBlur(trail, (0, 0), 12) * (0.8 + 0.2 * np.clip(N1, -1, 1))
        img *= (1 - 0.25 * tr * trail)[..., None]

    pE = lerp(-0.15, 1.25, sss(6.2, 8.3, t))
    pF = lerp(-0.35, 1.30, sss(8.1, 9.4, t))
    stain = sss(6.0, 6.6, t) * (1 - sss(9.0, 9.9, t))

    Fb, Ff = fields(t)
    cb, ab = shade(Fb, t)
    if cb is not None:
        cb = up(cb); ab = up(ab, cv2.INTER_LINEAR)
        img *= (1 - 0.45 * cv2.GaussianBlur(ab, (0, 0), 18))[..., None]
    if stain > 0:
        st = ss(0, 1, 1 - (((xx - CX) / 360) ** 2 + ((yy - GY) / 95) ** 2)) * (0.75 + 0.25 * np.clip(N1, -1, 1))
        img *= (1 - 0.35 * stain * np.clip(st, 0, 1))[..., None]
    sha = sss(7.0, 9.0, t)
    if sha > 0:
        img *= lerp(1.0, SHADOW, sha)[..., None]
    if cb is not None:
        img = img * (1 - ab[..., None]) + cb * ab[..., None]

    if pE > -0.1:
        nyv = np.clip((GY - yy) / (GY - BY0), 0, 1.2)
        rad = np.sqrt(((xx - ENG[0]) / 460) ** 2 + ((yy - ENG[1]) / 300) ** 2)
        v = 0.55 * rad + 0.35 * nyv + 0.12 * N1
        a = np.clip((pE - v) / 0.05, 0, 1)
        band = np.exp(-((pE - v) / 0.035) ** 2) * (pE < 1.15)
        k = 1 - sss(8.0, 8.8, t)
        if k > 0:
            dx = (np.sin(yy * 0.045 + t * 9) * 6 + N1 * 3) * (band + 0.25 * k)
            dy = (np.cos(xx * 0.04 + t * 7) * 4) * (band + 0.25 * k)
            mx, my = (xx + dx).astype(np.float32), (yy + dy).astype(np.float32)
            bike = cv2.remap(ORIG, mx, my, cv2.INTER_LINEAR)
            coat = cv2.remap(COAT, mx, my, cv2.INTER_LINEAR)
            m = cv2.remap(MASK, mx, my, cv2.INTER_LINEAR)
        else:
            bike, coat, m = ORIG, COAT, MASK
        # vein pulse on the coat
        pulse = 0.6 + 0.4 * math.sin(t * 6.0)
        coat = coat + REDS * (BVEIN * pulse * 0.28)[..., None]
        # symbiote lets go: retreats downward with an organic, stringy edge
        wv = (yy - BY0) / (BY1 - BY0) + 0.22 * N1
        c_body = np.clip((wv - pF) / 0.05, 0, 1)
        c_str = STRAND * np.clip((wv + 0.28 - pF) / 0.05, 0, 1)
        c = np.maximum(c_body, c_str)
        rim = np.exp(-((wv - pF) / 0.03) ** 2) * (pF > -0.2) * (pF < 1.2)
        col = bike * (1 - c[..., None]) + coat * c[..., None]
        col = col + REDS * (0.6 * rim)[..., None] + SILVER * (0.25 * band * c)[..., None]
        al = (m * a)[..., None]
        img = img * (1 - al) + col * al

    cf, af = shade(Ff, t)
    if cf is not None:
        cf = up(cf); af = up(af, cv2.INTER_LINEAR)
        img = img * (1 - af[..., None]) + cf * af[..., None]
    return np.clip(img, 0, 255)

VIG = 1 - 0.28 * np.clip(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.75)) ** 2, 0, 1)

def finish(img, t):
    z = 1.03 + 0.05 * sss(0, 10, t) - 0.02 * sss(8.5, 9.8, t) + 0.015 * sss(9.3, 10, t)
    shk = math.exp(-max(t - 5.9, 0) * 6) * (t > 5.9) * 10
    ox = math.sin(t * 61) * shk; oy = math.cos(t * 47) * shk
    cx, cy = CX, 1300
    M = np.array([[z, 0, cx - z * cx + ox], [0, z, cy - z * cy + oy]], np.float32)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img = img * VIG[..., None]
    img = np.clip((img / 255) ** 1.05 * 255 * 1.04, 0, 255)
    g = np.random.default_rng(int(t * 1000)).normal(0, 3.0, (H, W, 1)).astype(np.float32)
    return np.clip(img + g, 0, 255).astype(np.uint8)

if ONLY:
    for t in ONLY:
        cv2.imwrite(f'{S}/prev_{t:05.2f}.jpg', finish(frame(t), t)[:, :, ::-1])
    sys.exit()

a, b = (map(int, FR.split(':')) if FR else (0, NF))
p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                      '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', OUT], stdin=subprocess.PIPE)
for i in range(a, b):
    t = i / FPS
    p.stdin.write(finish(frame(t), t).tobytes())
p.stdin.close(); p.wait()
