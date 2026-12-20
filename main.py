#!/usr/bin/env python3
"""Wordless Christmas Eve picture: Santa's reindeer napping on a snowy roof,
harness half on, Santa setting a giant alarm clock, sleigh waiting behind.
Stdlib only. Renders at 2x and downsamples for clean anti-aliased edges."""
import math
import os
import struct
import zlib

S = 2                      # supersample factor
W = H = 1024 * S
buf = bytearray(W * H * 3)


def clamp(v):
    return 0 if v < 0 else 255 if v > 255 else int(v)


def span(x0, x1, y, col, alpha=1.0):
    if y < 0 or y >= H:
        return
    x0 = max(0, int(x0)); x1 = min(W - 1, int(x1))
    if x1 < x0:
        return
    r, g, b = col
    base = (y * W + x0) * 3
    n = x1 - x0 + 1
    if alpha >= 1.0:
        buf[base:base + n * 3] = bytes((r, g, b)) * n
    else:
        ia = 1.0 - alpha
        for i in range(base, base + n * 3, 3):
            buf[i] = clamp(buf[i] * ia + r * alpha)
            buf[i + 1] = clamp(buf[i + 1] * ia + g * alpha)
            buf[i + 2] = clamp(buf[i + 2] * ia + b * alpha)


def vgrad(y0, y1, top, bot):
    for y in range(int(y0 * S), int(y1 * S)):
        t = (y / S - y0) / max(1.0, y1 - y0)
        col = tuple(clamp(top[i] + (bot[i] - top[i]) * t) for i in range(3))
        span(0, W - 1, y, col)


def shade(col, f):
    return tuple(clamp(c * f) for c in col)


def lerp(c1, c2, t):
    return tuple(clamp(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def ellipse(cx, cy, rx, ry, col, alpha=1.0, grad=0.0):
    """Ellipse in 1024-space. grad>0: horizontal moonlight shading."""
    cx, cy, rx, ry = cx * S, cy * S, rx * S, ry * S
    y0, y1 = int(cy - ry), int(cy + ry)
    for y in range(max(0, y0), min(H - 1, y1) + 1):
        t = (y - cy) / ry
        if abs(t) >= 1:
            continue
        dx = rx * math.sqrt(1 - t * t)
        x0, x1 = cx - dx, cx + dx
        if grad:
            seg = 24
            x = x0
            while x < x1:
                xe = min(x1, x + seg)
                f = 1.0 + grad * (0.5 - (x + xe) / 2 / W * 1.4) \
                    - grad * 0.35 * max(0.0, t)
                span(x, xe, y, shade(col, f), alpha)
                x = xe + 1
        else:
            span(x0, x1, y, col, alpha)


def rellipse(cx, cy, rx, ry, ang, col, alpha=1.0):
    """Rotated ellipse (degrees)."""
    a = math.radians(ang)
    ca, sa = math.cos(a), math.sin(a)
    ext = math.sqrt((rx * ca) ** 2 + (ry * sa) ** 2)
    exty = math.sqrt((rx * sa) ** 2 + (ry * ca) ** 2)
    for yy in range(int((cy - exty) * S), int((cy + exty) * S) + 1):
        if yy < 0 or yy >= H:
            continue
        y = yy / S - cy
        # solve span via sampling edges: scan x in steps, fill runs
        run = None
        x_start = int((cx - ext) * S)
        x_end = int((cx + ext) * S)
        for xx in range(x_start, x_end + 1, 2):
            x = xx / S - cx
            u = (x * ca + y * sa) / rx
            v = (-x * sa + y * ca) / ry
            inside = u * u + v * v <= 1.0
            if inside and run is None:
                run = xx
            elif not inside and run is not None:
                span(run, xx, yy, col, alpha)
                run = None
        if run is not None:
            span(run, x_end, yy, col, alpha)


def polygon(pts, col, alpha=1.0, grad=0.0):
    pts = [(x * S, y * S) for x, y in pts]
    ys = [p[1] for p in pts]
    for y in range(max(0, int(min(ys))), min(H - 1, int(max(ys))) + 1):
        xs = []
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        xs.sort()
        for i in range(0, len(xs) - 1, 2):
            if grad:
                seg = 24
                x = xs[i]
                while x < xs[i + 1]:
                    xe = min(xs[i + 1], x + seg)
                    f = 1.0 + grad * (0.5 - (x + xe) / 2 / W * 1.4)
                    span(x, xe, y, shade(col, f), alpha)
                    x = xe + 1
            else:
                span(xs[i], xs[i + 1], y, col, alpha)


def line(x1, y1, x2, y2, w, col, alpha=1.0):
    dist = math.hypot(x2 - x1, y2 - y1)
    steps = max(2, int(dist * S / max(1.0, w * S * 0.4)))
    for i in range(steps + 1):
        t = i / steps
        ellipse(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, w / 2, w / 2, col, alpha)


def curve(pts, w, col, alpha=1.0):
    """Quadratic-ish smooth curve through points (Catmull-Rom)."""
    p = [pts[0]] + list(pts) + [pts[-1]]
    for i in range(len(p) - 3):
        p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
        steps = 26
        prev = None
        for j in range(steps + 1):
            t = j / steps
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            if prev:
                line(prev[0], prev[1], x, y, w, col, alpha)
            prev = (x, y)


def arc(cx, cy, r, a0, a1, w, col, alpha=1.0, ry=None):
    ry = r if ry is None else ry
    steps = max(8, int(abs(a1 - a0) * r / 6))
    prev = None
    for i in range(steps + 1):
        a = math.radians(a0 + (a1 - a0) * i / steps)
        x, y = cx + r * math.cos(a), cy + ry * math.sin(a)
        if prev:
            line(prev[0], prev[1], x, y, w, col, alpha)
        prev = (x, y)


# ---------------------------------------------------------------- palette
NAVY_T, NAVY_B = (10, 24, 64), (46, 84, 150)
SNOW = (232, 240, 252)
SNOW_SH = (168, 192, 230)
ROOF = (94, 52, 58)
ROOF_D = (66, 36, 44)
BROWN = (146, 96, 58)
BROWN_D = (104, 64, 36)
BROWN_L = (186, 138, 92)
CREAM = (240, 216, 178)
RED = (196, 32, 40)
RED_D = (142, 20, 30)
GOLD = (240, 184, 64)
GREEN = (34, 120, 74)
LEATHER = (92, 52, 30)
INK = (38, 26, 30)

# ---------------------------------------------------------------- sky
vgrad(0, 1024, NAVY_T, NAVY_B)
# stars (deterministic pseudo-random)
seed = 1234567
for _ in range(240):
    seed = (seed * 1103515245 + 12345) % (2 ** 31)
    x = seed % 1024
    seed = (seed * 1103515245 + 12345) % (2 ** 31)
    y = seed % 560
    r = 1.2 + (seed % 3) * 0.8
    ellipse(x, y, r, r, (255, 250, 220), alpha=0.55 + (seed % 40) / 100)
# moon + glow, top right
for r, a in ((138, 0.05), (112, 0.07), (94, 0.09)):
    ellipse(852, 138, r, r, (255, 244, 200), alpha=a)
ellipse(852, 138, 78, 78, (250, 240, 205), grad=0.10)
ellipse(824, 112, 13, 11, (232, 218, 180))
ellipse(878, 168, 17, 14, (234, 220, 184))
ellipse(862, 96, 9, 8, (236, 224, 190))

# distant rooftops silhouette + warm windows
polygon([(0, 560), (120, 500), (250, 560), (250, 700), (0, 700)], (24, 38, 78))
polygon([(210, 580), (360, 512), (520, 580), (520, 700), (210, 700)], (20, 34, 72))
polygon([(640, 585), (790, 518), (950, 585), (1024, 545), (1024, 700),
         (640, 700)], (22, 36, 76))
for wx, wy in ((70, 590), (150, 615), (320, 600), (430, 625), (720, 615),
               (860, 600), (955, 625)):
    polygon([(wx, wy), (wx + 26, wy), (wx + 26, wy + 34), (wx, wy + 34)],
            (255, 196, 92))
    line(wx + 13, wy, wx + 13, wy + 34, 3, (120, 80, 40))
    line(wx, wy + 17, wx + 26, wy + 17, 3, (120, 80, 40))

# ---------------------------------------------------------------- roof
# main roof slope the deer sleeps on
polygon([(-20, 700), (1044, 612), (1044, 1044), (-20, 1044)], ROOF, grad=0.25)
# shingle rows
for i in range(7):
    y = 884 + i * 30
    curve([(-10, y + 26), (340, y), (700, y - 16), (1034, y - 30)], 5, ROOF_D,
          alpha=0.55)
# snow blanket on the roof (where everyone stands / sleeps)
polygon([(-20, 700), (1044, 612), (1044, 764), (760, 802), (420, 840),
         (120, 864), (-20, 870)], SNOW, grad=0.16)
polygon([(-20, 836), (300, 820), (640, 786), (1044, 740), (1044, 764),
         (760, 802), (420, 840), (120, 864), (-20, 870)], SNOW_SH, alpha=0.4)
# chimney with smoke curls, left
polygon([(52, 470), (128, 470), (128, 660), (52, 672)], (128, 70, 66), grad=0.2)
polygon([(42, 448), (138, 448), (138, 476), (42, 476)], SNOW)
for i, (sx, sy, sr) in enumerate(((92, 420, 20), (116, 382, 27), (150, 338, 35),
                                  (196, 292, 44))):
    ellipse(sx, sy, sr, sr * 0.8, (220, 230, 248), alpha=0.30 - i * 0.045)

# ---------------------------------------------------------------- sleigh (waiting, background right)
# distant snowy roof ridge it waits on
polygon([(400, 478), (1044, 372), (1044, 510), (400, 610)], (30, 44, 86))
polygon([(400, 478), (1044, 372), (1044, 400), (400, 506)], SNOW, alpha=0.95)
ellipse(742, 404, 170, 20, SNOW_SH, alpha=0.55)
# runners with a curled front
curve([(606, 394), (698, 408), (836, 400), (892, 362)], 9, GOLD)
curve([(892, 362), (912, 338), (896, 316), (872, 322)], 9, GOLD)
line(658, 394, 668, 356, 8, GOLD)
line(822, 396, 814, 356, 8, GOLD)
# sleigh body: deep hull, high seat-back at rear, dipped top edge, curled front
polygon([(612, 318), (622, 262), (668, 240), (706, 262), (714, 306),
         (800, 300), (862, 318), (880, 348), (848, 380), (760, 392),
         (668, 388), (624, 362)], RED, grad=0.35)
polygon([(612, 318), (622, 262), (668, 240), (692, 254), (684, 386),
         (640, 380), (620, 352)], RED_D)
curve([(622, 262), (668, 240), (706, 262), (714, 306), (800, 300),
       (862, 318), (880, 348)], 10, GOLD)
curve([(636, 366), (744, 386), (852, 362)], 7, GOLD)
ellipse(748, 348, 14, 14, GOLD)
ellipse(748, 348, 6, 6, RED_D)
# seat cushion line
curve([(700, 322), (780, 316), (848, 332)], 8, RED_D, alpha=0.8)
# gift sack + gifts piled in the sleigh
ellipse(788, 262, 54, 46, GREEN, grad=0.3)
polygon([(754, 232), (780, 206), (806, 232), (794, 244), (766, 244)], GREEN)
polygon([(652, 254), (718, 254), (718, 308), (652, 308)], (58, 96, 180))
line(685, 254, 685, 308, 12, GOLD)
polygon([(764, 212), (816, 212), (816, 262), (764, 262)], (150, 60, 160))
line(790, 212, 790, 262, 11, (255, 220, 120))
line(764, 237, 816, 237, 11, (255, 220, 120))
ellipse(790, 204, 14, 10, (255, 220, 120))

# ---------------------------------------------------------------- reindeer
# contact shadow on snow
ellipse(408, 812, 330, 44, SNOW_SH, alpha=0.8)
ellipse(408, 806, 270, 34, (140, 168, 214), alpha=0.55)
# tail
rellipse(688, 668, 52, 30, -32, BROWN_D)
rellipse(700, 660, 34, 20, -32, CREAM)
# folded hind leg (far side, darker)
rellipse(596, 776, 118, 44, -8, BROWN_D)
rellipse(688, 792, 40, 24, 6, INK)            # hoof
# body: big rounded loaf, moonlit gradient
ellipse(420, 672, 288, 158, BROWN, grad=0.42)
ellipse(420, 742, 240, 96, BROWN_L, alpha=0.55)   # belly light
ellipse(330, 590, 180, 74, (210, 164, 112), alpha=0.5)  # back highlight
# folded front leg stretched out in sleep, hoof upturned
rellipse(300, 800, 132, 40, 4, BROWN)
rellipse(182, 806, 42, 26, -10, INK)
ellipse(168, 792, 16, 10, (90, 74, 80))
# near hind leg folded over the snow
rellipse(540, 792, 126, 48, -4, BROWN)
rellipse(646, 802, 44, 27, 4, INK)
ellipse(660, 788, 17, 11, (90, 74, 80))
# neck rising to the resting head
polygon([(196, 760), (210, 600), (330, 540), (420, 600), (380, 760)],
         BROWN, grad=0.35)
ellipse(300, 690, 96, 110, CREAM, alpha=0.85)     # chest ruff
ellipse(286, 716, 66, 76, (248, 232, 200), alpha=0.9)

# ---- Santa's scarf used as a blanket over the back
polygon([(330, 548), (520, 522), (648, 576), (668, 700), (600, 772),
         (430, 786), (330, 740), (306, 630)], RED, grad=0.4)
polygon([(330, 548), (520, 522), (648, 576), (640, 616), (500, 566),
         (348, 592)], RED_D, alpha=0.65)
# rounded blanket corners + soft fold shading
ellipse(352, 576, 52, 44, RED)
ellipse(622, 606, 52, 52, RED)
ellipse(600, 736, 58, 44, RED)
ellipse(366, 716, 54, 46, RED)
curve([(420, 560), (452, 660), (446, 770)], 16, RED_D, alpha=0.35)
curve([(548, 548), (578, 650), (572, 762)], 16, RED_D, alpha=0.3)
# scarf stripes
curve([(356, 610), (480, 580), (626, 622)], 20, CREAM, alpha=0.95)
curve([(366, 692), (490, 664), (636, 700)], 20, CREAM, alpha=0.95)
# fringe along the blanket's lower edge
for i in range(11):
    fx = 352 + i * 26
    line(fx, 776 - abs(i - 5) * 3, fx - 3, 806 - abs(i - 5) * 3, 6, CREAM)
# scarf tail dangling off the rump with fringe
polygon([(640, 640), (712, 668), (700, 800), (636, 786)], RED, grad=0.3)
for i in range(5):
    line(642 + i * 14, 788, 640 + i * 14, 822, 6, CREAM)

# visible folded legs below the scarf blanket, hooves upturned in sleep
rellipse(340, 842, 132, 40, 3, BROWN_D)
rellipse(340, 836, 128, 37, 3, BROWN)
rellipse(222, 842, 44, 27, -8, INK)
ellipse(208, 828, 16, 10, (90, 74, 80))
rellipse(562, 846, 114, 41, -3, BROWN_D)
rellipse(562, 840, 110, 38, -3, BROWN)
rellipse(662, 846, 43, 27, 5, INK)
ellipse(676, 832, 16, 10, (90, 74, 80))

# ---- harness: HALF ON. One strap buckled round the chest with bells...
arc(318, 668, 104, -80, 98, 26, LEATHER, ry=138)
arc(318, 668, 104, -80, 98, 7, (196, 140, 84), ry=138)
for bx, by in ((386, 578), (424, 668), (388, 758)):
    ellipse(bx, by, 17, 17, GOLD)
    ellipse(bx - 5, by - 6, 6, 5, (255, 236, 170))
    line(bx - 10, by + 8, bx + 10, by + 8, 4, (150, 104, 30))
# ...the other strap unbuckled, flopped loose onto the snow, buckle open
curve([(452, 560), (520, 620), (548, 712), (516, 792), (452, 824)], 24, LEATHER)
curve([(452, 560), (520, 620), (548, 712), (516, 792), (452, 824)], 7,
      (196, 140, 84))
polygon([(414, 800), (470, 788), (482, 830), (428, 844)], GOLD)   # open buckle
polygon([(428, 808), (462, 800), (468, 824), (436, 832)], SNOW)
line(462, 800, 492, 776, 8, GOLD)                                  # loose pin
# slack reins sagging from the waiting sleigh down to the chest strap
curve([(624, 338), (516, 452), (398, 556), (300, 606)], 7, LEATHER)
curve([(632, 362), (540, 496), (424, 606), (316, 654)], 7, LEATHER, alpha=0.8)

# ---- head resting on a snow pillow
ellipse(196, 796, 128, 40, SNOW)
ellipse(196, 782, 96, 34, (246, 250, 255))
# far antler (behind head)
curve([(238, 520), (268, 428), (322, 362), (396, 330)], 17, (120, 88, 58))
curve([(292, 404), (344, 386), (384, 340)], 12, (120, 88, 58))
curve([(330, 366), (386, 372), (424, 338)], 11, (120, 88, 58))
# ear flopped over
rellipse(268, 566, 58, 28, 38, BROWN_D)
rellipse(272, 572, 38, 17, 38, (226, 170, 150))
# head
ellipse(232, 648, 118, 104, BROWN, grad=0.4)
ellipse(196, 596, 76, 52, (210, 164, 112), alpha=0.55)
# floppy ear draped over the side of the head
rellipse(306, 592, 54, 27, 34, BROWN_D)
rellipse(310, 598, 36, 16, 34, (226, 170, 150))
# muzzle pointing left-down, chin on the snow pillow
rellipse(132, 706, 76, 54, 18, CREAM)
rellipse(140, 690, 58, 40, 18, (248, 232, 200))
# glowing red nose (dim night-light) + halo
for r, a in ((64, 0.16), (46, 0.22), (34, 0.3)):
    ellipse(76, 726, r, r * 0.92, (255, 90, 80), alpha=a)
ellipse(76, 726, 27, 24, (226, 40, 44))
ellipse(66, 716, 10, 8, (255, 170, 160))
# closed sleepy eye: contented downward arc + lashes
arc(196, 636, 30, 18, 162, 9, INK, ry=22)
for lx, ly in ((172, 652), (196, 660), (220, 652)):
    line(lx, ly, lx - 4, ly + 13, 6, INK)
# rosy cheek, small smile, drool bubble at the mouth corner
ellipse(168, 690, 26, 18, (240, 150, 130), alpha=0.65)
arc(118, 748, 22, 24, 120, 7, (120, 70, 50), ry=15)
ellipse(96, 772, 11, 13, (190, 220, 250), alpha=0.85)
ellipse(92, 767, 4, 5, (255, 255, 255))
# near antler
curve([(196, 548), (188, 440), (224, 352), (292, 300)], 19, (138, 102, 66))
curve([(196, 452), (140, 424), (104, 368)], 13, (138, 102, 66))
curve([(212, 386), (268, 366), (308, 318)], 12, (138, 102, 66))
curve([(240, 332), (300, 344), (344, 312)], 11, (138, 102, 66))
# tangled string of Christmas lights sagging between the antlers = hammock
curve([(104, 368), (196, 452), (300, 458), (396, 330)], 5, (30, 70, 46))
curve([(292, 300), (330, 392), (396, 330)], 5, (30, 70, 46))
bulb_cols = [(255, 84, 84), (255, 196, 64), (96, 220, 140), (96, 170, 255),
             (255, 130, 200)]
bulb_pts = [(128, 402), (168, 434), (212, 454), (258, 458), (304, 440),
            (344, 402), (374, 362), (318, 398), (352, 372)]
for i, (bx, by) in enumerate(bulb_pts):
    c = bulb_cols[i % len(bulb_cols)]
    ellipse(bx, by + 8, 21, 21, c, alpha=0.28)
    ellipse(bx, by + 10, 11, 14, c)
    ellipse(bx - 4, by + 5, 4, 5, (255, 255, 255), alpha=0.9)
    polygon([(bx - 5, by - 8), (bx + 5, by - 8), (bx + 4, by + 1),
             (bx - 4, by + 1)], (52, 60, 52))
# sleep bubbles drifting up from the nose (wordless snore)
for bx, by, br, a in ((52, 668, 13, 0.75), (38, 622, 19, 0.6), (44, 562, 27, 0.45)):
    ellipse(bx, by, br, br, (200, 226, 252), alpha=a)
    ellipse(bx - br * 0.35, by - br * 0.35, br * 0.32, br * 0.32,
            (255, 255, 255), alpha=0.9)

# ---------------------------------------------------------------- Santa + giant alarm clock
ellipse(806, 856, 150, 30, SNOW_SH, alpha=0.75)
# crouching body
ellipse(772, 724, 92, 104, RED, grad=0.4)
ellipse(772, 800, 88, 52, RED_D, alpha=0.7)
# belt + buckle
polygon([(688, 742), (856, 742), (856, 778), (688, 778)], INK)
polygon([(752, 744), (796, 744), (796, 776), (752, 776)], GOLD)
polygon([(762, 752), (786, 752), (786, 768), (762, 768)], INK)
# white trim down the front
polygon([(764, 640), (788, 640), (792, 742), (760, 742)], (250, 248, 244))
# boots poking out from the crouch
rellipse(706, 844, 54, 25, -6, INK)
rellipse(840, 848, 56, 25, 4, INK)
ellipse(688, 832, 18, 9, (90, 74, 80))
ellipse(822, 836, 18, 9, (90, 74, 80))
# head, beard, hat
ellipse(772, 566, 62, 58, (248, 196, 160), grad=0.25)
ellipse(772, 640, 74, 76, (250, 248, 244))          # beard
ellipse(748, 676, 44, 52, (250, 248, 244))
ellipse(800, 676, 42, 50, (240, 238, 234))
ellipse(772, 592, 30, 20, (250, 248, 244))          # moustache
ellipse(772, 578, 13, 11, (240, 150, 130))          # nose
ellipse(730, 574, 17, 12, (244, 160, 140), alpha=0.8)
ellipse(814, 574, 17, 12, (244, 160, 140), alpha=0.8)
# eyes glancing sideways at the deer, raised brows (caught-him look)
ellipse(744, 552, 9, 11, INK)
ellipse(796, 552, 9, 11, INK)
ellipse(740, 548, 3.5, 4, (255, 255, 255))
ellipse(792, 548, 3.5, 4, (255, 255, 255))
arc(744, 534, 16, 200, 330, 8, (250, 248, 244), ry=10)
arc(796, 534, 16, 210, 340, 8, (250, 248, 244), ry=10)
# hat: rounded dome, floppy tip falling to the side, pompom
ellipse(772, 496, 74, 56, RED, grad=0.35)
polygon([(846, 470), (896, 512), (884, 552), (838, 520)], RED, grad=0.3)
ellipse(888, 556, 23, 23, (250, 248, 244))
ellipse(772, 518, 82, 22, (250, 248, 244))
# arm reaching to wind / set the alarm clock
curve([(842, 676), (884, 690), (900, 706)], 44, RED)
ellipse(904, 710, 24, 22, (248, 196, 160))
# other arm: hand on hip, exasperated
curve([(700, 676), (656, 716), (668, 768)], 42, RED)
ellipse(672, 776, 23, 21, (248, 196, 160))
# giant alarm clock beside him (no numerals: ticks only)
ellipse(930, 872, 74, 16, SNOW_SH, alpha=0.7)
line(892, 830, 876, 872, 12, GOLD)
line(968, 830, 984, 872, 12, GOLD)
ellipse(930, 764, 76, 76, (52, 110, 170), grad=0.35)
ellipse(930, 764, 64, 64, (252, 246, 226))
for k in range(12):
    a = math.radians(k * 30)
    r1 = 48 if k % 3 == 0 else 53
    line(930 + r1 * math.cos(a), 764 + r1 * math.sin(a),
         930 + 58 * math.cos(a), 764 + 58 * math.sin(a),
         7 if k % 3 == 0 else 4, INK)
line(930, 764, 930, 722, 9, INK)                    # hour hand near 12
line(930, 764, 962, 782, 7, RED)                    # minute hand
ellipse(930, 764, 9, 9, RED)
# twin bells + handle on top, one bell mid-ring
ellipse(878, 690, 30, 24, GOLD, grad=0.3)
ellipse(982, 690, 30, 24, GOLD, grad=0.3)
arc(930, 700, 34, 180, 360, 9, GOLD, ry=26)
line(930, 688, 930, 706, 9, GOLD)
arc(856, 664, 26, 130, 230, 6, (255, 220, 130), alpha=0.9)   # ring motion
arc(1004, 664, 26, -50, 50, 6, (255, 220, 130), alpha=0.9)

# ---------------------------------------------------------------- foreground eave: icicles + light string
polygon([(-20, 972), (1044, 912), (1044, 1044), (-20, 1044)], ROOF_D)
polygon([(-20, 972), (1044, 912), (1044, 940), (-20, 1000)], SNOW)
for i in range(16):
    x = 24 + i * 64
    y = 986 - i * 3.6
    ln = 44 + (i * 37) % 52
    polygon([(x, y), (x + 17, y - 2), (x + 8, y + ln)], (196, 226, 250),
            alpha=0.92)
curve([(-10, 1006), (260, 978), (520, 992), (780, 958), (1034, 934)], 5,
      (30, 70, 46))
for i in range(13):
    bx = 40 + i * 80
    by = 1002 - i * 5.4 + (18 if i % 2 else 0)
    c = bulb_cols[i % len(bulb_cols)]
    ellipse(bx, by + 10, 20, 20, c, alpha=0.25)
    ellipse(bx, by + 12, 11, 14, c)
    ellipse(bx - 4, by + 7, 4, 5, (255, 255, 255), alpha=0.9)

# falling snow (deterministic)
seed = 987654321
for _ in range(320):
    seed = (seed * 1103515245 + 12345) % (2 ** 31)
    x = seed % 1024
    seed = (seed * 1103515245 + 12345) % (2 ** 31)
    y = seed % 1024
    r = 1.6 + (seed % 4) * 0.9
    ellipse(x, y, r, r, (255, 255, 255), alpha=0.5 + (seed % 45) / 100)

# ---------------------------------------------------------------- downsample + PNG
out = bytearray(1024 * 1024 * 3)
for y in range(1024):
    r0 = (2 * y) * W * 3
    r1 = (2 * y + 1) * W * 3
    o = y * 1024 * 3
    for x in range(1024):
        i0 = r0 + 6 * x
        i1 = r1 + 6 * x
        out[o] = (buf[i0] + buf[i0 + 3] + buf[i1] + buf[i1 + 3] + 2) >> 2
        out[o + 1] = (buf[i0 + 1] + buf[i0 + 4] + buf[i1 + 1] + buf[i1 + 4] + 2) >> 2
        out[o + 2] = (buf[i0 + 2] + buf[i0 + 5] + buf[i1 + 2] + buf[i1 + 5] + 2) >> 2
        o += 3

raw = bytearray()
stride = 1024 * 3
for y in range(1024):
    raw.append(0)
    raw += out[y * stride:(y + 1) * stride]


def chunk(tag, data):
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


png = (b"\x89PNG\r\n\x1a\n"
       + chunk(b"IHDR", struct.pack(">IIBBBBB", 1024, 1024, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
       + chunk(b"IEND", b""))

path = os.environ.get("ENTRY_OUT") or "/output/entry.png"
os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
with open(path, "wb") as f:
    f.write(png)
print("wrote", path, len(png), "bytes")
