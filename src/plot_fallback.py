"""Minimal two-panel line chart written as PNG with the standard library.

Used by run_demo.py only when matplotlib (and numpy) are not installed.
Draws axes, grid, tick labels, reference lines, dashed curves, markers, a
legend and a title using a tiny built-in 3x5 bitmap font (uppercase only).
"""

import math
import struct
import zlib

W, H = 960, 560
BLACK = b"\x00\x00\x00"
GRAY = b"\x8c\x8c\x8c"
LIGHT = b"\xe1\xe1\xe1"
COLORS = {"black": BLACK, "gray": GRAY}
DASHES = {"-": None, "--": (9, 5), ":": (2, 4), "-.": (9, 4, 2, 4)}

# 3x5 glyphs: five rows, each a 3-bit number (4 = left, 2 = mid, 1 = right).
FONT = {
    "0": "75557", "1": "26227", "2": "71747", "3": "71317", "4": "55711",
    "5": "74717", "6": "74757", "7": "71122", "8": "75757", "9": "75717",
    "A": "25755", "B": "65656", "C": "34443", "D": "65556", "E": "74647",
    "F": "74644", "G": "34553", "H": "55755", "I": "72227", "J": "11152",
    "K": "55655", "L": "44447", "M": "57755", "N": "65555", "O": "25552",
    "P": "65644", "Q": "25563", "R": "65655", "S": "34216", "T": "72222",
    "U": "55557", "V": "55552", "W": "55775", "X": "55255", "Y": "55222",
    "Z": "71247", " ": "00000", ".": "00002", ",": "00024", "%": "51245",
    "(": "12221", ")": "42224", "/": "11244", ":": "02020", "-": "00700",
    "=": "07070", "+": "02720", "?": "71202",
}
SCALE = 2


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h * 3))
        self.full = (0, 0, w - 1, h - 1)
        self.clip = self.full

    def set(self, x, y, c):
        x0, y0, x1, y1 = self.clip
        if x0 <= x <= x1 and y0 <= y <= y1:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = c

    def line(self, xa, ya, xb, yb, c, dash=None, width=1):
        n = int(max(abs(xb - xa), abs(yb - ya))) + 1
        period = sum(dash) if dash else 0
        for i in range(n + 1):
            if dash:
                p, acc, on = i % period, 0, True
                for k, seg in enumerate(dash):
                    acc += seg
                    if p < acc:
                        on = (k % 2 == 0)
                        break
                if not on:
                    continue
            f = i / n
            x = int(round(xa + (xb - xa) * f))
            y = int(round(ya + (yb - ya) * f))
            for dx in range(width):
                for dy in range(width):
                    self.set(x + dx, y + dy, c)

    def marker(self, x, y, kind, c, r=4):
        x, y = int(round(x)), int(round(y))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if kind == "o":
                    inside = dx * dx + dy * dy <= r * r
                elif kind == "^":
                    inside = abs(dx) <= (dy + r) / 2.0
                else:
                    inside = True
                if inside:
                    self.set(x + dx, y + dy, c)

    def text(self, x, y, s, c=BLACK):
        x, y = int(x), int(y)
        for ch in s.upper():
            glyph = FONT.get(ch, FONT["?"])
            for row, bits in enumerate(glyph):
                b = int(bits)
                for col in range(3):
                    if b & (4 >> col):
                        for sy in range(SCALE):
                            for sx in range(SCALE):
                                self.set(x + col * SCALE + sx,
                                         y + row * SCALE + sy, c)
            x += 4 * SCALE

    def save(self, path):
        stride = self.w * 3
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw += self.px[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                    + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
                    + chunk(b"IEND", b""))


def text_width(s):
    return len(s) * 4 * SCALE - SCALE


class Axis:
    """Maps data values in [lo, hi] to pixels in [p0, p1]."""

    def __init__(self, lo, hi, log, p0, p1):
        self.log, self.p0, self.p1 = log, p0, p1
        if log:
            self.a, self.b = math.log10(lo), math.log10(hi)
        else:
            self.a, self.b = lo, hi

    def __call__(self, v):
        if self.log:
            v = math.log10(v)
        return self.p0 + (v - self.a) / (self.b - self.a) * (self.p1 - self.p0)


def data_range(vals, log):
    lo, hi = min(vals), max(vals)
    if log:
        a, b = math.log10(lo), math.log10(hi)
        pad = 0.06 * (b - a) if b > a else 0.5
        return 10.0 ** (a - pad), 10.0 ** (b + pad)
    pad = 0.06 * (hi - lo) if hi > lo else 1.0
    return lo - pad, hi + pad


def ticks(lo, hi, log):
    if log:
        cand = []
        for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1):
            for d in (1, 2, 5):
                v = d * 10.0 ** k
                if lo <= v <= hi:
                    cand.append((v, d))
        if len(cand) > 8:
            cand = [c for c in cand if c[1] == 1]
        out = [v for v, _ in cand]
        return out if len(out) >= 2 else [lo, hi]
    raw = (hi - lo) / 5.0
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    out, i = [], 0
    while start + i * step <= hi + 1e-9 * step:
        out.append(start + i * step)
        i += 1
    return out


def fmt(v):
    if v == 0 or abs(v) >= 1:
        if abs(v - round(v)) < 1e-6 * max(1.0, abs(v)):
            return str(int(round(v)))
        return "%.1f" % v
    return "%.2g" % v


def draw_panel(cv, box, p):
    x0, y0, x1, y1 = box
    xs_all = [x for s in p["series"] for x in s[0]] + [p["vline"]]
    ys_all = [y for s in p["series"] for y in s[1]] + [p["hline"]]
    xlo, xhi = data_range(xs_all, p["xlog"])
    ylo, yhi = data_range(ys_all, p["ylog"])
    fx = Axis(xlo, xhi, p["xlog"], x0, x1)
    fy = Axis(ylo, yhi, p["ylog"], y1, y0)

    for v in ticks(xlo, xhi, p["xlog"]):
        px = int(round(fx(v)))
        cv.line(px, y0, px, y1, LIGHT)
        cv.line(px, y1, px, y1 + 4, BLACK)
        s = fmt(v)
        cv.text(px - text_width(s) // 2, y1 + 8, s)
    for v in ticks(ylo, yhi, p["ylog"]):
        py = int(round(fy(v)))
        cv.line(x0, py, x1, py, LIGHT)
        cv.line(x0 - 4, py, x0, py, BLACK)
        s = fmt(v)
        cv.text(x0 - 7 - text_width(s), py - 5, s)

    cv.clip = (x0, y0, x1, y1)
    hy, vx = fy(p["hline"]), fx(p["vline"])
    cv.line(x0, hy, x1, hy, GRAY, DASHES["-."])
    cv.line(vx, y0, vx, y1, GRAY, DASHES[":"])
    for xs, ys, marker, ls in p["series"]:
        pts = [(fx(x), fy(y)) for x, y in zip(xs, ys)]
        for a, b in zip(pts, pts[1:]):
            cv.line(a[0], a[1], b[0], b[1], BLACK, DASHES[ls], width=2)
        for x, y in pts:
            cv.marker(x, y, marker, BLACK)
    cv.clip = cv.full

    cv.line(x0, y0, x1, y0, BLACK)
    cv.line(x0, y1, x1, y1, BLACK)
    cv.line(x0, y0, x0, y1, BLACK)
    cv.line(x1, y0, x1, y1, BLACK)
    cv.text(x0, y0 - 16, p["ylabel"])
    cv.text((x0 + x1) // 2 - text_width(p["xlabel"]) // 2, y1 + 26, p["xlabel"])


def two_panel(path, title, panels, legend):
    """panels: two dicts with keys xlabel, ylabel, xlog, ylog, hline, vline,
    series=[(xs, ys, marker, linestyle)]. legend: [(marker or None,
    linestyle, color name, label)]."""
    cv = Canvas(W, H)
    cv.text(W // 2 - text_width(title) // 2, 14, title)
    boxes = [(80, 60, 470, 400), (570, 60, 940, 400)]
    for box, p in zip(boxes, panels):
        draw_panel(cv, box, p)
    for i, (marker, ls, color, label) in enumerate(legend):
        col, row = divmod(i, 3)
        lx, ly = 80 + col * 490, 470 + row * 24
        c = COLORS[color]
        cv.line(lx, ly, lx + 40, ly, c, DASHES[ls], width=2)
        if marker:
            cv.marker(lx + 20, ly, marker, c)
        cv.text(lx + 50, ly - 4, label)
    cv.save(path)
