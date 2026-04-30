import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from matplotlib.animation import FuncAnimation

# 1 matplotlib inch = DISPLAY_DPI pixels → one canvas pixel per image pixel (crisp zoom)
DISPLAY_DPI = 100
plt.rcParams["image.interpolation"] = "nearest"
plt.rcParams["figure.dpi"] = DISPLAY_DPI

# Reference floorplan (scaled by sx/sy below); larger canvas = more detail
W_REF, H_REF = 100, 232
width, height = 144, 336
pattern_sizex = 5
pattern_sizey = 4


def sx(x):
    return int(round(x * width / W_REF))


def sy(y):
    return int(round(y * height / H_REF))

# Region IDs for material tinting + floorplan logic
R_SUB = 0
R_CORE = 1
R_L2 = 2
R_L3 = 3
R_NOC = 4
R_IO = 5
R_PHY = 6
R_MC = 7
R_PLL = 8
R_PAD = 9
R_PWR = 10
R_PORT = 11  # perimeter I/O pads / bumps

# --- Pattern tiles (5x4 binary) ------------------------------------------------
patterns = {
    0: np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    1: np.array([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    2: np.array([[1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    3: np.array([[1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1]]),
    4: np.array([[1, 0, 0, 0, 1], [1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [1, 0, 0, 0, 1]]),
    5: np.array([[1, 0, 0, 1, 1], [1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [1, 1, 0, 0, 1]]),
    6: np.array([[0, 1, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 0]]),
    7: np.array([[0, 1, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0]]),
    8: np.array([[0, 0, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]]),
    9: np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 0, 1, 0, 0], [0, 0, 0, 0, 0]]),
    10: np.array([[0, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]),
    11: np.array([[1, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]]),
    12: np.array([[1, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 1, 0, 0]]),
    13: np.array([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 0]]),
    14: np.array([[1, 1, 1, 1, 1], [1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [1, 1, 1, 1, 1]]),
    15: np.array([[0, 0, 1, 1, 1], [1, 1, 1, 0, 1], [1, 0, 1, 1, 1], [1, 1, 1, 0, 0]]),
    16: np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 1, 0, 0, 1]]),
    17: np.array([[0, 0, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 0, 0]]),
    18: np.array([[1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 1, 0, 0]]),
    19: np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]),
    20: np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 1, 0, 1, 0]]),
    21: np.array([[1, 1, 1, 1, 1], [1, 0, 1, 0, 1], [1, 1, 1, 1, 1], [1, 0, 1, 0, 1]]),
    22: np.array([[0, 0, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 0, 0, 0, 1]]),
    23: np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 1, 0, 1, 0]]),
    24: np.array([[1, 1, 0, 1, 1], [1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 1, 0, 1, 1]]),
    25: np.array([[0, 1, 1, 1, 0], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 1, 1, 0]]),
    26: np.array([[1, 0, 0, 0, 1], [1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]]),
    27: np.array([[1, 1, 0, 0, 1], [1, 1, 0, 0, 1], [1, 1, 0, 0, 1], [1, 1, 0, 0, 1]]),
    28: np.array([[0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [1, 1, 0, 0, 1], [1, 1, 0, 0, 1]]),
    29: np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    30: np.array([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]]),
    31: np.array([[0, 0, 0, 0, 1], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]),
    32: np.array([[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    33: np.array([[0, 1, 1, 1, 0], [1, 0, 1, 0, 1], [1, 1, 0, 1, 1], [0, 1, 1, 1, 0]]),
    34: np.array([[0, 0, 1, 0, 0], [0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0]]),
    35: np.array([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0]]),
    36: np.array([[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [1, 0, 1, 0, 1]]),
    37: np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]),
    38: np.array([[1, 1, 0, 1, 1], [0, 0, 1, 0, 0], [1, 1, 0, 1, 1], [0, 0, 1, 0, 0]]),
    39: np.array([[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0]]),
    40: np.array([[1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]]),
    41: np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]),
    42: np.array([[1, 0, 1, 1, 0], [0, 1, 0, 0, 1], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1]]),
    43: np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 1, 0, 1]]),
    44: np.array([[1, 1, 1, 0, 1], [1, 0, 1, 1, 0], [0, 1, 0, 1, 1], [1, 0, 1, 0, 1]]),
    45: np.array([[1, 0, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 0, 1, 0], [0, 1, 1, 0, 1]]),
    46: np.array([[0, 0, 0, 1, 1], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [1, 1, 0, 0, 0]]),
    47: np.array([[1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 1, 1, 1]]),
    48: np.array([[1, 1, 1, 1, 0], [1, 0, 0, 1, 0], [1, 0, 0, 1, 0], [0, 1, 1, 0, 1]]),
    49: np.array([[0, 1, 1, 0, 0], [1, 0, 0, 1, 1], [1, 0, 0, 1, 1], [0, 1, 1, 0, 0]]),
    50: np.array([[1, 0, 0, 0, 1], [0, 1, 1, 1, 0], [0, 1, 1, 1, 0], [1, 0, 0, 0, 1]]),
}

_MAX_STATE = max(patterns.keys())

# RGB multipliers — slightly higher contrast reads more like optical die shots
REGION_RGB = np.array(
    [
        [0.16, 0.18, 0.24],  # SUB (darker field)
        [0.38, 0.44, 0.52],  # CORE
        [0.52, 0.47, 0.40],  # L2
        [0.42, 0.52, 0.44],  # L3 (green-gray SRAM)
        [0.95, 0.93, 0.88],  # NOC (bright metal)
        [0.55, 0.50, 0.45],  # IO
        [0.60, 0.53, 0.48],  # PHY
        [0.48, 0.44, 0.54],  # MC
        [0.40, 0.46, 0.52],  # PLL
        [0.28, 0.26, 0.24],  # PAD (scribe)
        [0.78, 0.74, 0.70],  # PWR
        [0.92, 0.80, 0.45],  # PORT (gold bump)
    ],
    dtype=np.float64,
)

_CORE_X_SPLIT = sx(44)
_CORE_Y_SPLIT = sy(90)

# 16 registers × 8 bits — top-left CORE island, centered between L2 strips (not on PLL column).
# Full canvas ~720×1344 px; 1 screen px/bit was ~0.05% wide — use 2×2 px/bit so it stays visible unzoomed.
REGFILE_PY0 = sy(48) * pattern_sizey + 2
REGFILE_PX0 = sx(32) * pattern_sizex + 1
REGFILE_PIX_PER_BIT = 2  # horizontal pixels per logical bit
REGFILE_ROW_HEIGHT = 2  # pixels tall per register row
REGFILE_ROW_STRIDE = 3  # row height + 1px gap between registers
# Registers: multiplicative + additive so bits read over 5×4 tile texture
REGFILE_BIT_MULT = 0.11
REGFILE_BIT_ADD = 0.034
# IO “activity” pixels: same idea, very low contrast
IO_GLITCH_DELTA = 0.022
IO_GLITCH_FLIP_P = 0.028

_reg_file = np.zeros(16, dtype=np.uint8)
_io_glitch_coords = np.zeros((0, 2), dtype=np.int32)
_io_glitch_bits = np.array([], dtype=np.uint8)


def _tile_val(r, c, core_id):
    """Checkerboard of four logic textures per core block."""
    alt = ((r // 3) + (c // 3) + core_id) % 2
    inner = ((r // 2) % 2, (c // 2) % 2)
    if inner == (0, 0):
        return 20 if alt else 14
    if inner == (0, 1):
        return 42 if alt else 44
    if inner == (1, 0):
        return 4 if alt else 5
    return 33 if alt else 7


def _fill_rect(region, r0, r1, c0, c1, rid):
    region[r0:r1, c0:c1] = rid


def _stamp_perimeter_ports(region):
    """I/O pads / bumps around the die edge (inside scribe)."""
    h, w = region.shape
    # Outer scribe: dark frame
    _fill_rect(region, 0, h, 0, 1, R_PAD)
    _fill_rect(region, 0, h, w - 1, w, R_PAD)
    _fill_rect(region, 0, 1, 0, w, R_PAD)
    _fill_rect(region, h - 1, h, 0, w, R_PAD)

    # Second ring: staggered gold ports + bond fingers (I/O)
    for x in range(1, w - 1):
        t = (x // 3) % 3
        if t != 1:
            region[1, x] = R_PORT
        else:
            region[1, x] = R_IO
        b = ((x + 1) // 3) % 3
        if b != 1:
            region[h - 2, x] = R_PORT
        else:
            region[h - 2, x] = R_IO

    for y in range(2, h - 2):
        t = (y // 4) % 3
        if t != 1:
            region[y, 1] = R_PORT
        else:
            region[y, 1] = R_IO
        b = ((y + 2) // 4) % 3
        if b != 1:
            region[y, w - 2] = R_PORT
        else:
            region[y, w - 2] = R_IO

    # Corners: solid port markers
    for cy, cx in ((1, 1), (1, w - 2), (h - 2, 1), (h - 2, w - 2)):
        region[cy, cx] = R_PORT


def build_floorplan():
    """Floorplan scaled to current width/height + perimeter I/O."""
    region = np.full((height, width), R_SUB, dtype=np.uint8)

    # Left power spine (inset past port ring)
    _fill_rect(region, 0, height, sx(2), sx(6), R_PWR)

    # Top I/O (below port row)
    _fill_rect(region, sy(2), sy(10), sx(6), width - sx(6), R_IO)

    # Vertical L3 banks
    _fill_rect(region, sy(12), sy(90), sx(6), sx(14), R_L3)
    _fill_rect(region, sy(12), sy(90), sx(80), sx(88), R_L3)
    _fill_rect(region, sy(110), sy(190), sx(6), sx(14), R_L3)
    _fill_rect(region, sy(110), sy(190), sx(80), sx(88), R_L3)

    # Central NoC
    _fill_rect(region, sy(92), sy(102), sx(4), width - sx(4), R_NOC)

    # Horizontal power straps (common on real dies)
    for hy in (sy(48), sy(130), sy(210)):
        _fill_rect(region, hy, hy + max(2, sy(3) - sy(2)), sx(3), width - sx(3), R_PWR)

    # 2×2 core clusters
    cores = [
        (sy(16), sy(76), sx(16), sx(44), 0),
        (sy(16), sy(76), sx(48), sx(76), 1),
        (sy(104), sy(184), sx(16), sx(44), 2),
        (sy(104), sy(184), sx(48), sx(76), 3),
    ]
    for r0, r1, c0, c1, cid in cores:
        _fill_rect(region, r0, r1, c0, c1, R_CORE)
        dr = max(2, sy(4) - sy(0))
        _fill_rect(region, r0 + dr, r1 - dr, c0 + dr, c0 + sx(10), R_L2)
        _fill_rect(region, r0 + dr, r1 - dr, c1 - sx(10), c1 - dr, R_L2)

    for (r0, r1, c0, c1) in (
        (sy(20), sy(28), sx(16), sx(24)),
        (sy(64), sy(72), sx(16), sx(24)),
        (sy(108), sy(116), sx(16), sx(24)),
        (sy(156), sy(164), sx(16), sx(24)),
    ):
        _fill_rect(region, r0, r1, c0, c1, R_PLL)

    _fill_rect(region, 0, height - sy(16), sx(90), sx(96), R_MC)

    _fill_rect(region, sy(192), height - 1, sx(14), sx(84), R_PHY)
    _fill_rect(region, sy(200), height - sy(4), sx(4), sx(90), R_IO)

    _fill_rect(region, sy(12), sy(190), sx(14), sx(16), R_SUB)
    _fill_rect(region, sy(12), sy(190), sx(78), sx(80), R_SUB)
    _fill_rect(region, sy(12), sy(190), sx(44), sx(48), R_SUB)

    _stamp_perimeter_ports(region)
    return region


def build_pattern_grid(region, rng):
    """Assign pattern indices from region + position."""
    grid = np.zeros((height, width), dtype=np.int64)

    for y in range(height):
        for x in range(width):
            rid = region[y, x]
            if rid == R_SUB:
                grid[y, x] = rng.choice([0, 1, 8, 9])
            elif rid == R_PAD:
                grid[y, x] = 22 if (x + y) % 2 == 0 else 21
            elif rid == R_PORT:
                grid[y, x] = 25 if (x + y) % 2 else 13
            elif rid == R_PWR:
                grid[y, x] = 16 if y % 2 == 0 else 30
            elif rid == R_NOC:
                grid[y, x] = 19 if y % 2 == 0 else 32
            elif rid == R_L3:
                grid[y, x] = 23 if (x // 2 + y // 2) % 2 == 0 else 36
            elif rid == R_L2:
                grid[y, x] = 12 if (x + y) % 2 else 11
            elif rid == R_MC:
                grid[y, x] = 27 if y % 3 else 28
            elif rid == R_IO:
                grid[y, x] = rng.choice([13, 38, 39, 46])
            elif rid == R_PHY:
                grid[y, x] = 38 if (x // 2) % 2 else 39
            elif rid == R_PLL:
                grid[y, x] = 34 if (x + y) % 2 else 35
            elif rid == R_CORE:
                cy = 0 if y < _CORE_Y_SPLIT else 2
                cx = 0 if x < _CORE_X_SPLIT else 1
                cid = cy + cx
                grid[y, x] = _tile_val(y, x, cid)
            else:
                grid[y, x] = 14

    for vx in (sx(20), sx(40), sx(60), sx(80)):
        if vx < width - 1:
            grid[0:height, vx] = np.where(rng.random(height) > 0.15, 17, 16)
            region[0:height, vx] = R_PWR

    return grid


def _render_cell(pattern, region_id, mix_modulation):
    mod_pat = patterns[0]
    mod = 1
    if mix_modulation:
        if pattern[0][0] == 1:
            mod = 7
        elif pattern[0][4] == 1:
            mod = 1
            mod_pat = patterns[10]
        elif pattern[1][0] == 1 or pattern[2][0] == 1 or pattern[1][3] == 1:
            mod = 2
            mod_pat = patterns[6]
        elif pattern[2][3] == 0:
            mod = 3
            mod_pat = patterns[6]
    tile = (pattern + mod_pat) * mod
    return tile.astype(np.float64)


def render_rgb(grid, region):
    ph = height * pattern_sizey
    pw = width * pattern_sizex
    out = np.zeros((ph, pw, 3), dtype=np.float64)
    tmax = 1e-9

    for y in range(height):
        for x in range(width):
            pid = int(grid[y, x]) % (_MAX_STATE + 1)
            pat = patterns.get(pid, patterns[0])
            rid = int(region[y, x])
            mix = rid not in (R_L3, R_NOC, R_PWR, R_PAD, R_MC, R_PORT)
            tile = _render_cell(pat, rid, mix_modulation=mix)
            g = tile / 14.0
            tmax = max(tmax, g.max())
            sy, sx = y * pattern_sizey, x * pattern_sizex
            rgb = REGION_RGB[rid] * g[..., None]
            out[sy : sy + pattern_sizey, sx : sx + pattern_sizex] = rgb

    if tmax > 0:
        out = np.clip(out / (tmax * 0.78), 0, 1)
    return out


def _scribe_vignette(rgb):
    """Darken toward edges like a packaged die / microscope falloff."""
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    d = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    d = d / (0.5 * min(h, w) + 1e-9)
    v = 0.72 + 0.28 * np.clip(d, 0, 1) ** 0.55
    return np.clip(rgb * v[..., None], 0, 1)


def _micro_contrast(rgb, amount=0.06):
    """Slight local punch (die metal vs oxide)."""
    return np.clip(rgb * (1.0 + amount) - amount * 0.5, 0, 1)


def _clamp_rc(r, c):
    return max(0, min(height - 1, int(r))), max(0, min(width - 1, int(c)))


# Traffic may only use these regions (NoC mesh + power straps / vertical buses)
BUS_REGION_IDS = (R_NOC, R_PWR)


def _bus_mask(region):
    return np.isin(region, BUS_REGION_IDS)


def _nearest_on_bus(r, c, mask):
    """Snap a target cell to the closest bus tile (for endpoints near cores / MC / PHY)."""
    r, c = _clamp_rc(r, c)
    if mask[r, c]:
        return r, c
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return r, c
    d = (ys - r) ** 2 + (xs - c) ** 2
    j = int(np.argmin(d))
    return int(ys[j]), int(xs[j])


def _bfs_bus_path(mask, sr, sc, gr, gc):
    """Shortest 4-connected path only on bus cells; empty if disconnected."""
    h, w = mask.shape
    sr, sc = _clamp_rc(sr, sc)
    gr, gc = _clamp_rc(gr, gc)
    if not mask[sr, sc] or not mask[gr, gc]:
        return []
    if (sr, sc) == (gr, gc):
        return [(sr, sc)]
    parents = {}
    q = deque([(sr, sc)])
    visited = {(sr, sc)}
    goal = None
    while q:
        r, c = q.popleft()
        if (r, c) == (gr, gc):
            goal = (r, c)
            break
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and (nr, nc) not in visited:
                visited.add((nr, nc))
                parents[(nr, nc)] = (r, c)
                q.append((nr, nc))
    if goal is None:
        return []
    path = []
    cur = goal
    while cur != (sr, sc):
        path.append(cur)
        cur = parents[cur]
    path.append((sr, sc))
    path.reverse()
    return path


def _chain_bus_path(mask, waypoints):
    """Connect ordered waypoints by shortest bus-only segments; dedupe shared joints."""
    snapped = [_nearest_on_bus(r, c, mask) for r, c in waypoints]
    full = []
    for i in range(len(snapped) - 1):
        seg = _bfs_bus_path(mask, snapped[i][0], snapped[i][1], snapped[i + 1][0], snapped[i + 1][1])
        if not seg:
            continue
        if full and seg[0] == full[-1]:
            seg = seg[1:]
        full.extend(seg)
    return full


def _random_bus_routes(mask, n_pairs, rng, min_len=10):
    """Extra routes between random bus tiles (deterministic if rng seeded)."""
    ys, xs = np.where(mask)
    if len(ys) < 8:
        return []
    out = []
    for _ in range(n_pairs * 3):
        if len(out) >= n_pairs:
            break
        a = int(rng.integers(0, len(ys)))
        b = int(rng.integers(0, len(ys)))
        if a == b:
            continue
        p = _bfs_bus_path(mask, int(ys[a]), int(xs[a]), int(ys[b]), int(xs[b]))
        if len(p) >= min_len:
            out.append(p)
    return out


def build_traffic_routes(region, rng=None):
    """
    Routes follow only NoC + power-bus cells (same `region` as rendering, after straps).
    Waypoints are hints; endpoints snap to the nearest bus, then BFS connects.
    """
    rng = rng or np.random.default_rng(42)
    mask = _bus_mask(region)
    noc_y = (sy(92) + sy(102)) // 2
    mid_x = width // 2
    l3_left = _clamp_rc(sy(51), sx(10))
    l3_right = _clamp_rc(sy(51), width - sx(10))
    tl = _clamp_rc(sy(46), sx(30))
    tr = _clamp_rc(sy(46), sx(62))
    bl = _clamp_rc(sy(144), sx(30))
    br = _clamp_rc(sy(144), sx(62))
    _, mc_x = _clamp_rc(0, sx(93))
    _, bus = _clamp_rc(0, sx(40))
    phy_y, _ = _clamp_rc((sy(192) + height - 1) // 2, sx(50))

    hy_straps = (sy(48), sy(130), sy(210))
    left_spine = sx(4)

    extra_hw = []
    for hy in hy_straps:
        extra_hw.append([_clamp_rc(hy, sx(25)), _clamp_rc(noc_y, sx(25)), _clamp_rc(hy, sx(70))])

    route_waypoints = [
        [tl, _clamp_rc(noc_y, sx(45)), tr],
        [bl, _clamp_rc(noc_y, mid_x), br],
        [tl, _clamp_rc(noc_y, mid_x), br],
        [tr, _clamp_rc(noc_y, sx(55)), bl],
        [bl, _clamp_rc(noc_y, sx(35)), tr],
        [br, _clamp_rc(noc_y, mid_x), tl],
        [bl, _clamp_rc(noc_y, sx(58)), tr],
        [
            l3_left,
            _clamp_rc(noc_y, sx(20)),
            _clamp_rc(noc_y, mid_x),
            _clamp_rc(noc_y, width - sx(20)),
            l3_right,
        ],
        [l3_right, _clamp_rc(noc_y, mid_x), l3_left],
        [_clamp_rc(sy(30), bus), _clamp_rc(noc_y, bus), _clamp_rc(sy(160), bus)],
        [tl, _clamp_rc(tl[0], mc_x), _clamp_rc(phy_y, mc_x)],
        [tr, _clamp_rc(tr[0], mc_x), _clamp_rc(phy_y, mc_x)],
        [
            _clamp_rc(sy(8), sx(72)),
            _clamp_rc(noc_y, sx(72)),
            _clamp_rc(height - sy(8), sx(72)),
        ],
        [_clamp_rc(sy(25), left_spine), _clamp_rc(noc_y, left_spine), _clamp_rc(sy(200), left_spine)],
        [_clamp_rc(sy(15), sx(20)), _clamp_rc(noc_y, sx(20)), _clamp_rc(sy(280), sx(20))],
        [_clamp_rc(sy(15), sx(40)), _clamp_rc(noc_y, sx(40)), _clamp_rc(sy(280), sx(40))],
        [_clamp_rc(sy(15), sx(60)), _clamp_rc(noc_y, sx(60)), _clamp_rc(sy(280), sx(60))],
        [_clamp_rc(sy(15), sx(80)), _clamp_rc(noc_y, sx(80)), _clamp_rc(sy(280), sx(80))],
        [
            _clamp_rc(noc_y, sx(12)),
            _clamp_rc(noc_y, mid_x),
            _clamp_rc(noc_y, width - sx(12)),
        ],
    ] + extra_hw

    routes = [_chain_bus_path(mask, wp) for wp in route_waypoints]
    routes = [r for r in routes if len(r) > 6]
    routes.extend(_random_bus_routes(mask, 36, rng, min_len=10))
    if not routes:
        ys, xs = np.where(mask)
        if len(ys) > 0:
            i0 = len(ys) // 4
            i1 = len(ys) // 2
            fb = _bfs_bus_path(mask, int(ys[i0]), int(xs[i0]), int(ys[i1]), int(xs[i1]))
            if fb:
                routes = [fb]
    return routes


def _draw_packet_pixels(rgb, pr, pc, color, size, gain):
    """Solid size×size square of pixels (size 1..8), centered on (pr, pc)."""
    h, w = rgb.shape[:2]
    pr, pc = int(round(pr)), int(round(pc))
    size = int(np.clip(size, 1, 8))
    r0 = pr - (size - 1) // 2
    c0 = pc - (size - 1) // 2
    area = size * size
    gp = gain / (float(area) ** 0.55)
    for dy in range(size):
        for dx in range(size):
            py, px = r0 + dy, c0 + dx
            if 0 <= py < h and 0 <= px < w:
                rgb[py, px] += gp * color


def _pulse_l2_l3_nearest_to_bus(activity, region, bus_r, bus_c, max_d=18):
    """Single strongest pulse on the nearest L2 or L3 tile to this bus cell (source/dest)."""
    best = None
    bestd = max_d + 1
    for y in range(height):
        for x in range(width):
            rid = region[y, x]
            if rid != R_L2 and rid != R_L3:
                continue
            d = abs(y - bus_r) + abs(x - bus_c)
            if d < bestd:
                bestd = d
                best = (y, x)
    if best is not None and bestd <= max_d:
        activity[best[0], best[1]] += 2.6


def _accumulate_cache_endpoints(activity, region, path, u, L):
    """
    L2/L3 only react when a packet is leaving the route start or arriving at the end
    (not while moving along the bus). u is position along path in cell units [0, L).
    """
    if L < 1:
        return
    win = 0.85
    if L == 1:
        if u <= win:
            r, c = path[0]
            _pulse_l2_l3_nearest_to_bus(activity, region, r, c)
        return
    if u < win:
        r, c = path[0]
        _pulse_l2_l3_nearest_to_bus(activity, region, r, c)
    if u >= L - win:
        r, c = path[-1]
        _pulse_l2_l3_nearest_to_bus(activity, region, r, c)


# Within each 4×5 tile: four 2×2 solid squares + four 1×1 center column pixels (no gradients).
_L2_ADD = np.array([0.18, 0.15, 0.12], dtype=np.float64)
_L3_ADD = np.array([0.12, 0.24, 0.16], dtype=np.float64)
_CACHE_2X2 = (
    (slice(0, 2), slice(0, 2)),
    (slice(0, 2), slice(3, 5)),
    (slice(2, 4), slice(0, 2)),
    (slice(2, 4), slice(3, 5)),
)
_CACHE_1X1 = ((0, 2), (1, 2), (2, 2), (3, 2))


def _apply_cache_feedback(out, region, activity):
    """Solid square regions only: uniform additive RGB per block (no multiply, no blue wash)."""
    ys, xs = np.where(activity > 1e-6)
    for i in range(len(ys)):
        y, x = int(ys[i]), int(xs[i])
        rid = region[y, x]
        if rid != R_L2 and rid != R_L3:
            continue
        a = min(3.0, float(activity[y, x]))
        n_on = int(np.clip(round(a * 1.1), 0, 8))
        if n_on <= 0:
            continue
        add = _L2_ADD if rid == R_L2 else _L3_ADD
        sy0, sx0 = y * pattern_sizey, x * pattern_sizex
        sl = out[sy0 : sy0 + pattern_sizey, sx0 : sx0 + pattern_sizex]
        for b in range(min(4, n_on)):
            s0, s1 = _CACHE_2X2[b]
            sub = sl[s0, s1, :]
            sub[:, :] = np.clip(sub + add, 0, 1)
        for j in range(max(0, n_on - 4)):
            py, px = _CACHE_1X1[j]
            sl[py, px, :] = np.clip(sl[py, px, :] + add, 0, 1)


def _apply_pll_toggles(out, region, frame):
    """Independent toggling “bits” inside PLL tiles (different periods + per-macro phase)."""
    py = np.arange(pattern_sizey, dtype=np.int32)[:, None]
    px = np.arange(pattern_sizex, dtype=np.int32)[None, :]
    f = int(frame)
    for y in range(height):
        for x in range(width):
            if region[y, x] != R_PLL:
                continue
            sy0, sx0 = y * pattern_sizey, x * pattern_sizex
            block = out[sy0 : sy0 + pattern_sizey, sx0 : sx0 + pattern_sizex]
            sh = (x + y * 7 + f) & 3
            b0 = ((px + py + f + sh) & 1).astype(np.float64)
            b1 = ((px * 3 + py + (f >> 1) + sh) & 1).astype(np.float64)
            b2 = ((px + f // 2 + y) % 3 == 0).astype(np.float64)
            b3 = ((py + f // 4 + x) % 4 < 2).astype(np.float64)
            flick = (
                0.055 * (b0 - 0.5) * 2.0
                + 0.045 * (b1 - 0.5) * 2.0
                + 0.04 * (b2 - 0.33)
                + 0.035 * (b3 - 0.5) * 2.0
            )
            block[:, :] = np.clip(block * (1.0 + flick)[..., None], 0, 1)


def _step_register_file(frame, rng):
    """R0 up / R1 down every frame; R2–R15 random on period 4,9,8,12 cycling."""
    global _reg_file
    _reg_file[0] = frame % 256
    _reg_file[1] = (255 - (frame % 256)) % 256
    periods = (4, 9, 8, 12)
    for i in range(2, 16):
        p = periods[(i - 2) % 4]
        if frame % p == 0:
            _reg_file[i] = int(rng.integers(0, 256))


def _draw_register_file(out):
    """8 bits × REGFILE_PIX_PER_BIT wide × REGFILE_ROW_HEIGHT tall; gap REGFILE_ROW_STRIDE per register."""
    h, w, _ = out.shape
    dm = REGFILE_BIT_MULT
    da = REGFILE_BIT_ADD
    ppb = REGFILE_PIX_PER_BIT
    rh = REGFILE_ROW_HEIGHT
    rs = REGFILE_ROW_STRIDE
    for ri in range(16):
        v = int(_reg_file[ri])
        for row_off in range(rh):
            py = REGFILE_PY0 + ri * rs + row_off
            if py < 0 or py >= h:
                continue
            for bi in range(8):
                bit = (v >> (7 - bi)) & 1
                s = 1.0 if bit else -1.0
                for dx in range(ppb):
                    px = REGFILE_PX0 + bi * ppb + dx
                    if px < 0 or px >= w:
                        continue
                    base = out[py, px, :]
                    out[py, px, :] = np.clip(base * (1.0 + s * dm) + s * da, 0, 1)


def _init_io_glitch(region, rng):
    """One sample pixel per IO cell in top + bottom strips; bits flip subtly each frame."""
    coords = []
    for y in range(sy(4), sy(9)):
        for x in range(sx(24), sx(58)):
            if region[y, x] == R_IO:
                py = y * pattern_sizey + pattern_sizey // 2
                px = x * pattern_sizex + pattern_sizex // 2
                coords.append((py, px))
    y_lo = max(0, sy(200))
    y_hi = min(height, sy(214))
    for y in range(y_lo, y_hi):
        for x in range(sx(24), sx(72)):
            if region[y, x] == R_IO:
                py = y * pattern_sizey + pattern_sizey // 2
                px = x * pattern_sizex + pattern_sizex // 2
                coords.append((py, px))
    if not coords:
        return np.zeros((0, 2), dtype=np.int32), np.array([], dtype=np.uint8)
    arr = np.array(coords, dtype=np.int32)
    bits = rng.integers(0, 2, size=len(coords), dtype=np.uint8)
    return arr, bits


def _apply_io_bit_glitch(out, rng):
    """Random bit flips on IO sample pixels; uniform ± tint vs current pixel."""
    if _io_glitch_coords.shape[0] == 0:
        return
    h, w, _ = out.shape
    d = IO_GLITCH_DELTA
    p = IO_GLITCH_FLIP_P
    for i in range(_io_glitch_coords.shape[0]):
        if rng.random() < p:
            _io_glitch_bits[i] ^= 1
        py, px = int(_io_glitch_coords[i, 0]), int(_io_glitch_coords[i, 1])
        if py < 0 or py >= h or px < 0 or px >= w:
            continue
        base = out[py, px, :]
        m = 1.0 + d if _io_glitch_bits[i] else 1.0 - d
        out[py, px, :] = np.clip(base * m, 0, 1)


def flow_frame(base_rgb, routes, route_colors, region, frame, rng, speed=3.4, packets_per_route=5):
    """Overlay moving packets; L2/L3 pulse only near route source/dest (not along the bus)."""
    out = base_rgb.copy()
    activity = np.zeros((height, width), dtype=np.float64)
    t = frame * speed
    for ri, path in enumerate(routes):
        if not path:
            continue
        L = len(path)
        col = route_colors[ri % len(route_colors)]
        for k in range(packets_per_route):
            phase = (ri * 41 + k * (L // max(1, packets_per_route)) + k * 17) % L
            u = (t + phase) % L
            i0 = int(u) % L
            i1 = (i0 + 1) % L
            f = u - int(u)
            r0, c0 = path[i0]
            r1, c1 = path[i1]
            pr = (1 - f) * (r0 * pattern_sizey + pattern_sizey // 2) + f * (r1 * pattern_sizey + pattern_sizey // 2)
            pc = (1 - f) * (c0 * pattern_sizex + pattern_sizex // 2) + f * (c1 * pattern_sizex + pattern_sizex // 2)
            gain = max(0.22, 0.52 - 0.06 * k)
            psize = (ri + k * 3 + frame + ri * 7) % 8 + 1
            _draw_packet_pixels(out, pr, pc, col, psize, gain)
            _accumulate_cache_endpoints(activity, region, path, u, L)
    _apply_cache_feedback(out, region, activity)
    _apply_pll_toggles(out, region, frame)
    _step_register_file(frame, rng)
    _draw_register_file(out)
    _apply_io_bit_glitch(out, rng)
    return np.clip(out, 0, 1)


def apply_rules(grid, region):
    new_grid = np.copy(grid)
    states = list(range(_MAX_STATE + 1))
    for y in range(height):
        for x in range(width):
            if region[y, x] != R_SUB:
                continue
            neighbors = [
                grid[(y - 1) % height, x],
                grid[(y - 2) % height, x],
                grid[(y + 1) % height, x],
                grid[y, (x - 1) % width],
                grid[y, (x + 1) % width],
            ]
            counts = {state: neighbors.count(state) for state in states}
            if counts.get((grid[y, x] + 1) % 4, 0) >= 2:
                new_state = (grid[y, x] + 1) % 9
            elif grid[y - 1, x] == 10:
                new_state = 10
            else:
                new_state = grid[y, x]
            new_grid[y, x] = new_state
    return new_grid


# L2 refresh: tick on these frame boundaries; one random RAM block per tick, random subset size
_L2_REGEN_PERIODS = (2, 5, 9, 13)

# L3: four vertical banks, each on its own period (subsections)
_L3_BANK_RECTS = (
    (sy(12), sy(90), sx(6), sx(14)),
    (sy(12), sy(90), sx(80), sx(88)),
    (sy(110), sy(190), sx(6), sx(14)),
    (sy(110), sy(190), sx(80), sx(88)),
)
_L3_REGEN_PERIODS = (12, 13, 26, 31)

# Memory controller: one floorplan rect; subsection regen on this period
_MC_RECT = (0, height - sy(16), sx(90), sx(96))
_MC_REGEN_PERIOD = 15


def _l2_ram_block_rects():
    """Eight L2 strips (left + right per core) — same geometry as build_floorplan."""
    rects = []
    cores = [
        (sy(16), sy(76), sx(16), sx(44), 0),
        (sy(16), sy(76), sx(48), sx(76), 1),
        (sy(104), sy(184), sx(16), sx(44), 2),
        (sy(104), sy(184), sx(48), sx(76), 3),
    ]
    dr = max(2, sy(4) - sy(0))
    for r0, r1, c0, c1, _cid in cores:
        rects.append((r0 + dr, r1 - dr, c0 + dr, c0 + sx(10)))
        rects.append((r0 + dr, r1 - dr, c1 - sx(10), c1 - dr))
    return rects


_L2_BLOCK_RECTS = _l2_ram_block_rects()


def _regen_random_subset_in_rect(grid, region, r0, r1, c0, c1, rid, patterns_choices, rng):
    """Pick random fraction of cells with region id `rid` in rect; set pattern from patterns_choices."""
    sub = region[r0:r1, c0:c1]
    ys, xs = np.where(sub == rid)
    if ys.size == 0:
        return False
    ys = ys + r0
    xs = xs + c0
    n = ys.size
    frac = float(rng.uniform(0.12, 1.0))
    k = max(1, min(n, int(round(frac * n))))
    pick = rng.choice(n, size=k, replace=False)
    for j in pick:
        y, x = int(ys[j]), int(xs[j])
        grid[y, x] = rng.choice(patterns_choices)
    return True


def _maybe_regenerate_base_rgb(grid, region, frame, rng):
    """L2, L3, and MC tile regen; single re-render when anything changed."""
    if frame <= 0:
        return None
    changed = False

    if any(frame % p == 0 for p in _L2_REGEN_PERIODS):
        bi = int(rng.integers(0, len(_L2_BLOCK_RECTS)))
        r0, r1, c0, c1 = _L2_BLOCK_RECTS[bi]
        if _regen_random_subset_in_rect(grid, region, r0, r1, c0, c1, R_L2, [11, 12], rng):
            changed = True

    for bi, period in enumerate(_L3_REGEN_PERIODS):
        if frame % period != 0:
            continue
        r0, r1, c0, c1 = _L3_BANK_RECTS[bi]
        if _regen_random_subset_in_rect(grid, region, r0, r1, c0, c1, R_L3, [23, 36], rng):
            changed = True

    if frame % _MC_REGEN_PERIOD == 0:
        r0, r1, c0, c1 = _MC_RECT
        if _regen_random_subset_in_rect(grid, region, r0, r1, c0, c1, R_MC, [27, 28], rng):
            changed = True

    if not changed:
        return None
    out = render_rgb(grid, region)
    out = _scribe_vignette(out)
    out = _micro_contrast(out, amount=0.05)
    return out


# --- Static die + traffic animation ------------------------------------------------
rng = np.random.default_rng()
region = build_floorplan()
_io_glitch_coords, _io_glitch_bits = _init_io_glitch(region, rng)
grid = build_pattern_grid(region, rng)
for _ in range(10):
    grid = apply_rules(grid, region)

grid[sy(176), :] = 21
grid[sy(20) : sy(21), 0 : sx(50)] = 15
grid[-1, :] = 21

rgb_base = render_rgb(grid, region)
rgb_base = _scribe_vignette(rgb_base)
rgb_base = _micro_contrast(rgb_base, amount=0.05)

routes = build_traffic_routes(region, rng)
# Seven similar cyans + one slightly cooler highlight
route_colors = np.array(
    [
        [0.30, 0.88, 0.99],
        [0.32, 0.87, 1.0],
        [0.28, 0.89, 0.98],
        [0.31, 0.88, 0.97],
        [0.29, 0.86, 0.99],
        [0.33, 0.87, 0.98],
        [0.26, 0.84, 1.0],
    ],
    dtype=np.float64,
)

_frame0 = flow_frame(rgb_base, routes, route_colors, region, 0, rng)
_h, _w = _frame0.shape[0], _frame0.shape[1]
fig, ax = plt.subplots(
    figsize=(_w / DISPLAY_DPI, _h / DISPLAY_DPI),
    dpi=DISPLAY_DPI,
    facecolor="black",
)
fig.subplots_adjust(0, 0, 1, 1)
im = ax.imshow(
    _frame0,
    interpolation="nearest",
    aspect="equal",
    origin="upper",
    filternorm=False,
)
ax.axis("off")
ax.set_position([0, 0, 1, 1])

# 240 distinct frames (~9.1 s at 38 ms/frame). FuncAnimation loops forever unless repeat=False.
n_frames = 1240
interval_ms = 38
ANIM_REPEAT = True  # False: one play-through, then stops (no loop)

def _update(frame):
    global rgb_base
    new_base = _maybe_regenerate_base_rgb(grid, region, frame, rng)
    if new_base is not None:
        rgb_base = new_base
    im.set_array(flow_frame(rgb_base, routes, route_colors, region, frame, rng))
    return (im,)


ani = FuncAnimation(
    fig,
    _update,
    frames=n_frames,
    interval=interval_ms,
    blit=False,
    repeat=ANIM_REPEAT,
)
plt.show()
