import numpy as np
import matplotlib.pyplot as plt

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


rng = np.random.default_rng()
region = build_floorplan()
grid = build_pattern_grid(region, rng)
for _ in range(10):
    grid = apply_rules(grid, region)

grid[sy(176), :] = 21
grid[sy(20) : sy(21), 0 : sx(50)] = 15
grid[-1, :] = 21

rgb = render_rgb(grid, region)
rgb = _scribe_vignette(rgb)
rgb = _micro_contrast(rgb, amount=0.05)

fig_w = width * pattern_sizex / 72
fig_h = height * pattern_sizey / 72
plt.figure(figsize=(max(fig_w, 16), max(fig_h, 16)))
plt.imshow(rgb, interpolation="nearest")
plt.axis("off")
plt.tight_layout()
plt.show()
