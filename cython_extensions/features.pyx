# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, infer_types=True
"""Full-game observation features in the style of AlphaStar / DI-Star.

Three modalities, collected from a ``python-sc2`` ``BotAI`` instance:

* **entities** — one flat set of up to ``MAX_ENTITIES`` visible units
  (self, ally, neutral, enemy), then units loaded in transports, then one
  row per effect position (storms, scans, force fields, ...;
  ``EC_TYPE >= NUM_UNIT_TYPES`` except python-sc2's fake effects, which
  keep their raw unit type as in AlphaStar). Continuous state lives in
  ``entity_features`` (ratios / log-scales in ``[0, 1]``); discrete state
  lives in ``entity_categorical`` as integer indices (``0`` = none/unknown)
  meant to be embedded downstream. This mirrors the AlphaStar raw
  interface and DI-Star ``entity_list``: no one-hot expansion here.
* **spatial** — ``(C, H, W)`` map stack (default 128x128, any size): terrain
  planes plus unit-density / hp-mass *minimap feature layers* (PySC2-style
  inputs, same role as AlphaStar's seven minimap planes). Only the playable
  area is mapped, with one scale for both axes (top-left aligned, short side
  zero-padded), and grids are area-averaged so a cell holds e.g. the share
  of it that is pathable. The learned scatter connection
  itself (transformer embeddings → map cells) lives in the model, not here:
  ``entity_positions`` + ``entity_mask`` are its inputs (see the private
  note ``notes/scatter_connection.md`` for the reference op).
* **scalar** — ``(D,)`` global player vector: game time, log-scaled
  economy, supply, army, races, upgrade count, alert flags, spawn, score
  stats (split killed units/structures, lost, spent). Researched upgrades
  are a separate ``NUM_UPGRADES`` multi-hot.

Facing is encoded as a sin/cos pair (no 1.0 -> 0.0 wrap discontinuity).
Mined resources use an initial-contents table (1800 minerals / 2250
vespene, small-field variants excepted) mirroring AlphaStar's
``INITIAL_RESOURCE_CONTENTS``.

All spatial planes are ``float32`` in ``[0, 1]`` and already masked to the
playable area. Entity x/y are measured from the playable area's corner and
divided by its longer side; ``entity_positions`` are the same rescaled to the
spatial grid (cell ``int(p * size)``), identical for square sizes.
``entity_mask`` marks real rows (``1.0``) vs padding.
``unit_tags[i]`` is the game tag of unit / cargo row ``i``.
"""
from dataclasses import dataclass
from operator import itemgetter
from typing import List, Optional, Tuple

import numpy as np

cimport numpy as cnp

from libc.math cimport ceil, cos, floor, log, log1p, sin
from s2clientprotocol.raw_pb2 import Unit as _RawUnit
from sc2.constants import FakeEffectID
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.unit import Unit
from sc2.units import Units

# -----------------------------------------------------------------------------
# ID tables. Index 0 is reserved for none/unknown/padding everywhere, so every
# categorical column is a plain embedding lookup (no one-hot blowup even for
# the ~1380 abilities / ~2000 unit types).
# -----------------------------------------------------------------------------
ABILITY_IDS = [ability.value for ability in AbilityId]
BUFF_IDS = [buff.value for buff in BuffId]
UNIT_TYPE_IDS = [unit_type.value for unit_type in UnitTypeId]
UPGRADE_IDS = [upgrade.value for upgrade in UpgradeId]

ABILITY_DICT = {ability_id: i + 1 for i, ability_id in enumerate(ABILITY_IDS)}
BUFF_DICT = {buff_id: i + 1 for i, buff_id in enumerate(BUFF_IDS)}
UNIT_TYPE_DICT = {unit_id: i + 1 for i, unit_id in enumerate(UNIT_TYPE_IDS)}
UPGRADE_DICT = {upgrade_id: i + 1 for i, upgrade_id in enumerate(UPGRADE_IDS)}

NUM_ABILITIES = len(ABILITY_IDS) + 1
NUM_BUFFS = len(BUFF_IDS) + 1
NUM_UNIT_TYPES = len(UNIT_TYPE_IDS) + 1
NUM_UPGRADES = len(UPGRADE_IDS) + 1
# Effects are entity rows too (AlphaStar's add_effects_to_units): their
# EC_TYPE is NUM_UNIT_TYPES + EffectId value (NUM_UNIT_TYPES itself = an
# effect id this table does not know), so the type embedding needs
# NUM_ENTITY_TYPES rows. python-sc2's fake effects (KD8 charge, parasitic
# bomb, force field) are units in the raw API and keep their unit type.
NUM_EFFECT_TYPES = len(EffectId)
NUM_ENTITY_TYPES = NUM_UNIT_TYPES + NUM_EFFECT_TYPES
_FAKE_EFFECT_TYPE = {
    name: UNIT_TYPE_DICT.get(unit_type, 0)
    for unit_type, name in FakeEffectID.items()
}
# Raw unit types python-sc2 turns into state.effects; skipped as units.
cdef frozenset _FAKE_EFFECT_UNITS = frozenset(FakeEffectID)
cdef int _DISPLAY_PLACEHOLDER = 4  # raw_pb2.Placeholder: a planned building

# -----------------------------------------------------------------------------
# Layout constants.
# -----------------------------------------------------------------------------
MAX_ENTITIES = 512  # single AlphaStar-style entity pool (all alliances)
TARGET_SPATIAL_SIZE = (128, 128)  # AlphaStar minimap resolution

# Entity numeric columns (continuous, [0, 1]).
cdef int EN_X = 0
cdef int EN_Y = 1
cdef int EN_FACING_SIN = 2  # sin(facing) * 0.5 + 0.5
cdef int EN_FACING_COS = 3  # cos(facing) * 0.5 + 0.5
cdef int EN_HP = 4
cdef int EN_SHIELD = 5
cdef int EN_ENERGY = 6
cdef int EN_RADIUS = 7
cdef int EN_CARGO_TAKEN = 8
cdef int EN_CARGO_MAX = 9
cdef int EN_BUILD_PROGRESS = 10
cdef int EN_WEAPON_CD = 11
cdef int EN_SPEED = 12
cdef int EN_MINERALS = 13
cdef int EN_VESPENE = 14
cdef int EN_HARVESTERS = 15
cdef int EN_BUFF_DUR0 = 16  # first buff's remaining loops / 60
cdef int EN_BUFF_FRAC = 17  # remain / max of the first buff's duration
cdef int EN_ORDER_X = 18
cdef int EN_ORDER_Y = 19
cdef int EN_ENGAGED = 20
cdef int EN_ORDER_PROGRESS = 21  # first order progress in [0, 1]
cdef int EN_MINED = 22  # log-norm mined resources (initial - current)
cdef int EN_DETECT = 23  # log-norm detect_range / 16
cdef int EN_POS_Z = 24  # clip((pos.z + 16) / 32): same scale as "height"
ENTITY_NUM_DIM = 25

# Entity categorical columns (integer indices, 0 = none/unknown).
cdef int EC_TYPE = 0
cdef int EC_ALLIANCE = 1  # 1 self, 2 ally, 3 neutral, 4 enemy (0 = padding)
cdef int EC_DISPLAY = 2
cdef int EC_CLOAK = 3
cdef int EC_ORDER_ABILITY = 4
cdef int EC_ORDER_TARGET_UNIT = 5
cdef int EC_BUFF0 = 6
cdef int EC_BUFF1 = 7
cdef int EC_FLYING = 8
cdef int EC_BURROWED = 9
cdef int EC_HALLUC = 10
cdef int EC_ACTIVE = 11
cdef int EC_POWERED = 12
cdef int EC_SELECTED = 13
cdef int EC_ATK_UP = 14
cdef int EC_ARMOR_UP = 15
cdef int EC_SHIELD_UP = 16
cdef int EC_ORDER_LENGTH = 17  # capped queued order count, 0-8
cdef int EC_ON_SCREEN = 18  # AlphaStar SELECTABLE mask input
cdef int EC_BLIP = 19  # sensor-tower snapshot (fog blip)
cdef int EC_IN_CARGO = 20  # 1 on cargo rows (units inside a transport)
cdef int EC_ADDON = 21  # addon unit-type idx, 0 = none, 1 = present-unknown
cdef int EC_ENGAGED_TYPE = 22  # engaged-target unit-type idx, 0 = none/unknown
cdef int EC_OWNER = 23  # proto.owner capped to 0-15 (e.g. neutral ~= 15)
ENTITY_CAT_DIM = 24

SPATIAL_CHANNEL_NAMES = [
    "height",          # 0: terrain height byte / 255 (world z = 32 * v - 16)
    "pathable",        # 1: pathable share of cell (refreshed every step)
    "placement",       # 2: buildable share of cell (start-of-game grid)
    "playable",        # 3: share of cell inside the playable area
    "visibility",      # 4: mean of 0=hidden, 0.5=fogged, 1=visible
    "creep",           # 5: creep share of cell
    "power",           # 6: protoss psionic-matrix coverage (from sources)
    "rel_self",        # 7: binary presence, own units
    "rel_ally",        # 8: binary presence, allied units
    "rel_neutral",     # 9: binary presence, neutral units/resources
    "rel_enemy",       # 10: binary presence, enemy units
    "density_self",    # 11: log count of own+allied units
    "density_enemy",   # 12: log count of enemy units
    "hp_self",         # 13: log hp+shield mass of own+allied units
    "hp_enemy",        # 14: log hp+shield mass of enemy units
    "selected",        # 15: selected-units density
    "unit_buffs",      # 16: density of units carrying buffs
    "spawn",           # 17: own start-location marker (fixed per game)
    "effects",         # 18: log density of effect zones that can hit own
                       #     units: storms, nukes, biles, blinding clouds
                       #     from anyone; enemy liberator zones, lurker
                       #     spines, KD8 charges, parasitic bombs.
]
NUM_SPATIAL_CHANNELS = len(SPATIAL_CHANNEL_NAMES)

SCALAR_FEATURE_NAMES = [
    "game_loop",            # 0: state.game_loop / 45000 (~33 min)
    "minerals",             # 1: log1p / log1p(20000)
    "vespene",              # 2: log1p / log1p(20000)
    "supply_used",          # 3: / 200
    "supply_cap",           # 4: / 200
    "supply_left",          # 5: / 200
    "supply_army",          # 6: / 200
    "supply_workers",       # 7: / 200
    "larva",                # 8: / 20 (0 for non-Zerg)
    "workers",              # 9: / 100
    "townhalls",            # 10: / 10
    "gas_buildings",        # 11: / 20
    "idle_workers",         # 12: / 50
    "army_count",           # 13: own army units / 200 (non-worker, costs supply)
    "enemy_count",          # 14: visible enemy units + structures / 200
    "army_hp",              # 15: log hp+shield of those army units / log1p(20000)
    "enemy_hp",             # 16: log hp+shield of those enemies / log1p(20000)
    "race_self_terran",     # 17: one-hot
    "race_self_zerg",       # 18: one-hot
    "race_self_protoss",    # 19: one-hot
    "race_self_random",     # 20: one-hot (random / other)
    "race_enemy_terran",    # 21: one-hot
    "race_enemy_zerg",      # 22: one-hot
    "race_enemy_protoss",   # 23: one-hot
    "race_enemy_random",    # 24: one-hot (random / other)
    "upgrades_count",       # 25: log1p(n) / log1p(64); ids in Observation.upgrades
    "alerts_count",         # 26: log1p(n) / log1p(8)
    "alert_nuke",           # 27: NuclearLaunchDetected this step
    "alert_nydus",          # 28: NydusWormDetected this step
    "alert_building_attacked",  # 29: BuildingUnderAttack this step
    "alert_unit_attacked",  # 30: UnitUnderAttack this step
    "spawn_x",              # 31: start-location x (same frame as EN_X)
    "spawn_y",              # 32: start-location y (same frame as EN_Y)
    "score_total",          # 33: log total value / log1p(20000)
    "killed_units",         # 34: log killed unit value / log1p(10000)
    "killed_structures",    # 35: log killed structure value / log1p(10000)
    "collected_minerals",   # 36: log / log1p(50000)
    "collected_vespene",    # 37: log / log1p(50000)
    "collection_rate_min",  # 38: log / log1p(5000)
    "collection_rate_ves",  # 39: log / log1p(5000)
    "apm",                  # 40: log current apm / log1p(1000)
    "effect_count",         # 41: log1p(n "effects" plane zones) / log1p(8)
    "lost_value",           # 42: log lost minerals+vespene / log1p(50000)
    "spent_value",          # 43: log spent minerals+vespene / log1p(50000)
]
SCALAR_DIM = len(SCALAR_FEATURE_NAMES)
# sc2api.proto Alert values behind the alert_* flags.
_ALERT_NUKE = 1  # NuclearLaunchDetected
_ALERT_NYDUS = 2  # NydusWormDetected
_ALERT_BUILDING_ATTACKED = 6  # BuildingUnderAttack
_ALERT_UNIT_ATTACKED = 19  # UnitUnderAttack

# Normalisation scales (documented once, used everywhere).
cdef double SCALE_MINERALS = 20000.0
cdef double SCALE_HP_MASS = 20000.0
cdef double SCALE_GAME_LOOP = 45000.0
cdef double SCALE_GAME_TIME = 1800.0
cdef double SCALE_SUPPLY = 200.0
cdef double SCALE_DENSITY = 32.0
cdef double SCALE_CELL_HP = 4000.0
cdef double SCALE_WEAPON_CD = 50.0
cdef double SCALE_SPEED = 8.0
cdef double SCALE_RESOURCE_CONTENTS = 2500.0
cdef double SCALE_BUFF_DURATION = 60.0
cdef double SCALE_CARGO = 8.0
cdef double SCALE_SPAWN_RADIUS = 4.0
cdef double SCALE_DETECT = 16.0
cdef double SCALE_ORDER_LENGTH = 8.0
cdef double SCALE_KILLED = 10000.0
cdef double SCALE_VALUE_WIDE = 50000.0
cdef double TWO_PI = 6.283185307179586
# log1p of the spatial scales: denominators of the log-normalised planes.
cdef double LOG_DENSITY = log1p(SCALE_DENSITY)
cdef double LOG_CELL_HP = log1p(SCALE_CELL_HP)


# -----------------------------------------------------------------------------
# Numeric helpers (nogil, branch-light).
# -----------------------------------------------------------------------------


cdef inline double _clip01_c(double v) noexcept nogil:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


cdef inline double _safe_ratio_c(double num, double den) noexcept nogil:
    if den <= 1e-6:
        return 0.0
    return _clip01_c(num / den)


cdef inline double _log_norm_c(double value, double scale) noexcept nogil:
    cdef double denom = log(1.0 + scale)
    if value < 0.0:
        value = 0.0
    if denom <= 0.0:
        return 0.0
    return _clip01_c(log(1.0 + value) / denom)


cpdef cnp.ndarray _build_mask(int n, int max_n):
    """``1.0`` for the first ``min(n, max_n)`` rows, else ``0.0``."""
    cdef int fill_n = n if n < max_n else max_n
    mask = np.zeros((max_n,), dtype=np.float32)
    if fill_n > 0:
        mask[:fill_n] = 1.0
    return mask


cpdef cnp.ndarray _ensure_hw_grid(
    cnp.ndarray grid, double map_width, double map_height, str name
):
    """Return ``grid`` as ``(H, W)`` with y as rows and x as columns."""
    cdef int h = <int>map_height
    cdef int w = <int>map_width
    cdef cnp.npy_intp g0 = grid.shape[0]
    cdef cnp.npy_intp g1 = grid.shape[1]
    if g0 == h and g1 == w:
        return grid
    if g0 == w and g1 == h:
        return grid.T
    raise ValueError(f"{name} has shape {(g0, g1)}, expected {(h, w)} or {(w, h)}.")


cdef inline object _u8_grid(object pixel_map, double map_width,
                            double map_height, str name):
    """python-sc2 ``PixelMap`` data as an ``(H, W)`` uint8 array (no copy
    for the uint8 grids python-sc2 builds)."""
    return _ensure_hw_grid(
        np.asarray(pixel_map.data_numpy, dtype=np.uint8),
        map_width, map_height, name,
    )


ctypedef fused grid_t:
    cnp.uint8_t
    cnp.float32_t


cdef class _Frame:
    """Per-size resampling frame, built once by ``Features._frame``.

    ``scale`` is grid cells per world unit, the same on both axes. Each axis
    has banded area weights: target cell ``t`` reads ``cnt[t]`` crop cells
    from ``start[t]`` with weights ``w[t, k]``. ``static3`` holds the
    resampled height, placement and playable planes; ``tmp`` is scratch.
    """
    cdef readonly double scale
    cdef cnp.int32_t[::1] ys, yc, xs, xc
    cdef cnp.float32_t[:, ::1] yw, xw, tmp
    cdef cnp.float32_t[:, :, ::1] static3


cdef tuple _band_weights(int n_src, double scale, int n_dst):
    """Banded area weights for one axis: ``(start, cnt, w)``.

    Target cell ``t`` spans source ``[t / scale, (t + 1) / scale)``;
    ``w[t, k]`` is the share of that span covered by source cell
    ``start[t] + k``. Shares sum to 1 inside the source and fall to 0 past
    it, which is the zero padding.
    """
    cdef int K = <int>ceil(1.0 / scale) + 1
    start = np.zeros(n_dst, dtype=np.int32)
    cnt = np.zeros(n_dst, dtype=np.int32)
    w = np.zeros((n_dst, K), dtype=np.float32)
    cdef cnp.int32_t[::1] st = start
    cdef cnp.int32_t[::1] ct = cnt
    cdef cnp.float32_t[:, ::1] wv = w
    cdef int t, i, k
    cdef double lo, hi, a, b
    for t in range(n_dst):
        lo = t / scale
        hi = (t + 1) / scale
        i = <int>floor(lo)
        if i >= n_src:
            continue  # pure padding
        st[t] = i
        k = 0
        while k < K and i + k < n_src and i + k < hi:
            a = lo if lo > i + k else i + k
            b = hi if hi < i + k + 1 else i + k + 1
            wv[t, k] = <float>((b - a) * scale)
            k += 1
        ct[t] = k
    return start, cnt, w


cdef void _area_resample(
    const grid_t[:, :] src,
    int y0,
    int x0,
    float mul,
    const cnp.int32_t[::1] ys,
    const cnp.int32_t[::1] yc,
    const cnp.float32_t[:, ::1] yw,
    const cnp.int32_t[::1] xs,
    const cnp.int32_t[::1] xc,
    const cnp.float32_t[:, ::1] xw,
    cnp.float32_t[:, ::1] tmp,
    cnp.float32_t[:, ::1] out,
) noexcept nogil:
    """Area-average the crop of ``src`` at ``(y0, x0)`` into ``out``.

    Each source value is scaled by ``mul`` and clipped to ``[0, 1]`` first;
    the result stays in ``[0, 1]`` (re-clipped against float rounding) and
    is zero past the crop, so it needs no further masking. Averaging (not
    nearest) keeps thin features such as one-cell walls as partial values.
    Separable: columns into ``tmp``, then rows into ``out``.
    """
    cdef Py_ssize_t ph = tmp.shape[0]
    cdef Py_ssize_t th = out.shape[0]
    cdef Py_ssize_t tw = out.shape[1]
    cdef Py_ssize_t r, t, k, c, i, n
    cdef float acc, v, wk
    for r in range(ph):
        for t in range(tw):
            acc = 0.0
            i = x0 + xs[t]
            n = xc[t]
            for k in range(n):
                v = src[y0 + r, i + k] * mul
                if v > 1.0:
                    v = 1.0
                elif v < 0.0:
                    v = 0.0
                acc = acc + xw[t, k] * v
            tmp[r, t] = acc
    for t in range(th):
        for c in range(tw):
            out[t, c] = 0.0
        i = ys[t]
        n = yc[t]
        for k in range(n):
            wk = yw[t, k]
            for c in range(tw):
                out[t, c] += wk * tmp[i + k, c]
        for c in range(tw):
            if out[t, c] > 1.0:
                out[t, c] = 1.0


cdef inline float _lognorm_cell(float v, double denom) noexcept nogil:
    """``log1p(v) / denom`` clipped to ``[0, 1]``; zero stays zero."""
    if v <= 0.0:
        return 0.0
    v = <float>(log1p(v) / denom)
    return 1.0 if v > 1.0 else v


cdef void _lognorm_plane(cnp.float32_t[:, ::1] plane, double denom) noexcept nogil:
    """Log-normalise every non-zero cell of ``plane`` in place."""
    cdef Py_ssize_t y, x
    for y in range(plane.shape[0]):
        for x in range(plane.shape[1]):
            if plane[y, x] != 0.0:
                plane[y, x] = _lognorm_cell(plane[y, x], denom)


cdef inline int _grid_index(float p, int n) noexcept nogil:
    """Cell ``int(p * n)`` of a normalised coordinate, clamped to the grid."""
    cdef int g = <int>(p * n)
    if g < 0:
        return 0
    if g >= n:
        return n - 1
    return g


cdef void _splat_disc(
    cnp.float32_t[:, :] plane,
    const cnp.float32_t[:, :] playable,
    double cx,
    double cy,
    double radius,
) noexcept nogil:
    """Stamp a filled binary disc centred on ``(cx, cy)`` (grid cells),
    skipping cells outside the playable area."""
    # Keep the containing cell at small grid sizes: its centre is at most
    # sqrt(0.5) cells from any point inside it.
    if radius < 0.71:
        radius = 0.71
    cdef int h = plane.shape[0]
    cdef int w = plane.shape[1]
    cdef int x0 = <int>(cx - radius)
    cdef int x1 = <int>(cx + radius + 1.0)
    cdef int y0 = <int>(cy - radius)
    cdef int y1 = <int>(cy + radius + 1.0)
    cdef int x, y
    cdef double dx, dy
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x1 > w:
        x1 = w
    if y1 > h:
        y1 = h
    for y in range(y0, y1):
        dy = (y + 0.5) - cy
        for x in range(x0, x1):
            dx = (x + 0.5) - cx
            if dx * dx + dy * dy <= radius * radius and playable[y, x] > 0.0:
                plane[y, x] = 1.0


cdef void _stamp_add_disc(
    cnp.float32_t[:, :] plane,
    const cnp.float32_t[:, :] playable,
    double cx,
    double cy,
    double radius,
) noexcept nogil:
    """Additively stamp a filled disc (overlaps accumulate), skipping cells
    outside the playable area."""
    cdef int h = plane.shape[0]
    cdef int w = plane.shape[1]
    cdef int x0 = <int>(cx - radius)
    cdef int x1 = <int>(cx + radius + 1.0)
    cdef int y0 = <int>(cy - radius)
    cdef int y1 = <int>(cy + radius + 1.0)
    cdef int x, y
    cdef double dx, dy
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x1 > w:
        x1 = w
    if y1 > h:
        y1 = h
    for y in range(y0, y1):
        dy = (y + 0.5) - cy
        for x in range(x0, x1):
            dx = (x + 0.5) - cx
            if dx * dx + dy * dy <= radius * radius and playable[y, x] > 0.0:
                plane[y, x] += 1.0


cdef void _accumulate_unit_planes(
    cnp.float32_t[:, :, :] planes,
    const cnp.float32_t[:, :] playable,
    cnp.uint8_t[:, ::1] done,
    const cnp.float32_t[:, :] pos,
    const cnp.float32_t[:, :] aux,
    double count_denom,
    double hp_denom,
) noexcept nogil:
    """Sum entity mass onto the unit channels, then log-normalise them.

    ``planes`` are the ten unit channels in ``SPATIAL_CHANNEL_NAMES`` order
    (rel_self, rel_ally, rel_neutral, rel_enemy, density_self,
    density_enemy, hp_self, hp_enemy, selected, unit_buffs). Every row is a
    unit: ``pos`` holds grid-normalised x, y and ``aux`` rows start with
    ``[hp_raw, alliance, selected, has_buff]``; ``done`` is a zeroed
    scratch grid.

    These planes are PySC2-style map inputs (counts, hp mass, presence) —
    not the learned scatter connection, which splats transformer embeddings
    model-side (see the private note ``notes/scatter_connection.md``).
    Counts and hp are *summed* per cell, then each touched cell is
    log-normalised once, so the cost scales with the unit count rather
    than the grid size. Cells outside the playable area stay zero.
    """
    cdef int n = pos.shape[0]
    cdef int h = planes.shape[1]
    cdef int w = planes.shape[2]
    cdef int i, gx, gy, a
    cdef float hp
    for i in range(n):
        gx = _grid_index(pos[i, 0], w)
        gy = _grid_index(pos[i, 1], h)
        if playable[gy, gx] <= 0.0:
            continue
        hp = aux[i, 0]
        a = <int>aux[i, 1]  # EC_ALLIANCE: 1 self, 2 ally, 3 neutral, 4 enemy
        if a == 1:
            planes[0, gy, gx] = 1.0  # rel_self
            planes[4, gy, gx] += 1.0  # density_self
            planes[6, gy, gx] += hp  # hp_self
        elif a == 2:
            planes[1, gy, gx] = 1.0  # rel_ally
            planes[4, gy, gx] += 1.0
            planes[6, gy, gx] += hp
        elif a == 3:
            planes[2, gy, gx] = 1.0  # rel_neutral
        else:
            planes[3, gy, gx] = 1.0  # rel_enemy
            planes[5, gy, gx] += 1.0  # density_enemy
            planes[7, gy, gx] += hp  # hp_enemy
        if aux[i, 2] > 0.5:
            planes[8, gy, gx] += 1.0  # selected
        if aux[i, 3] > 0.5:
            planes[9, gy, gx] += 1.0  # unit_buffs
    for i in range(n):
        gx = _grid_index(pos[i, 0], w)
        gy = _grid_index(pos[i, 1], h)
        if playable[gy, gx] <= 0.0 or done[gy, gx]:
            continue
        done[gy, gx] = 1
        planes[4, gy, gx] = _lognorm_cell(planes[4, gy, gx], count_denom)
        planes[5, gy, gx] = _lognorm_cell(planes[5, gy, gx], count_denom)
        planes[6, gy, gx] = _lognorm_cell(planes[6, gy, gx], hp_denom)
        planes[7, gy, gx] = _lognorm_cell(planes[7, gy, gx], hp_denom)
        planes[8, gy, gx] = _lognorm_cell(planes[8, gy, gx], count_denom)
        planes[9, gy, gx] = _lognorm_cell(planes[9, gy, gx], count_denom)


cdef inline int _alliance_cat(int alliance) noexcept nogil:
    # EC_ALLIANCE: raw 1=self, 2=ally, 3=neutral, 4=enemy; 0 = unknown, so
    # padding rows (all 0) never look like own units.
    return alliance if 1 <= alliance <= 4 else 0


cdef inline int _priority(int alliance) noexcept nogil:
    # Entity slot order: self, ally, enemy, neutral, unknown.
    if alliance == 1:
        return 0
    if alliance == 2:
        return 1
    if alliance == 4:
        return 2
    if alliance == 3:
        return 3
    return 4


cdef inline int _clamp_owner(int owner) noexcept nogil:
    # proto.owner capped to 0-15 (EC_OWNER).
    return 0 if owner < 0 else (15 if owner > 15 else owner)


_FIRST_TWO = itemgetter(0, 1)
cdef set _WORKER_TYPES = {
    UnitTypeId.SCV.value, UnitTypeId.PROBE.value, UnitTypeId.DRONE.value,
    UnitTypeId.DRONEBURROWED.value,
}


cdef int _effect_type_idx(object ident):
    """EC_TYPE of an effect row: ``ident`` is an ``EffectId``, or the name
    of a python-sc2 fake effect."""
    if isinstance(ident, str):
        return _FAKE_EFFECT_TYPE.get(ident, NUM_UNIT_TYPES)
    cdef int v = getattr(ident, "value", 0)
    if 0 < v < NUM_EFFECT_TYPES:
        return NUM_UNIT_TYPES + v
    return NUM_UNIT_TYPES


# Effects drawn on the effects plane: zones that can damage (or, for
# blinding cloud, disable) the observing player's units. Friendly-fire
# zones count whoever cast them; enemy-only zones count only when the enemy
# cast them (DI-Star likewise skips its own liberator zones / lurker
# spines). Scanner sweep, guardian shield, force field and time warp are not
# danger and stay off the plane; every effect is an entity row regardless.
# KD8 / parasitic bomb are python-sc2 fake effects.
_FRIENDLY_FIRE_EFFECTS = frozenset({
    "PSISTORMPERSISTENT", "NUKEPERSISTENT", "RAVAGERCORROSIVEBILECP",
    "BLINDINGCLOUDCP",
})
_ENEMY_ONLY_EFFECTS = frozenset({
    "LIBERATORTARGETMORPHDELAYPERSISTENT", "LIBERATORTARGETMORPHPERSISTENT",
    "LURKERMP", "KD8CHARGE", "PARASITICBOMB",
})


cdef bint _is_danger_effect(object eff):
    """True when ``eff`` (python-sc2 ``EffectData``) can hit own units."""
    try:
        ident = eff.id
    except Exception:
        return False
    name = getattr(ident, "name", ident)  # EffectId enum, or str for fakes
    if name in _FRIENDLY_FIRE_EFFECTS:
        return True
    return name in _ENEMY_ONLY_EFFECTS and bool(getattr(eff, "is_enemy", False))


cdef inline int _race_slot(object race):
    # Terran=1, Zerg=2, Protoss=3 -> slots 0..2, anything else -> 3.
    cdef int v
    try:
        v = int(race.value)
    except Exception:
        return 3
    if v == 1:
        return 0
    if v == 2:
        return 1
    if v == 3:
        return 2
    return 3


# Initial resource contents per unit type (raw SC2 ids). AlphaStar keeps an
# equivalent INITIAL_RESOURCE_CONTENTS table to encode *mined* resources.
# Defaults: 1800 minerals / 2250 vespene; only the small-field variants
# below differ. Values from UnitTypeId: MINERALFIELD750 family = 750,
# MINERALFIELD450 = 450, MINERALFIELDOPAQUE900 = 900.
cdef set _MINERAL_750_TYPES = {147, 483, 666, 797, 885, 887}
cdef set _MINERAL_450_TYPES = {1996}
cdef set _MINERAL_900_TYPES = {1998}
cdef double _SCALE_MINERAL_DEFAULT = 1800.0
cdef double _SCALE_VESPENE_DEFAULT = 2250.0


cdef inline double _initial_resource_c(int raw_type, double mineral_c,
                                       double vespene_c):
    # GIL-held on purpose (set membership); _encode_entities holds the GIL.
    if mineral_c > 0.0:
        if raw_type in _MINERAL_750_TYPES:
            return 750.0
        if raw_type in _MINERAL_450_TYPES:
            return 450.0
        if raw_type in _MINERAL_900_TYPES:
            return 900.0
        return _SCALE_MINERAL_DEFAULT
    if vespene_c > 0.0:
        return _SCALE_VESPENE_DEFAULT
    return 0.0


@dataclass(slots=True)
class Observation:
    """Batched (``1 × ...``) full-game observation.

    - ``entity_features``: ``(1, MAX_ENTITIES, ENTITY_NUM_DIM)`` float32
    - ``entity_categorical``: ``(1, MAX_ENTITIES, ENTITY_CAT_DIM)`` int64
    - ``entity_mask``: ``(1, MAX_ENTITIES)`` float32
    - ``entity_positions``: ``(1, MAX_ENTITIES, 2)`` float32, normalised to
      the spatial grid: a unit sits in cell ``int(p * size)`` per axis, also
      at any integer downsample of the grid. Model-side scatter input: zero
      the embeddings with ``entity_mask`` *before* scattering (padding rows
      sit at cell ``(0, 0)``).
    - ``spatial``: ``(1, NUM_SPATIAL_CHANNELS, H, W)`` float32, 128x128 by
      default
    - ``scalar``: ``(1, SCALAR_DIM)`` float32, see ``SCALAR_FEATURE_NAMES``
    - ``upgrades``: ``(1, NUM_UPGRADES)`` float32 multi-hot of researched
      upgrades, indexed by ``UPGRADE_DICT``
    - ``unit_tags``: game tag per unit row (cargo rows included); effect
      rows follow (rows ``len(unit_tags)`` up to the mask count)
    """

    entity_features: np.ndarray
    entity_categorical: np.ndarray
    entity_mask: np.ndarray
    entity_positions: np.ndarray
    spatial: np.ndarray
    scalar: np.ndarray
    upgrades: np.ndarray
    unit_tags: List[int]


class Features:
    """AlphaStar / DI-Star style feature encoder over ``python-sc2`` state.

    Construct once per game (caches static terrain), then call
    :meth:`build_observation` each step.
    """

    def __init__(self, ai) -> None:
        self.ai = ai
        self.entity_num_dim = ENTITY_NUM_DIM
        self.entity_cat_dim = ENTITY_CAT_DIM
        self.scalar_dim = SCALAR_DIM

        self.map_width: float = float(self.ai.game_info.map_size[0])
        self.map_height: float = float(self.ai.game_info.map_size[1])

        # Absolute height, raw byte / 255 as in AlphaStar: the same value
        # means the same height on every map, and world z = 32 * v - 16,
        # which EN_POS_Z mirrors.
        self.height_np = (
            _u8_grid(self.ai.game_info.terrain_height, self.map_width,
                     self.map_height, "terrain_height").astype(np.float32)
            / np.float32(255.0)
        )

        self.placement_np = np.asarray(
            _ensure_hw_grid(
                np.asarray(self.ai.game_info.placement_grid.data_numpy,
                           dtype=np.float32),
                self.map_width, self.map_height, "placement_grid",
            ),
            dtype=np.float32,
        )
        self.placement_np = np.clip(self.placement_np, 0.0, 1.0)
        # Playable rectangle in map cells. Entity x/y and the spatial stack
        # are both expressed in this frame; x/y are divided by its longer
        # side so both axes share one scale.
        self._x0, self._y0, self._pw, self._ph = self._playable_rect()
        self._extent = float(max(self._pw, self._ph))
        # Per-game caches: per-type statics, order ability index,
        # resampling frame per target size, and the fixed start.
        self._type_cache = {}  # raw type -> _type_statics tuple
        self._ability_cache = {}  # raw ability id -> ABILITY_DICT index
        self._frame_cache = {}
        self._spawn: tuple[float, float] = self._spawn_xy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_observation(
        self, target_spatial_size: tuple[int, int] | None = None
    ) -> Observation:
        """Encode entities, spatial stack and scalar vector in one call."""
        if target_spatial_size is None:
            target_spatial_size = TARGET_SPATIAL_SIZE
        cdef int th = target_spatial_size[0]
        cdef int tw = target_spatial_size[1]
        cdef double k
        # Raw protos, not ai.all_units: frameworks rewrite that list (ares
        # adds remembered enemies, drops spent creep tumors).
        protos = self._raw_units()
        ent, ent_cat, pos, mask, tags, aux = self._encode_entities(
            units=protos,
            max_units=MAX_ENTITIES,
            return_tags=True,
            effects=getattr(getattr(self.ai, "state", None), "effects", None),
        )
        # Entity x/y are size-independent; rescale them to this grid so a
        # unit sits in cell int(p * size) on each axis. Square grids are
        # exactly the identity, so skip the copy.
        if th != tw:
            k = self._extent * (<_Frame>self._frame(th, tw)).scale
            pos = pos * np.array([k / tw, k / th], dtype=np.float32)
        spatial, n_effects = self._encode_spatial(
            entity_aux=aux,
            target_spatial_size=target_spatial_size,
        )
        scalar = self._encode_scalar(n_effects=float(n_effects), protos=protos)
        return Observation(
            entity_features=np.expand_dims(ent, axis=0),
            entity_categorical=np.expand_dims(ent_cat, axis=0),
            entity_mask=np.expand_dims(mask, axis=0),
            entity_positions=np.expand_dims(pos, axis=0),
            spatial=np.expand_dims(spatial, axis=0),
            scalar=np.expand_dims(scalar, axis=0),
            upgrades=np.expand_dims(self._encode_upgrades(), axis=0),
            unit_tags=tags,
        )

    # ------------------------------------------------------------------
    # Entities
    # ------------------------------------------------------------------

    def _raw_units(self):
        """This step's unit protos from ``state.observation_raw``, as
        python-sc2 lists them in ``all_units`` but without placeholders.
        Blips and fake effects (in ``state.effects``) are skipped too."""
        cdef list out = []
        for p in self.ai.state.observation_raw.units:
            if (p.is_blip or p.display_type == _DISPLAY_PLACEHOLDER
                    or p.unit_type in _FAKE_EFFECT_UNITS):
                continue
            out.append(p)
        return out

    def _encode_entities(
        self,
        units: Units,
        max_units: int,
        return_tags: bool = False,
        effects=None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[List[int]], np.ndarray]:
        """Encode the visible entity set.

        Returns ``(features, categorical, positions, mask, tags, aux)``.
        Rows: units, then units loaded in transports (``EC_IN_CARGO = 1``,
        at the transport's position), then one row per effect position.
        ``tags[i]`` is the tag of unit / cargo row ``i``. Slots go to own and
        allied units, then cargo, then effects, then enemy, then neutral
        units.
        ``aux`` is a ``(len(units), 6)`` float32 helper of ``[hp_raw,
        alliance, selected, has_buff, x, y]`` for *every* unit in entity
        order (not capped at ``max_units``), so the spatial unit planes see
        units that did not fit the entity list. ``x, y`` match
        ``EN_X, EN_Y``.
        """
        # x/y frame: playable-area origin, divided by its longer side.
        cdef double x0 = self._x0
        cdef double y0 = self._y0
        cdef double extent = self._extent

        # Effect rows, as AlphaStar's add_effects_to_units: one per effect
        # position. z is the terrain height there (effects carry no z).
        # Sorted because state.effects is a set of objects (unstable order).
        cdef list eff_rows = []
        cdef const cnp.float32_t[:, :] hgt = self.height_np
        cdef int hh = hgt.shape[0]
        cdef int hw = hgt.shape[1]
        cdef int etype, ealliance, eowner, gx, gy
        cdef double er, wx, wy
        for eff in effects or ():
            try:
                etype = _effect_type_idx(eff.id)
                alli = eff.alliance
                ealliance = _alliance_cat(getattr(alli, "value", alli))
                er = float(eff.radius)
                points = eff.positions
            except Exception:
                continue
            try:
                eowner = _clamp_owner(int(eff.owner))
            except Exception:
                eowner = 0
            for pt in points:
                wx = pt.x
                wy = pt.y
                gx = min(max(<int>wx, 0), hw - 1)
                gy = min(max(<int>wy, 0), hh - 1)
                eff_rows.append((
                    etype, ealliance, eowner,
                    _clip01_c((wx - x0) / extent),
                    _clip01_c((wy - y0) / extent),
                    er, hgt[gy, gx],
                ))
        eff_rows.sort()

        # One priming pass over the protos: tag -> type index (order /
        # addon / engaged targets), per-type statics memoized across steps,
        # sort keys and loaded passengers. Everything after reads protos
        # only: python-sc2 properties (orders, alliance, ...) rebuild
        # objects on every new Unit, i.e. every step.
        cdef dict tag_to_type = {}
        cdef dict type_cache = self._type_cache
        cdef list protos = []
        cdef list keyed = []
        cdef list cargo = []
        cdef object u, proto, st, passengers, passenger
        cdef int raw_type
        cdef int idx = 0
        for u in units:
            # Exact type check: isinstance(proto, Unit) costs ~0.3 us, as
            # protobuf's slow __class__ lookup runs when the check fails.
            proto = u if type(u) is _RawUnit else u._proto
            raw_type = proto.unit_type
            st = type_cache.get(raw_type)
            if st is None:
                st = self._type_statics(proto)
            tag = proto.tag
            tag_to_type[tag] = st[2]
            protos.append(proto)
            # Deterministic priority order so truncation is stable: own,
            # ally, enemy, then neutral; buildings after units; then tag.
            keyed.append((_priority(proto.alliance), st[1], tag, idx))
            passengers = proto.passengers
            if passengers:
                for passenger in passengers:
                    cargo.append((passenger.tag, idx, passenger, proto))
            idx += 1
        keyed.sort()
        cargo.sort(key=_FIRST_TWO)
        cdef list ordered = [protos[k[3]] for k in keyed]

        cdef int n_total = len(ordered)
        # Slots: own + allied units (sorted first), cargo, effects, then
        # the rest of `ordered`. Rows: units [0, n), cargo, effects.
        cdef int n_friendly = 0
        cdef int n_cargo = len(cargo)
        cdef int n_eff = len(eff_rows)
        if n_cargo or n_eff:
            while (n_friendly < n_total and n_friendly < max_units
                   and keyed[n_friendly][0] < 2):
                n_friendly += 1
            n_cargo = min(n_cargo, max_units - n_friendly)
            n_eff = min(n_eff, max_units - n_friendly - n_cargo)
        cdef int n = min(n_total, max_units - n_cargo - n_eff)

        cdef cnp.ndarray[cnp.float32_t, ndim=2] feats = np.zeros(
            (max_units, ENTITY_NUM_DIM), dtype=np.float32
        )
        cdef cnp.ndarray[cnp.int64_t, ndim=2] cats = np.zeros(
            (max_units, ENTITY_CAT_DIM), dtype=np.int64
        )
        cdef cnp.ndarray[cnp.float32_t, ndim=2] pos = np.zeros(
            (max_units, 2), dtype=np.float32
        )
        cdef cnp.ndarray[cnp.float32_t, ndim=2] aux = np.zeros(
            (n_total, 6), dtype=np.float32
        )
        mask = _build_mask(n + n_cargo + n_eff, max_units)
        cdef list tags = [] if return_tags else None

        cdef dict ability_cache = self._ability_cache
        cdef int i, r
        cdef object p, orders, first, buff_ids, ab
        cdef double x, y, pos_z
        cdef int n_buffs, buff0, buff1, order_ability, order_unit_type
        cdef double order_x, order_y, order_progress, remain
        cdef double dur0, buff_frac, facing
        cdef int alliance, order_length, addon_type, engaged_type
        cdef double mineral_c, vespene_c, initial_res, mined

        for i in range(n):
            proto = ordered[i]
            p = proto.pos
            x = p.x
            y = p.y
            pos_z = p.z
            raw_type = proto.unit_type
            st = type_cache[raw_type]
            alliance = _alliance_cat(proto.alliance)

            # -- orders: queue length + first order (ability + target) --------
            # AlphaStar keeps 4x order_id + progress; we keep the first
            # ability/target plus queue length and first progress, which
            # distinguishes idle (0) from queued (n) without a 4x blowup.
            order_ability = 0
            order_unit_type = 0
            order_x = 0.0
            order_y = 0.0
            order_progress = 0.0
            orders = proto.orders
            order_length = len(orders)
            if order_length:
                if order_length > 8:
                    order_length = 8
                first = orders[0]
                order_progress = first.progress
                if order_progress != order_progress:  # NaN guard
                    order_progress = 0.0
                ab = ability_cache.get(first.ability_id)
                if ab is None:
                    ab = self._ability_index(first.ability_id)
                order_ability = ab
                if first.HasField("target_world_space_pos"):
                    p = first.target_world_space_pos
                    order_x = (p.x - x0) / extent
                    order_y = (p.y - y0) / extent
                else:
                    order_unit_type = tag_to_type.get(first.target_unit_tag, 0)

            # -- buffs: keep the first two ids (DI-Star keeps two). The raw
            # API has one remain / max duration pair, in game loops, so only
            # slot 0 has a duration: remain / 60 loops (~2.7 s) and the share
            # of it left (remain / max).
            buff_ids = proto.buff_ids
            n_buffs = len(buff_ids)
            buff0 = 0
            buff1 = 0
            dur0 = 0.0
            buff_frac = 0.0
            if n_buffs > 0:
                buff0 = BUFF_DICT.get(buff_ids[0], 0)
                remain = proto.buff_duration_remain
                dur0 = _clip01_c(remain / SCALE_BUFF_DURATION)
                buff_frac = _safe_ratio_c(remain, proto.buff_duration_max)
                if n_buffs > 1:
                    buff1 = BUFF_DICT.get(buff_ids[1], 0)

            addon_type = 0
            tag = proto.add_on_tag
            if tag:
                addon_type = tag_to_type.get(tag, 1)
            engaged_type = 0
            engaged = proto.engaged_target_tag
            if engaged:
                engaged_type = tag_to_type.get(engaged, 0)

            # -- mined resources: initial contents minus what is left ---------
            mineral_c = proto.mineral_contents
            vespene_c = proto.vespene_contents
            initial_res = _initial_resource_c(raw_type, mineral_c, vespene_c)
            mined = 0.0
            if initial_res > 0.0:
                mined = initial_res - (mineral_c + vespene_c)
                if mined < 0.0:
                    mined = 0.0

            # Facing as a sin/cos pair (no wrap discontinuity).
            facing = proto.facing % TWO_PI
            # Clipped: units at the map edge can otherwise exceed 1.0.
            feats[i, EN_X] = _clip01_c((x - x0) / extent)
            feats[i, EN_Y] = _clip01_c((y - y0) / extent)
            feats[i, EN_FACING_SIN] = _clip01_c(sin(facing) * 0.5 + 0.5)
            feats[i, EN_FACING_COS] = _clip01_c(cos(facing) * 0.5 + 0.5)
            feats[i, EN_HP] = _safe_ratio_c(proto.health, proto.health_max)
            feats[i, EN_SHIELD] = _safe_ratio_c(proto.shield, proto.shield_max)
            feats[i, EN_ENERGY] = _safe_ratio_c(proto.energy, proto.energy_max)
            feats[i, EN_RADIUS] = _log_norm_c(proto.radius, 4.0)
            feats[i, EN_CARGO_TAKEN] = _clip01_c(
                proto.cargo_space_taken / SCALE_CARGO)
            feats[i, EN_CARGO_MAX] = _clip01_c(
                proto.cargo_space_max / SCALE_CARGO)
            feats[i, EN_BUILD_PROGRESS] = _clip01_c(proto.build_progress)
            feats[i, EN_WEAPON_CD] = _clip01_c(
                proto.weapon_cooldown / SCALE_WEAPON_CD)
            feats[i, EN_SPEED] = _log_norm_c(st[0], SCALE_SPEED)
            feats[i, EN_MINERALS] = _log_norm_c(mineral_c, SCALE_RESOURCE_CONTENTS)
            feats[i, EN_VESPENE] = _log_norm_c(vespene_c, SCALE_RESOURCE_CONTENTS)
            feats[i, EN_HARVESTERS] = _safe_ratio_c(
                proto.assigned_harvesters, proto.ideal_harvesters)
            feats[i, EN_BUFF_DUR0] = dur0
            feats[i, EN_BUFF_FRAC] = buff_frac
            feats[i, EN_ORDER_X] = _clip01_c(order_x)
            feats[i, EN_ORDER_Y] = _clip01_c(order_y)
            feats[i, EN_ENGAGED] = 1.0 if engaged else 0.0
            feats[i, EN_ORDER_PROGRESS] = _clip01_c(order_progress)
            feats[i, EN_MINED] = _log_norm_c(mined, SCALE_RESOURCE_CONTENTS)
            feats[i, EN_DETECT] = _log_norm_c(proto.detect_range, SCALE_DETECT)
            feats[i, EN_POS_Z] = _clip01_c((pos_z + 16.0) / 32.0)

            cats[i, EC_TYPE] = st[2]
            cats[i, EC_ALLIANCE] = alliance
            cats[i, EC_DISPLAY] = proto.display_type
            cats[i, EC_CLOAK] = proto.cloak
            cats[i, EC_ORDER_ABILITY] = order_ability
            cats[i, EC_ORDER_TARGET_UNIT] = order_unit_type
            cats[i, EC_BUFF0] = buff0
            cats[i, EC_BUFF1] = buff1
            cats[i, EC_FLYING] = proto.is_flying
            cats[i, EC_BURROWED] = proto.is_burrowed
            cats[i, EC_HALLUC] = proto.is_hallucination
            cats[i, EC_ACTIVE] = proto.is_active
            cats[i, EC_POWERED] = proto.is_powered
            cats[i, EC_SELECTED] = proto.is_selected
            cats[i, EC_ATK_UP] = proto.attack_upgrade_level
            cats[i, EC_ARMOR_UP] = proto.armor_upgrade_level
            cats[i, EC_SHIELD_UP] = proto.shield_upgrade_level
            cats[i, EC_ORDER_LENGTH] = order_length
            # is_on_screen + is_blip feed AlphaStar's SELECTABLE /
            # TARGETABLE_WITH_CAMERA masks.
            cats[i, EC_ON_SCREEN] = proto.is_on_screen
            cats[i, EC_BLIP] = proto.is_blip
            cats[i, EC_ADDON] = addon_type
            cats[i, EC_ENGAGED_TYPE] = engaged_type
            cats[i, EC_OWNER] = _clamp_owner(proto.owner)

            pos[i, 0] = feats[i, EN_X]
            pos[i, 1] = feats[i, EN_Y]
            aux[i, 0] = proto.health + proto.shield
            aux[i, 1] = alliance
            aux[i, 2] = cats[i, EC_SELECTED]
            aux[i, 3] = 1.0 if n_buffs > 0 else 0.0
            aux[i, 4] = feats[i, EN_X]
            aux[i, 5] = feats[i, EN_Y]

            if return_tags:
                tags.append(proto.tag)

        # Units past the entity cap: only what the spatial planes need.
        for i in range(n, n_total):
            proto = ordered[i]
            aux[i, 0] = proto.health + proto.shield
            aux[i, 1] = _alliance_cat(proto.alliance)
            aux[i, 2] = 1.0 if proto.is_selected else 0.0
            aux[i, 3] = 1.0 if len(proto.buff_ids) > 0 else 0.0
            aux[i, 4] = _clip01_c((proto.pos.x - x0) / extent)
            aux[i, 5] = _clip01_c((proto.pos.y - y0) / extent)

        # Cargo rows (AlphaStar's add_cargo_to_units): a loaded unit is not
        # in the raw unit list, only in its transport's passengers. It sits
        # at the transport, with its own type and hp / shield / energy.
        for i in range(n_cargo):
            r = n + i
            passenger = cargo[i][2]
            proto = cargo[i][3]
            p = proto.pos
            feats[r, EN_X] = _clip01_c((p.x - x0) / extent)
            feats[r, EN_Y] = _clip01_c((p.y - y0) / extent)
            feats[r, EN_HP] = _safe_ratio_c(passenger.health, passenger.health_max)
            feats[r, EN_SHIELD] = _safe_ratio_c(
                passenger.shield, passenger.shield_max)
            feats[r, EN_ENERGY] = _safe_ratio_c(
                passenger.energy, passenger.energy_max)
            feats[r, EN_POS_Z] = _clip01_c((p.z + 16.0) / 32.0)
            cats[r, EC_TYPE] = UNIT_TYPE_DICT.get(passenger.unit_type, 0)
            cats[r, EC_ALLIANCE] = _alliance_cat(proto.alliance)
            cats[r, EC_IN_CARGO] = 1
            cats[r, EC_OWNER] = _clamp_owner(proto.owner)
            pos[r, 0] = feats[r, EN_X]
            pos[r, 1] = feats[r, EN_Y]
            if return_tags:
                tags.append(passenger.tag)

        # Effect rows after the units: type, alliance, owner, x/y, radius
        # (same scale as units) and z; everything else stays 0.
        cdef double ex, ey, ez
        for i in range(n_eff):
            r = n + n_cargo + i
            etype, ealliance, eowner, ex, ey, er, ez = eff_rows[i]
            feats[r, EN_X] = ex
            feats[r, EN_Y] = ey
            feats[r, EN_RADIUS] = _log_norm_c(er, 4.0)
            feats[r, EN_POS_Z] = ez
            cats[r, EC_TYPE] = etype
            cats[r, EC_ALLIANCE] = ealliance
            cats[r, EC_OWNER] = eowner
            pos[r, 0] = ex
            pos[r, 1] = ey

        return feats, cats, pos, mask, tags, aux

    def _type_statics(self, proto):
        """``(speed, is_structure, type index, is_army)`` for a raw unit
        proto's type, memoized in ``_type_cache`` (game data, fixed per
        game). Army = a non-worker unit type that costs supply."""
        u = Unit(proto, self.ai)
        raw_type = proto.unit_type
        try:
            speed = float(u.movement_speed)
        except Exception:
            speed = 0.0
        try:
            struct = 1 if u.is_structure else 0
        except Exception:
            struct = 0
        try:
            food = float(u._type_data._proto.food_required)
        except Exception:
            food = 0.0
        army = 1 if food > 0.0 and not struct and raw_type not in _WORKER_TYPES else 0
        st = (speed, struct, UNIT_TYPE_DICT.get(raw_type, 0), army)
        self._type_cache[raw_type] = st
        return st

    def _ability_index(self, ability_id):
        """``ABILITY_DICT`` index of an order's ability, after python-sc2's
        generic remap (e.g. HARVEST_GATHER_SCV -> HARVEST_GATHER), cached."""
        rid = ability_id
        try:
            remap = self.ai.game_data.abilities[ability_id]._proto.remaps_to_ability_id
            if remap:
                rid = remap
        except Exception:
            pass
        idx = ABILITY_DICT.get(rid, 0)
        self._ability_cache[ability_id] = idx
        return idx

    # ------------------------------------------------------------------
    # Spatial
    # ------------------------------------------------------------------

    def _playable_rect(self):
        """Playable area as ``(x0, y0, width, height)`` in map cells, clipped
        to the map; the full map when none is reported."""
        h = int(self.map_height)
        w = int(self.map_width)
        area = self.ai.game_info.playable_area
        if (
            hasattr(area, "x")
            and hasattr(area, "y")
            and hasattr(area, "width")
            and hasattr(area, "height")
        ):
            x0 = int(area.x)
            y0 = int(area.y)
            x1 = int(area.x + area.width)
            y1 = int(area.y + area.height)
        elif (
            hasattr(area, "x1")
            and hasattr(area, "y1")
            and hasattr(area, "x2")
            and hasattr(area, "y2")
        ):
            x0 = int(area.x1)
            y0 = int(area.y1)
            x1 = int(area.x2)
            y1 = int(area.y2)
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            return 0, 0, w, h
        return x0, y0, x1 - x0, y1 - y0

    def _frame(self, int th, int tw):
        """``_Frame`` for a ``(th, tw)`` grid, built once per size.

        The playable area fits with one scale on both axes, top-left
        aligned, and the short side is zero-padded. Height, placement and
        playable never change mid-game, so they are resampled here once.
        """
        cdef _Frame fr = self._frame_cache.get((th, tw))
        cdef int x0 = self._x0
        cdef int y0 = self._y0
        cdef int pw = self._pw
        cdef int ph = self._ph
        cdef int i, oy, ox
        cdef const cnp.float32_t[:, :] src
        if fr is not None:
            return fr
        if th < 1 or tw < 1:
            raise ValueError(
                f"target_spatial_size must be positive, got {(th, tw)}"
            )
        fr = _Frame()
        fr.scale = min(tw / <double>pw, th / <double>ph)
        fr.ys, fr.yc, fr.yw = _band_weights(ph, fr.scale, th)
        fr.xs, fr.xc, fr.xw = _band_weights(pw, fr.scale, tw)
        fr.tmp = np.empty((ph, tw), dtype=np.float32)
        fr.static3 = np.empty((3, th, tw), dtype=np.float32)
        for i, (plane, oy, ox) in enumerate((
            (self.height_np, y0, x0),
            (self.placement_np, y0, x0),
            (np.ones((ph, pw), dtype=np.float32), 0, 0),  # playable
        )):
            src = np.asarray(plane, dtype=np.float32)
            _area_resample(src, oy, ox, 1.0, fr.ys, fr.yc, fr.yw,
                           fr.xs, fr.xc, fr.xw, fr.tmp, fr.static3[i])
        self._frame_cache[(th, tw)] = fr
        return fr

    def _spawn_xy(self) -> tuple[float, float]:
        """Start location in map units. Falls back to map centre."""
        for candidate in (
            getattr(self.ai, "start_location", None),
            getattr(getattr(self.ai, "game_info", None),
                    "player_start_location", None),
        ):
            try:
                if candidate is not None and hasattr(candidate, "x"):
                    return float(candidate.x), float(candidate.y)
            except Exception:
                continue
        try:
            center = self.ai.game_info.map_center
            return float(center.x), float(center.y)
        except Exception:
            return self.map_width / 2.0, self.map_height / 2.0

    def _encode_spatial(self, entity_aux, target_spatial_size=TARGET_SPATIAL_SIZE):
        """Build the ``(C, H, W)`` map stack; see ``SPATIAL_CHANNEL_NAMES``.

        Grids are cropped to the playable area and area-averaged onto the
        target size with one scale for both axes (see ``_frame``); unit and
        disc planes are drawn straight onto the target grid in that frame.
        Unit planes come from ``entity_aux`` (every unit, see
        ``_encode_entities``), so they do not depend on the entity cap; a
        unit sits in the same cell ``entity_positions`` points to.

        Returns ``(stack, n_effects)`` where the count is the number of
        damaging effects drawn onto the effect plane.
        """
        cdef int th = int(target_spatial_size[0])
        cdef int tw = int(target_spatial_size[1])
        cdef int ix0 = self._x0
        cdef int iy0 = self._y0
        cdef double x0 = ix0
        cdef double y0 = iy0
        cdef _Frame fr = self._frame(th, tw)
        cdef double s = fr.scale
        cdef double mw = self.map_width
        cdef double mh = self.map_height
        cdef const cnp.uint8_t[:, :] grid
        # Every plane is written straight into this stack, final values
        # only (channel numbers as in SPATIAL_CHANNEL_NAMES). Drawn planes
        # skip cells outside the playable area (channel 3) as they go.
        stack = np.zeros((NUM_SPATIAL_CHANNELS, th, tw), dtype=np.float32)
        cdef cnp.float32_t[:, :, ::1] st = stack
        cdef cnp.float32_t[:, ::1] playable = st[3]

        # -- dense planes (0-5): height / placement / playable come from the
        # per-size cache; pathable (python-sc2 refreshes it every step),
        # visibility (0/1/2 enum -> x0.5) and creep are resampled from the
        # raw uint8 grids without copies.
        st[0, :, :] = fr.static3[0, :, :]
        st[2, :, :] = fr.static3[1, :, :]
        st[3, :, :] = fr.static3[2, :, :]
        grid = _u8_grid(self.ai.game_info.pathing_grid, mw, mh, "pathing_grid")
        _area_resample(grid, iy0, ix0, 1.0, fr.ys, fr.yc, fr.yw,
                       fr.xs, fr.xc, fr.xw, fr.tmp, st[1])
        try:
            grid = _u8_grid(self.ai.state.visibility, mw, mh, "visibility")
            _area_resample(grid, iy0, ix0, 0.5, fr.ys, fr.yc, fr.yw,
                           fr.xs, fr.xc, fr.xw, fr.tmp, st[4])
        except Exception:
            pass  # plane stays zero
        try:
            grid = _u8_grid(self.ai.state.creep, mw, mh, "creep")
            _area_resample(grid, iy0, ix0, 1.0, fr.ys, fr.yc, fr.yw,
                           fr.xs, fr.xc, fr.xw, fr.tmp, st[5])
        except Exception:
            pass

        # -- power (6): discs at psionic-matrix sources --------------------------
        try:
            sources = list(
                getattr(getattr(self.ai, "state", None),
                        "psionic_matrix", None).sources or []
            )
        except Exception:
            sources = []
        for source in sources:
            pos = source.position
            _splat_disc(st[6], playable, (pos.x - x0) * s, (pos.y - y0) * s,
                        source.radius * s)

        # -- units (7-16): summed mass of every unit, log-normalised per cell ---
        aux = np.asarray(entity_aux, dtype=np.float32)
        grid_pos = aux[:, 4:6]
        if th != tw:
            # Same float32 rescale as build_observation's entity_positions,
            # so plane cells and scatter cells agree exactly.
            k = self._extent * s
            grid_pos = grid_pos * np.array([k / tw, k / th], dtype=np.float32)
        _accumulate_unit_planes(
            st[7:17],
            playable,
            np.zeros((th, tw), dtype=np.uint8),
            grid_pos,
            aux,
            LOG_DENSITY,
            LOG_CELL_HP,
        )

        # -- spawn (17): start location is fixed per game ------------------------
        spawn_x, spawn_y = self._spawn
        _splat_disc(st[17], playable, (spawn_x - x0) * s, (spawn_y - y0) * s,
                    SCALE_SPAWN_RADIUS * s)

        # -- effects (18): damage zones that can hit own units ------------------
        # Radius-aware additive discs; see _is_danger_effect for the filter.
        cdef int n_effects = 0
        cdef double eff_radius, r_t, px, py
        try:
            effects = list(
                getattr(getattr(self.ai, "state", None), "effects", None) or []
            )
        except Exception:
            effects = []
        for eff in effects:
            if not _is_danger_effect(eff):
                continue
            try:
                eff_radius = float(getattr(eff, "radius", 0.0))
            except Exception:
                eff_radius = 0.0
            if eff_radius <= 0.0:
                eff_radius = 1.5  # storm-like default when API omits it
            try:
                eff_positions = list(getattr(eff, "positions", None) or [])
            except Exception:
                eff_positions = []
            if not eff_positions:
                continue
            n_effects += 1
            r_t = eff_radius * s
            if r_t < 1.0:
                r_t = 1.0  # guarantee at least the centre cell
            for p in eff_positions:
                try:
                    px = (float(p.x) - x0) * s
                    py = (float(p.y) - y0) * s
                except Exception:
                    continue
                _stamp_add_disc(st[18], playable, px, py, r_t)
        if n_effects > 0:
            _lognorm_plane(st[18], LOG_DENSITY)
        return (stack, n_effects)

    # ------------------------------------------------------------------
    # Scalar / player state
    # ------------------------------------------------------------------

    def _encode_scalar(self, n_effects: float = 0.0, protos=None) -> np.ndarray:
        """Global full-game vector; see ``SCALAR_FEATURE_NAMES``. Army and
        enemy counts come from ``protos`` (default ``_raw_units()``)."""
        ai = self.ai
        if protos is None:
            protos = self._raw_units()
        cdef double loop = 0.0
        try:
            loop = float(ai.state.game_loop)
        except Exception:
            try:
                loop = float(ai.time) * 22.4
            except Exception:
                loop = 0.0

        def _f(name, default=0.0):
            try:
                return float(getattr(ai, name))
            except Exception:
                return float(default)

        def _len(name):
            try:
                return float(len(getattr(ai, name)))
            except Exception:
                return 0.0

        # Own army: non-worker unit types that cost supply (no overlords,
        # larva, eggs or MULEs); type statics are memoized per game.
        cdef double n_army = 0.0
        cdef double army_hp = 0.0
        cdef double n_enemy = 0.0
        cdef double enemy_hp = 0.0
        cdef dict type_cache = self._type_cache
        cdef int alliance
        for p in protos:
            alliance = p.alliance
            if alliance == 1:
                st = type_cache.get(p.unit_type)
                if st is None:
                    st = self._type_statics(p)
                if st[3]:
                    n_army += 1.0
                    army_hp += p.health + p.shield
            elif alliance == 4:
                n_enemy += 1.0
                enemy_hp += p.health + p.shield

        race_self = [0.0, 0.0, 0.0, 0.0]
        race_enemy = [0.0, 0.0, 0.0, 0.0]
        race_self[_race_slot(getattr(ai, "race", None))] = 1.0
        race_enemy[_race_slot(getattr(ai, "enemy_race", None))] = 1.0

        try:
            n_upgrades = float(len(ai.state.upgrades))
        except Exception:
            n_upgrades = 0.0

        # Alerts are proto enum ints; flag the ones that call for a reaction
        # (the rest, e.g. TrainUnitComplete, show up in other features).
        try:
            alerts = {getattr(a, "value", a) for a in ai.state.alerts}
        except Exception:
            alerts = set()

        spawn_x, spawn_y = self._spawn

        def _score(name):
            try:
                return float(getattr(ai.state.score, name))
            except Exception:
                return 0.0

        score = ai.state.score if getattr(ai, "state", None) is not None else None
        if score is None:
            total_value = collected_min = collected_ves = 0.0
            rate_min = rate_ves = apm = 0.0
            killed_units = killed_structures = lost_value = spent_value = 0.0
        else:
            total_value = _score("total_value_units") + _score(
                "total_value_structures")
            killed_units = _score("killed_value_units")
            killed_structures = _score("killed_value_structures")
            collected_min = _score("collected_minerals")
            collected_ves = _score("collected_vespene")
            rate_min = _score("collection_rate_minerals")
            rate_ves = _score("collection_rate_vespene")
            apm = _score("current_apm")
            # Lost / spent have no single total field: sum the per-category
            # minerals + vespene buckets (none/army/economy/technology/
            # upgrade). Missing buckets fall back to 0.0 via _score.
            lost_value = 0.0
            for _cat in ("none", "army", "economy", "technology", "upgrade"):
                lost_value += _score(f"lost_minerals_{_cat}")
                lost_value += _score(f"lost_vespene_{_cat}")
            spent_value = _score("spent_minerals") + _score("spent_vespene")

        # In SCALAR_FEATURE_NAMES order.
        return np.array([
            min(loop / SCALE_GAME_LOOP, 1.0),
            _log_norm_c(_f("minerals"), SCALE_MINERALS),
            _log_norm_c(_f("vespene"), SCALE_MINERALS),
            min(_f("supply_used") / SCALE_SUPPLY, 1.0),
            min(_f("supply_cap") / SCALE_SUPPLY, 1.0),
            min(max(_f("supply_left"), 0.0) / SCALE_SUPPLY, 1.0),
            min(_f("supply_army") / SCALE_SUPPLY, 1.0),
            min(_f("supply_workers") / SCALE_SUPPLY, 1.0),
            min(_len("larva") / 20.0, 1.0),
            min(_len("workers") / 100.0, 1.0),
            min(_len("townhalls") / 10.0, 1.0),
            min(_len("gas_buildings") / 20.0, 1.0),
            min(_f("idle_worker_count") / 50.0, 1.0),
            min(n_army / 200.0, 1.0),
            min(n_enemy / 200.0, 1.0),
            _log_norm_c(army_hp, SCALE_HP_MASS),
            _log_norm_c(enemy_hp, SCALE_HP_MASS),
            *race_self,
            *race_enemy,
            _log_norm_c(n_upgrades, 64.0),
            _log_norm_c(len(alerts), 8.0),
            1.0 if _ALERT_NUKE in alerts else 0.0,
            1.0 if _ALERT_NYDUS in alerts else 0.0,
            1.0 if _ALERT_BUILDING_ATTACKED in alerts else 0.0,
            1.0 if _ALERT_UNIT_ATTACKED in alerts else 0.0,
            _clip01_c((spawn_x - self._x0) / self._extent),
            _clip01_c((spawn_y - self._y0) / self._extent),
            _log_norm_c(total_value, SCALE_MINERALS),
            _log_norm_c(killed_units, SCALE_KILLED),
            _log_norm_c(killed_structures, SCALE_KILLED),
            _log_norm_c(collected_min, SCALE_VALUE_WIDE),
            _log_norm_c(collected_ves, SCALE_VALUE_WIDE),
            _log_norm_c(rate_min, 5000.0),
            _log_norm_c(rate_ves, 5000.0),
            _log_norm_c(apm, 1000.0),
            _log_norm_c(n_effects, 8.0),
            _log_norm_c(lost_value, SCALE_VALUE_WIDE),
            _log_norm_c(spent_value, SCALE_VALUE_WIDE),
        ], dtype=np.float32)

    def _encode_upgrades(self) -> np.ndarray:
        """``(NUM_UPGRADES,)`` multi-hot of researched upgrades, indexed by
        ``UPGRADE_DICT`` (0 = an id the table does not know)."""
        out = np.zeros((NUM_UPGRADES,), dtype=np.float32)
        try:
            upgrades = self.ai.state.upgrades
        except Exception:
            return out
        for up in upgrades:
            out[UPGRADE_DICT.get(getattr(up, "value", up), 0)] = 1.0
        return out
