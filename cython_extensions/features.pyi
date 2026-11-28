from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
from sc2.bot_ai import BotAI
from sc2.game_state import EffectData
from sc2.units import Units

ABILITY_IDS: list[int]
BUFF_IDS: list[int]
UNIT_TYPE_IDS: list[int]
UPGRADE_IDS: list[int]
ABILITY_DICT: dict[int, int]
BUFF_DICT: dict[int, int]
UNIT_TYPE_DICT: dict[int, int]
UPGRADE_DICT: dict[int, int]
NUM_ABILITIES: int
NUM_BUFFS: int
NUM_UNIT_TYPES: int
NUM_UPGRADES: int
NUM_EFFECT_TYPES: int  # len(EffectId), incl. 0 = unknown effect
NUM_ENTITY_TYPES: int  # EC_TYPE vocabulary: unit types + effect types
MAX_ENTITIES: int
TARGET_SPATIAL_SIZE: tuple[int, int]
ENTITY_NUM_DIM: int
ENTITY_CAT_DIM: int
SPATIAL_CHANNEL_NAMES: list[str]
NUM_SPATIAL_CHANNELS: int
SCALAR_FEATURE_NAMES: list[str]
SCALAR_DIM: int

def _build_mask(n: int, max_n: int) -> np.ndarray:
    """``1.0`` for the first ``min(n, max_n)`` rows, else ``0.0``."""
    ...

def _ensure_hw_grid(
    grid: np.ndarray, map_width: float, map_height: float, name: str
) -> np.ndarray:
    """Return ``grid`` as ``(H, W)`` with y as rows and x as columns."""
    ...

class _Frame:
    """Per-size resampling frame, built once by ``Features._frame``."""

    scale: float  # grid cells per world unit, same on both axes

@dataclass(slots=True)
class Observation:
    """Batched (``1 x ...``) full-game observation.

    Example:
    ```py
    from cython_extensions.features import Features

    async def on_step(self, iteration: int):
        obs = Features(self).build_observation()
        print(obs.entity_features.shape)  # (1, 512, 25)
        print(obs.spatial.shape)  # (1, 19, 128, 128)
        print(obs.scalar.shape)  # (1, 44)
        print(obs.upgrades.shape)  # (1, NUM_UPGRADES)
    ```

    Entity rows, as in AlphaStar's converter: units, then cargo rows
    (``add_cargo_to_units``), then one row per effect position
    (``add_effects_to_units``).

    Units come from the raw observation (``state.observation_raw.units``),
    not ``ai.all_units``, so the input is the same under plain ``BotAI``,
    ares (which adds remembered enemies and drops spent creep tumors) and
    replays. Blips and placeholders (planned buildings) are skipped. The
    ``enemy_count``/``enemy_hp`` and ``army_count``/``army_hp`` scalars
    count the same units.

    - A cargo row is a unit inside a transport, which the raw API lists
      only in the transport's passengers. It sits at the transport, with its
      own type, hp, shield and energy, and ``EC_IN_CARGO = 1``.
    - An effect row sets only x, y, radius, z, type, alliance and owner.
      Its type is ``NUM_UNIT_TYPES + EffectId`` value, so embed the type
      column with ``NUM_ENTITY_TYPES`` rows. python-sc2's fake effects (KD8
      charge, parasitic bomb, force field) are units in the raw API and
      keep their unit type.
    - ``EC_ALLIANCE`` is 1 self, 2 ally, 3 neutral, 4 enemy (0 = padding).
    - When rows run out, own and allied units keep theirs first, then
      cargo, then effects, then enemy units, then neutral ones.

    Attributes:
        entity_features: ``(1, MAX_ENTITIES, ENTITY_NUM_DIM)`` float32,
            continuous per-entity state in ``[0, 1]``.
        entity_categorical: ``(1, MAX_ENTITIES, ENTITY_CAT_DIM)`` int64,
            discrete per-entity state as embedding indices (``0`` = unknown).
        entity_mask: ``(1, MAX_ENTITIES)`` float32, ``1.0`` for real rows.
        entity_positions: ``(1, MAX_ENTITIES, 2)`` float32 x, y normalised to
            the spatial grid: a unit sits in cell ``int(p * size)`` per axis.
        spatial: ``(1, NUM_SPATIAL_CHANNELS, H, W)`` float32 (128x128 by
            default), see ``SPATIAL_CHANNEL_NAMES``. Covers the playable area
            with one scale for both axes; the short side is zero-padded.
        scalar: ``(1, SCALAR_DIM)`` float32, see ``SCALAR_FEATURE_NAMES``.
        upgrades: ``(1, NUM_UPGRADES)`` float32 multi-hot of researched
            upgrades, indexed by ``UPGRADE_DICT``.
        unit_tags: Game tag per unit and cargo row. Effect rows follow,
            from ``len(unit_tags)`` up to the mask count.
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

    Example:
    ```py
    from cython_extensions.features import Features

    class MyBot(BotAI):
        async def on_start(self):
            self.features = Features(self)

        async def on_step(self, iteration: int):
            obs = self.features.build_observation()
    ```
    """

    ai: BotAI
    entity_num_dim: int
    entity_cat_dim: int
    scalar_dim: int
    map_width: float
    map_height: float
    height_np: np.ndarray
    placement_np: np.ndarray
    def __init__(self, ai: BotAI) -> None: ...
    def build_observation(
        self, target_spatial_size: tuple[int, int] | None = None
    ) -> Observation:
        """Encode entities, spatial stack and scalar vector in one call.

        Args:
            target_spatial_size: ``(H, W)`` of the spatial stack, any size.
                Defaults to ``TARGET_SPATIAL_SIZE`` (128, 128).

        Returns:
            Batched full-game observation.
        """
        ...
    def _raw_units(self) -> list:
        """This step's raw unit protos from ``state.observation_raw``,
        without blips, placeholders or python-sc2 fake effects."""
        ...
    def _encode_entities(
        self,
        units: Units | Iterable,
        max_units: int,
        return_tags: bool = False,
        effects: Optional[Iterable[EffectData]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[List[int]], np.ndarray]:
        """Encode the visible entity set: units, cargo, then effect rows.
        ``units`` holds ``Unit`` objects or raw unit protos.

        Returns:
            ``(features, categorical, positions, mask, tags, aux)`` where
            ``tags`` covers the unit and cargo rows and
            ``aux`` is a ``(len(units), 6)`` float32 helper of ``[hp_raw,
            alliance, selected, has_buff, x, y]`` for every unit (not capped),
            used by the spatial unit planes.
        """
        ...
    def _type_statics(self, proto) -> tuple[float, int, int, int]:
        """``(speed, is_structure, type index, is_army)`` for a raw unit
        proto's type, memoized per game. Army = non-worker type that costs
        supply."""
        ...
    def _ability_index(self, ability_id: int) -> int:
        """``ABILITY_DICT`` index of an order ability after python-sc2's
        generic remap, memoized per game."""
        ...
    def _playable_rect(self) -> tuple[int, int, int, int]:
        """Playable area as ``(x0, y0, width, height)`` in map cells."""
        ...
    def _frame(self, th: int, tw: int) -> _Frame:
        """Resampling frame for a ``(th, tw)`` grid, built once per size."""
        ...
    def _spawn_xy(self) -> tuple[float, float]:
        """Start location in map units."""
        ...
    def _encode_spatial(
        self,
        entity_aux: np.ndarray,
        target_spatial_size: tuple[int, int] = TARGET_SPATIAL_SIZE,
    ) -> Tuple[np.ndarray, int]:
        """Build the ``(C, H, W)`` map stack; see ``SPATIAL_CHANNEL_NAMES``.

        Unit planes are drawn from ``entity_aux`` (every unit, not capped).

        Returns:
            ``(stack, n_effects)`` with the count of damaging effects drawn
            onto the effect plane.
        """
        ...
    def _encode_scalar(
        self, n_effects: float = ..., protos: Optional[list] = None
    ) -> np.ndarray:
        """Global full-game vector; see ``SCALAR_FEATURE_NAMES``. Army and
        enemy counts come from ``protos`` (default ``_raw_units()``)."""
        ...
    def _encode_upgrades(self) -> np.ndarray:
        """``(NUM_UPGRADES,)`` multi-hot of researched upgrades."""
        ...
