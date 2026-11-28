import contextlib
from pathlib import Path

import numpy as np
import pytest
from sc2.bot_ai import BotAI
from sc2.data import Alliance
from sc2.ids.ability_id import AbilityId
from sc2.ids.effect_id import EffectId
from sc2.position import Point2
from sc2.units import Units


@contextlib.contextmanager
def _proto_values(unit, **values):
    """Temporarily set proto fields, restoring afterwards.

    The ``bot`` fixture is class-scoped and shared, so every synthetic
    mutation must be unwound in a ``finally``.
    """
    proto = unit._proto
    old = {k: getattr(proto, k) for k in values}
    try:
        for k, v in values.items():
            setattr(proto, k, v)
        yield proto
    finally:
        for k, v in old.items():
            setattr(proto, k, v)


class _FakeEffect:
    """Minimal stand-in for sc2.game_state.EffectData."""

    def __init__(self, positions, radius, alliance, effect_id):
        self.positions = set(positions)
        self.radius = radius
        self.alliance = alliance
        self.id = effect_id  # EffectId, or str for python-sc2 fake effects

    @property
    def is_enemy(self):
        return self.alliance == Alliance.Enemy

from cython_extensions.features import (
    ABILITY_DICT,
    BUFF_DICT,
    ENTITY_CAT_DIM,
    ENTITY_NUM_DIM,
    MAX_ENTITIES,
    NUM_ABILITIES,
    NUM_BUFFS,
    NUM_ENTITY_TYPES,
    NUM_UNIT_TYPES,
    SCALAR_DIM,
    SCALAR_FEATURE_NAMES,
    SPATIAL_CHANNEL_NAMES,
    TARGET_SPATIAL_SIZE,
    UNIT_TYPE_DICT,
    Features,
)

pytest_plugins = ("pytest_asyncio",)


def _cell(feats, x, y, size=TARGET_SPATIAL_SIZE):
    """Grid ``(row, col)`` of world point ``(x, y)``: playable-area crop,
    one scale for both axes (same frame as ``Features._frame``)."""
    th, tw = size
    s = min(tw / feats._pw, th / feats._ph)
    return (
        min(max(int((y - feats._y0) * s), 0), th - 1),
        min(max(int((x - feats._x0) * s), 0), tw - 1),
    )


MAPS: list[Path] = [
    map_path
    for map_path in (Path(__file__).parent / "pickle_data").iterdir()
    if map_path.suffix == ".xz"
]

assert MAPS, "expected pickle maps under tests/pickle_data"


@pytest.mark.parametrize("bot", MAPS, indirect=True)
class TestFeatures:
    scenarios = [(map_path.name, {"map_path": map_path}) for map_path in MAPS]

    def test_observation_shapes_and_dtypes(self, bot: BotAI, event_loop):
        obs = Features(bot).build_observation()
        h, w = TARGET_SPATIAL_SIZE
        assert obs.entity_features.shape == (1, MAX_ENTITIES, ENTITY_NUM_DIM)
        assert obs.entity_categorical.shape == (1, MAX_ENTITIES, ENTITY_CAT_DIM)
        assert obs.entity_mask.shape == (1, MAX_ENTITIES)
        assert obs.entity_positions.shape == (1, MAX_ENTITIES, 2)
        assert obs.spatial.shape == (1, len(SPATIAL_CHANNEL_NAMES), h, w)
        assert obs.scalar.shape == (1, SCALAR_DIM)
        assert obs.entity_features.dtype == np.float32
        assert obs.entity_categorical.dtype == np.int64
        assert obs.entity_mask.dtype == np.float32
        assert obs.spatial.dtype == np.float32
        assert obs.scalar.dtype == np.float32
        assert len(SCALAR_FEATURE_NAMES) == SCALAR_DIM == obs.scalar.shape[1]

    def test_mask_tags_positions_consistent(self, bot: BotAI, event_loop):
        obs = Features(bot).build_observation()
        mask = obs.entity_mask[0]
        n = int(mask.sum())
        assert n == len(bot.all_units)
        assert len(obs.unit_tags) == n
        assert set(mask.tolist()) <= {0.0, 1.0}
        # padded rows are exact zeros
        assert (obs.entity_features[0, n:] == 0.0).all()
        assert (obs.entity_categorical[0, n:] == 0).all()
        assert (obs.entity_positions[0, n:] == 0.0).all()
        # tags line up with real rows
        assert len(set(obs.unit_tags)) == n  # tags unique per game

    def test_reads_raw_observation(self, bot: BotAI, event_loop):
        """Entities and enemy/army scalars come from observation_raw: edits
        to all_units / all_enemy_units (ares memory units, dropped tumors)
        change nothing, and placeholders are skipped."""
        before = Features(bot).build_observation()
        saved = bot.all_units, bot.all_enemy_units, bot.units
        try:
            bot.all_units = bot.all_enemy_units = bot.units = Units([], bot)
            after = Features(bot).build_observation()
        finally:
            bot.all_units, bot.all_enemy_units, bot.units = saved
        for name in ("entity_features", "entity_categorical", "entity_mask", "scalar"):
            assert np.array_equal(getattr(before, name), getattr(after, name)), name
        assert before.unit_tags == after.unit_tags

        unit = bot.structures[0]
        with _proto_values(unit, display_type=4):  # raw_pb2.Placeholder
            obs = Features(bot).build_observation()
        assert int(unit.tag) not in obs.unit_tags
        assert obs.entity_mask.sum() == before.entity_mask.sum() - 1

    def test_numeric_ranges(self, bot: BotAI, event_loop):
        obs = Features(bot).build_observation()
        n = int(obs.entity_mask[0].sum())
        num = obs.entity_features[0, :n]
        assert np.isfinite(num).all()
        assert num.min() >= 0.0 and num.max() <= 1.0
        assert np.isfinite(obs.spatial).all()
        assert obs.spatial.min() >= 0.0 and obs.spatial.max() <= 1.0
        assert np.isfinite(obs.scalar).all()
        assert obs.scalar.min() >= 0.0 and obs.scalar.max() <= 1.0
        cats = obs.entity_categorical[0, :n]
        assert (cats[:, 0] < NUM_UNIT_TYPES).all()
        assert set(np.unique(cats[:, 1]).tolist()) <= {1, 2, 3, 4}
        assert (cats[:, 4] < NUM_ABILITIES).all()
        assert (cats[:, 6] < NUM_BUFFS).all() and (cats[:, 7] < NUM_BUFFS).all()

    def test_deterministic_under_input_permutation(self, bot: BotAI, event_loop):
        feats = Features(bot)
        units = bot.all_units
        reversed_units = Units(list(reversed(list(units))), bot)
        a = feats._encode_entities(units, MAX_ENTITIES, True)
        b = feats._encode_entities(reversed_units, MAX_ENTITIES, True)
        for x, y in zip(a[:4], b[:4]):  # feats, cats, pos, mask
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        assert a[4] == b[4]

    def test_known_values_spot_check(self, bot: BotAI, event_loop):
        feats = Features(bot)
        ent, cats, pos, mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        by_tag = {tag: i for i, tag in enumerate(tags)}
        # townhall at full hp -> hp ratio 1.0, harvester slots present
        townhall = bot.townhalls[0]
        row = by_tag[int(townhall.tag)]
        assert ent[row, 4] == pytest.approx(1.0)  # EN_HP
        assert cats[row, 1] == 1  # own alliance
        assert cats[row, 0] > 0  # known unit type
        # collecting worker exposes its gather order ability
        worker = bot.workers[0]
        wrow = by_tag[int(worker.tag)]
        assert cats[wrow, 4] == ABILITY_DICT[AbilityId.HARVEST_GATHER.value]
        # mineral field carries raw mineral contents
        mineral = next(
            u for u in bot.all_units if u._proto.mineral_contents > 0
        )
        mrow = by_tag[int(mineral.tag)]
        assert cats[mrow, 1] == 3  # neutral
        assert ent[mrow, 13] > 0.0  # EN_MINERALS

    def test_scalar_spot_check(self, bot: BotAI, event_loop):
        feats = Features(bot)
        scalar = feats._encode_scalar()
        by_name = dict(zip(SCALAR_FEATURE_NAMES, scalar.tolist()))
        assert by_name["minerals"] == pytest.approx(
            float(np.log1p(bot.minerals) / np.log1p(20000.0))
        )
        assert by_name["supply_used"] == pytest.approx(bot.supply_used / 200.0)
        # race one-hots are exclusive
        assert sum(by_name[f"race_self_{r}"] for r in ("terran", "zerg", "protoss", "random")) == 1.0
        assert sum(by_name[f"race_enemy_{r}"] for r in ("terran", "zerg", "protoss", "random")) == 1.0
        # start-state pickles: terran player vs zerg enemy
        assert by_name["race_self_terran"] == 1.0
        assert by_name["race_enemy_zerg"] == 1.0

    def test_spatial_playable_and_presence(self, bot: BotAI, event_loop):
        feats = Features(bot)
        _ent, _cats, pos, mask, _tags, aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        spatial, _n_effects = feats._encode_spatial(entity_aux=aux)
        playable = spatial[3]
        assert playable.max() == 1.0
        outside = playable == 0.0  # edge cells are partial, padding is 0
        assert (spatial[:, outside] == 0.0).all()
        rel = dict(zip(SPATIAL_CHANNEL_NAMES, spatial))
        assert rel["rel_self"].max() == 1.0  # own units exist
        assert rel["rel_neutral"].max() == 1.0  # minerals exist
        assert rel["density_self"].max() > 0.0

    def test_spatial_target_size_override(self, bot: BotAI, event_loop):
        obs = Features(bot).build_observation(target_spatial_size=(64, 64))
        assert obs.spatial.shape == (1, len(SPATIAL_CHANNEL_NAMES), 64, 64)
        assert np.isfinite(obs.spatial).all()
        with pytest.raises(ValueError, match="positive"):
            Features(bot).build_observation(target_spatial_size=(0, 64))

    def test_no_effects_by_default(self, bot: BotAI, event_loop):
        # Start-state pickles contain no persistent effects.
        feats = Features(bot)
        _ent, _cats, pos, mask, _tags, aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        spatial, n_effects = feats._encode_spatial(entity_aux=aux)
        chans = dict(zip(SPATIAL_CHANNEL_NAMES, spatial))
        assert n_effects == 0
        assert chans["effects"].max() == 0.0
        scalar = feats._encode_scalar()
        by_name = dict(zip(SCALAR_FEATURE_NAMES, scalar.tolist()))
        assert by_name["effect_count"] == 0.0

    @pytest.mark.parametrize(
        "effect_id, alliance, drawn",
        [
            # Friendly fire: danger whoever cast it.
            (EffectId.PSISTORMPERSISTENT, Alliance.Enemy, True),
            (EffectId.PSISTORMPERSISTENT, Alliance.Self, True),
            (EffectId.RAVAGERCORROSIVEBILECP, Alliance.Self, True),
            # Enemy-only damage: danger only when the enemy cast it.
            (EffectId.LIBERATORTARGETMORPHPERSISTENT, Alliance.Enemy, True),
            (EffectId.LIBERATORTARGETMORPHPERSISTENT, Alliance.Self, False),
            (EffectId.LURKERMP, Alliance.Self, False),
            ("KD8CHARGE", Alliance.Enemy, True),
            # Not damage.
            (EffectId.GUARDIANSHIELDPERSISTENT, Alliance.Self, False),
            (EffectId.SCANNERSWEEP, Alliance.Enemy, False),
            ("FORCEFIELD", Alliance.Enemy, False),
        ],
    )
    def test_effects_plane_and_scalar(
        self, bot: BotAI, event_loop, effect_id, alliance, drawn
    ):
        """The effects plane marks zones that can hit own units only."""
        feats = Features(bot)
        old_effects = bot.state.effects
        xy = bot.townhalls[0].position
        bot.state.effects = {
            _FakeEffect([Point2((xy.x, xy.y))], 1.5, alliance, effect_id)
        }
        try:
            obs = feats.build_observation()
        finally:
            bot.state.effects = old_effects
        chan = dict(zip(SPATIAL_CHANNEL_NAMES, np.asarray(obs.spatial[0])))["effects"]
        by_name = dict(zip(SCALAR_FEATURE_NAMES, np.asarray(obs.scalar[0]).tolist()))
        if drawn:
            assert chan[_cell(feats, xy.x, xy.y)] > 0.0
            assert by_name["effect_count"] == pytest.approx(
                float(np.log1p(1) / np.log1p(8))
            )
        else:
            assert chan.max() == 0.0
            assert by_name["effect_count"] == 0.0

    def test_effects_become_entity_rows(self, bot: BotAI, event_loop):
        """Every effect position is an entity row after the units, damaging
        or not (AlphaStar add_effects_to_units); real python-sc2 objects."""
        from s2clientprotocol import common_pb2, raw_pb2
        from sc2.game_state import EffectData
        from sc2.ids.unit_typeid import UnitTypeId

        def effect(eid, alliance, radius, points):
            return EffectData(raw_pb2.Effect(
                effect_id=eid.value, alliance=alliance, owner=alliance,
                radius=radius,
                pos=[common_pb2.Point2D(x=x, y=y) for x, y in points],
            ))

        feats = Features(bot)
        x, y = bot.townhalls[0].position
        storm = effect(EffectId.PSISTORMPERSISTENT, 4, 1.5, [(x, y)])
        scan = effect(EffectId.SCANNERSWEEP, 4, 13.0, [(x + 3, y)])
        spines = effect(EffectId.LURKERMP, 1, 0.5, [(x, y + k) for k in (1, 2, 3)])
        field = EffectData(raw_pb2.Unit(
            unit_type=UnitTypeId.FORCEFIELD.value, alliance=4, owner=4,
            pos=common_pb2.Point(x=x - 3, y=y, z=0.0),
        ), fake=True)
        plain = feats.build_observation()
        old_effects = bot.state.effects
        bot.state.effects = {storm, scan, spines, field}
        try:
            obs = feats.build_observation()
        finally:
            bot.state.effects = old_effects

        n_units = len(bot.all_units)
        assert int(obs.entity_mask[0].sum()) == n_units + 6
        assert obs.unit_tags == plain.unit_tags
        np.testing.assert_array_equal(  # unit rows untouched
            obs.entity_features[0, :n_units], plain.entity_features[0, :n_units]
        )
        ent = obs.entity_features[0, n_units:n_units + 6]
        cats = obs.entity_categorical[0, n_units:n_units + 6]
        pos = obs.entity_positions[0, n_units:n_units + 6]
        offset = NUM_UNIT_TYPES
        assert sorted(cats[:, 0].tolist()) == sorted([
            offset + EffectId.PSISTORMPERSISTENT.value,
            offset + EffectId.SCANNERSWEEP.value,
            *[offset + EffectId.LURKERMP.value] * 3,
            UNIT_TYPE_DICT[UnitTypeId.FORCEFIELD.value],
        ])
        assert (cats[:, 0] < NUM_ENTITY_TYPES).all()
        ext = float(max(feats._pw, feats._ph))
        for eff in (storm, scan, spines, field):
            for p in eff.positions:
                row = int(np.flatnonzero(
                    np.isclose(ent[:, 0], (p.x - feats._x0) / ext)
                    & np.isclose(ent[:, 1], (p.y - feats._y0) / ext)
                )[0])
                assert cats[row, 1] == eff._proto.alliance  # EC_ALLIANCE
                assert cats[row, 23] == eff._proto.owner  # EC_OWNER
                assert ent[row, 7] == pytest.approx(  # EN_RADIUS
                    min(np.log1p(eff.radius) / np.log1p(4.0), 1.0)
                )
                assert ent[row, 24] == pytest.approx(  # EN_POS_Z = height
                    feats.height_np[int(p.y), int(p.x)]
                )
                cell = (int(pos[row, 1] * 128), int(pos[row, 0] * 128))
                assert cell == _cell(feats, p.x, p.y)
        # Unit-only columns (facing, hp, shield, energy) stay zero.
        assert (ent[:, [2, 3, 4, 5, 6]] == 0.0).all()

    def test_effect_rows_slot_priority(self, bot: BotAI, event_loop):
        """With rows short, own + allied units keep theirs, then cargo,
        then effects, then enemy and neutral units."""
        feats = Features(bot)
        units = bot.all_units
        friendly = {u.tag for u in units if int(u._proto.alliance) in (1, 2)}
        x, y = bot.townhalls[0].position
        effects = {
            _FakeEffect(
                [Point2((x + k, y)) for k in range(3)], 1.5, Alliance.Enemy,
                EffectId.PSISTORMPERSISTENT,
            )
        }
        storm = NUM_UNIT_TYPES + EffectId.PSISTORMPERSISTENT.value
        n_f = len(friendly)

        _e, cats, _p, mask, tags, aux = feats._encode_entities(
            units, n_f + 2, True, effects=effects
        )
        assert int(mask.sum()) == n_f + 2
        assert set(tags) == friendly  # neutrals dropped before effects
        assert (cats[n_f:, 0] == storm).all()
        assert aux.shape == (len(units), 6)

        # One passenger: cargo outranks effects, so one storm row is left.
        from s2clientprotocol import raw_pb2
        from sc2.ids.unit_typeid import UnitTypeId

        passengers = bot.townhalls[0]._proto.passengers
        passengers.append(
            raw_pb2.PassengerUnit(tag=987654321, unit_type=UnitTypeId.SCV.value)
        )
        try:
            _e, cats, _p, mask, tags, _a = feats._encode_entities(
                units, n_f + 2, True, effects=effects
            )
        finally:
            del passengers[:]
        assert int(mask.sum()) == n_f + 2
        assert set(tags) == friendly | {987654321}
        assert cats[n_f, 20] == 1  # EC_IN_CARGO, right after the units
        assert (cats[:, 0] == storm).sum() == 1 and cats[n_f + 1, 0] == storm

        _e, cats, _p, mask, tags, _a = feats._encode_entities(
            units, n_f - 1, True, effects=effects
        )
        assert int(mask.sum()) == n_f - 1 and set(tags) < friendly
        assert not (cats[:, 0] == storm).any()

        _e, cats, _p, mask, tags, _a = feats._encode_entities(
            units, MAX_ENTITIES, True, effects=effects
        )
        assert int(mask.sum()) == len(units) + 3 and len(tags) == len(units)
        assert (cats[len(units):len(units) + 3, 0] == storm).all()

    def test_buff_id_and_scalar_duration(self, bot: BotAI, event_loop):
        # The raw API exposes buff_duration_remain as a single scalar (not a
        # list): slot 0 carries it, slot 1 stays 0. Inject into a live proto
        # and restore afterwards (bot fixture is class-scoped).
        from sc2.ids.buff_id import BuffId

        feats = Features(bot)
        unit = bot.workers[0]
        proto = unit._proto
        old_ids = list(proto.buff_ids)
        old_remain = int(proto.buff_duration_remain)  # int32 field: keep int
        old_max = int(proto.buff_duration_max)
        proto.buff_ids.append(BuffId.STIMPACK.value)
        proto.buff_duration_remain = 30  # int32 game loops, not seconds
        proto.buff_duration_max = 120
        try:
            ent, cats, _pos, mask, tags, _aux = feats._encode_entities(
                bot.all_units, MAX_ENTITIES, True
            )
        finally:
            del proto.buff_ids[:]
            proto.buff_ids.extend(old_ids)
            proto.buff_duration_remain = old_remain
            proto.buff_duration_max = old_max
        row = tags.index(int(unit.tag))
        assert mask[row] == 1.0
        assert cats[row, 6] == BUFF_DICT[BuffId.STIMPACK.value]  # EC_BUFF0
        assert cats[row, 7] == 0  # EC_BUFF1 empty
        assert ent[row, 16] == pytest.approx(30 / 60.0)  # EN_BUFF_DUR0
        assert ent[row, 17] == pytest.approx(30 / 120)  # EN_BUFF_FRAC

    # -- synthetic branch coverage: start-state pickles never contain these --
    # Each test mutates live protos / state and restores them afterwards.

    def test_enemy_alliance_paths(self, bot: BotAI, event_loop):
        feats = Features(bot)
        foes = [bot.workers[0], bot.workers[1], bot.townhalls[0]]
        ally = bot.workers[2]
        saved = [(u._proto, int(u._proto.alliance)) for u in foes + [ally]]
        try:
            for u in foes:
                u._proto.alliance = 4
            ally._proto.alliance = 2
            obs = feats.build_observation()
        finally:
            for proto, v in saved:
                proto.alliance = v
        n = int(obs.entity_mask[0].sum())
        cats = obs.entity_categorical[0, :n]
        assert set(cats[:, 1].tolist()) == {1, 2, 3, 4}
        chans = dict(zip(SPATIAL_CHANNEL_NAMES, np.asarray(obs.spatial[0])))
        assert chans["rel_enemy"].max() == 1.0
        assert chans["rel_ally"].max() == 1.0
        assert chans["density_enemy"].max() > 0.0
        assert chans["hp_enemy"].max() > 0.0
        by_tag = {t: i for i, t in enumerate(obs.unit_tags)}
        for u in foes:
            assert cats[by_tag[int(u.tag)], 1] == 4
            assert chans["rel_enemy"][_cell(feats, u.position.x, u.position.y)] == 1.0

    def test_status_flag_paths(self, bot: BotAI, event_loop):
        feats = Features(bot)
        u = bot.workers[0]
        with _proto_values(
            u,
            is_flying=True,
            is_burrowed=True,
            is_hallucination=True,
            is_selected=True,
            is_powered=True,
            weapon_cooldown=25.0,
            cargo_space_taken=2,
            cargo_space_max=8,
            attack_upgrade_level=2,
            armor_upgrade_level=1,
            shield_upgrade_level=3,
            engaged_target_tag=12345,
            cloak=2,
        ):
            ent, cats, pos, mask, tags, aux = feats._encode_entities(
                bot.all_units, MAX_ENTITIES, True
            )
            spatial, _ = feats._encode_spatial(entity_aux=aux)
        row = tags.index(int(u.tag))
        assert cats[row, 8] == 1  # flying
        assert cats[row, 9] == 1  # burrowed
        assert cats[row, 10] == 1  # hallucination
        assert cats[row, 12] == 1  # powered
        assert cats[row, 13] == 1  # selected
        assert cats[row, 3] == 2  # cloak
        assert ent[row, 11] == pytest.approx(0.5)  # weapon cd 25/50
        assert ent[row, 8] == pytest.approx(0.25)  # cargo taken 2/8
        assert ent[row, 9] == pytest.approx(1.0)  # cargo max 8/8
        assert (cats[row, 14], cats[row, 15], cats[row, 16]) == (2, 1, 3)
        assert ent[row, 20] == 1.0  # engaged
        sel = dict(zip(SPATIAL_CHANNEL_NAMES, spatial))["selected"]
        assert sel[_cell(feats, u.position.x, u.position.y)] > 0.0

    def test_scalar_upgrades_alerts(self, bot: BotAI, event_loop):
        import math

        from sc2.data import Alert
        from sc2.ids.upgrade_id import UpgradeId

        from cython_extensions.features import NUM_UPGRADES, UPGRADE_DICT

        feats = Features(bot)
        up_a, up_b = (
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
            UpgradeId.TERRANINFANTRYARMORSLEVEL1,
        )
        old_up, old_al = bot.state.upgrades, bot.state.alerts
        bot.state.upgrades = {up_a, up_b}
        # python-sc2 gives alerts as proto enum ints.
        bot.state.alerts = [
            Alert.BuildingComplete.value, Alert.BuildingUnderAttack.value
        ]
        try:
            obs = feats.build_observation()
        finally:
            bot.state.upgrades, bot.state.alerts = old_up, old_al
        by_name = dict(zip(SCALAR_FEATURE_NAMES, obs.scalar[0].tolist()))
        assert by_name["upgrades_count"] == pytest.approx(
            math.log1p(2) / math.log1p(64)
        )
        assert obs.upgrades.shape == (1, NUM_UPGRADES)
        assert set(np.flatnonzero(obs.upgrades[0]).tolist()) == {
            UPGRADE_DICT[up_a.value], UPGRADE_DICT[up_b.value]
        }
        assert by_name["alerts_count"] == pytest.approx(
            math.log1p(2) / math.log1p(8)
        )
        assert by_name["alert_building_attacked"] == 1.0
        assert by_name["alert_unit_attacked"] == 0.0
        assert by_name["alert_nuke"] == by_name["alert_nydus"] == 0.0

    def test_scalar_army(self, bot: BotAI, event_loop):
        """Army = own non-worker units that cost supply (start state: only
        SCVs, so none until a unit is retyped as a marine)."""
        import math

        from sc2.ids.unit_typeid import UnitTypeId

        by_name = dict(
            zip(SCALAR_FEATURE_NAMES, Features(bot)._encode_scalar().tolist())
        )
        assert by_name["army_count"] == 0.0 and by_name["army_hp"] == 0.0
        worker = bot.workers[0]
        with _proto_values(
            worker, unit_type=UnitTypeId.MARINE.value, health=45.0, shield=0.0
        ):
            by_name = dict(
                zip(SCALAR_FEATURE_NAMES, Features(bot)._encode_scalar().tolist())
            )
        assert by_name["army_count"] == pytest.approx(1 / 200)
        assert by_name["army_hp"] == pytest.approx(
            math.log1p(45.0) / math.log1p(20000.0)
        )

    def test_cargo_rows(self, bot: BotAI, event_loop):
        """A loaded unit is a row of its own (AlphaStar add_cargo_to_units):
        at the transport, own type and hp, EC_IN_CARGO = 1, tag included."""
        from s2clientprotocol import raw_pb2
        from sc2.ids.unit_typeid import UnitTypeId

        feats = Features(bot)
        hall = bot.townhalls[0]  # a command center can load SCVs
        plain = feats.build_observation()
        passengers = hall._proto.passengers
        passengers.append(raw_pb2.PassengerUnit(
            tag=987654321, unit_type=UnitTypeId.SCV.value,
            health=30.0, health_max=45.0,
        ))
        try:
            obs = feats.build_observation()
        finally:
            del passengers[:]
        n_units = len(bot.all_units)
        assert int(obs.entity_mask[0].sum()) == n_units + 1
        assert obs.unit_tags[:n_units] == plain.unit_tags
        assert obs.unit_tags[n_units] == 987654321
        ent = obs.entity_features[0, n_units]
        cats = obs.entity_categorical[0, n_units]
        hall_row = plain.unit_tags.index(hall.tag)
        np.testing.assert_array_equal(  # transport's x, y and z
            ent[[0, 1, 24]], plain.entity_features[0, hall_row, [0, 1, 24]]
        )
        assert ent[4] == pytest.approx(30.0 / 45.0)  # EN_HP
        assert cats[0] == UNIT_TYPE_DICT[UnitTypeId.SCV.value]
        assert cats[1] == 1  # own
        assert cats[20] == 1  # EC_IN_CARGO
        assert (obs.entity_categorical[0, :n_units, 20] == 0).all()

    def test_power_plane(self, bot: BotAI, event_loop):
        feats = Features(bot)
        pm = bot.state.psionic_matrix
        old = pm.sources
        hall = bot.townhalls[0]
        from sc2.power_source import PowerSource

        pm.sources = [PowerSource(hall.position, 7.0, hall.tag)]
        try:
            obs = feats.build_observation()
        finally:
            pm.sources = old
        plane = dict(zip(SPATIAL_CHANNEL_NAMES, np.asarray(obs.spatial[0])))["power"]
        assert plane[_cell(feats, hall.position.x, hall.position.y)] == 1.0
        assert plane.max() == 1.0

    def test_truncation_deterministic(self, bot: BotAI, event_loop):
        feats = Features(bot)
        rep = MAX_ENTITIES // len(bot.all_units) + 2
        big = Units(list(bot.all_units) * rep, bot)
        assert len(big) > MAX_ENTITIES
        ent, cats, pos, mask, tags, aux = feats._encode_entities(
            big, MAX_ENTITIES, True
        )
        assert int(mask.sum()) == MAX_ENTITIES
        priority = {1: 0, 2: 1, 4: 2, 3: 3}  # self, ally, enemy, neutral
        order = [priority[a] for a in cats[:, 1].tolist()]
        assert order == sorted(order)
        rev = Units(list(reversed(list(big))), bot)
        ent2, cats2, *_ = feats._encode_entities(rev, MAX_ENTITIES, True)
        np.testing.assert_array_equal(ent, ent2)
        np.testing.assert_array_equal(cats, cats2)

    def test_spawn_plane_marked(self, bot: BotAI, event_loop):
        obs = Features(bot).build_observation()
        plane = dict(zip(SPATIAL_CHANNEL_NAMES, np.asarray(obs.spatial[0])))["spawn"]
        assert plane.max() == 1.0

    def test_vespene_contents(self, bot: BotAI, event_loop):
        geyser = next(
            (u for u in bot.all_units if u._proto.vespene_contents > 0), None
        )
        if geyser is None:
            pytest.skip("no vespene geyser on this map")
        feats = Features(bot)
        ent, _cats, _pos, mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        row = tags.index(int(geyser.tag))
        assert mask[row] == 1.0
        assert ent[row, 14] > 0.0  # EN_VESPENE

    def test_full_entity_recompute(self, bot: BotAI, event_loop):
        """Recompute all entity columns from raw protos (no encoder
        helpers) and diff against the encoder output, for every unit."""
        import math

        from cython_extensions.features import ENTITY_CAT_DIM, ENTITY_NUM_DIM

        feats = Features(bot)
        # x/y frame from the raw playable area: corner origin, longer side.
        pa = bot.game_info.playable_area
        x0, y0 = float(pa.x), float(pa.y)
        ext = float(max(pa.width, pa.height))

        def clip01(v):
            return min(max(float(v), 0.0), 1.0)

        def ratio(a, b):
            return clip01(a / b) if b > 1e-6 else 0.0

        def lognorm(v, s):
            return clip01(math.log1p(max(v, 0.0)) / math.log1p(s))

        def initial_resource(raw_type, mineral_c, vespene_c):
            if mineral_c > 0.0:
                if raw_type in (147, 483, 666, 797, 885, 887):
                    return 750.0
                if raw_type == 1996:
                    return 450.0
                if raw_type == 1998:
                    return 900.0
                return 1800.0
            if vespene_c > 0.0:
                return 2250.0
            return 0.0

        ent, cats, _pos, mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        assert ent.shape[1] == ENTITY_NUM_DIM
        assert cats.shape[1] == ENTITY_CAT_DIM
        n = int(mask.sum())
        assert n == len(bot.all_units)
        tag_to_type = {int(u.tag): int(u._proto.unit_type) for u in bot.all_units}
        for u in bot.all_units:
            row = tags.index(int(u.tag))
            p = u._proto
            raw_type = int(p.unit_type)
            facing = float(p.facing) % (2 * math.pi)
            exp_num = [0.0] * ENTITY_NUM_DIM
            exp_num[0] = clip01((p.pos.x - x0) / ext)
            exp_num[1] = clip01((p.pos.y - y0) / ext)
            exp_num[2] = clip01(math.sin(facing) * 0.5 + 0.5)
            exp_num[3] = clip01(math.cos(facing) * 0.5 + 0.5)
            exp_num[4] = ratio(p.health, p.health_max)
            exp_num[5] = ratio(p.shield, p.shield_max)
            exp_num[6] = ratio(p.energy, p.energy_max)
            exp_num[7] = lognorm(p.radius, 4.0)
            exp_num[8] = clip01(p.cargo_space_taken / 8.0)
            exp_num[9] = clip01(p.cargo_space_max / 8.0)
            exp_num[10] = clip01(p.build_progress)
            exp_num[11] = clip01(p.weapon_cooldown / 50.0)
            exp_num[12] = lognorm(float(u.movement_speed), 8.0)
            exp_num[13] = lognorm(p.mineral_contents, 2500.0)
            exp_num[14] = lognorm(p.vespene_contents, 2500.0)
            exp_num[15] = ratio(p.assigned_harvesters, p.ideal_harvesters)
            exp_num[20] = 1.0 if int(p.engaged_target_tag) != 0 else 0.0
            exp_num[21] = clip01(
                float(u.orders[0].progress) if u.orders else 0.0
            )
            init = initial_resource(
                raw_type, float(p.mineral_contents), float(p.vespene_contents)
            )
            mined = (
                max(
                    0.0,
                    init
                    - (float(p.mineral_contents) + float(p.vespene_contents)),
                )
                if init > 0.0
                else 0.0
            )
            exp_num[22] = lognorm(mined, 2500.0)
            exp_num[23] = lognorm(float(p.detect_range), 16.0)
            exp_num[24] = clip01((float(p.pos.z) + 16.0) / 32.0)
            exp_cat = [0] * ENTITY_CAT_DIM
            exp_cat[0] = UNIT_TYPE_DICT.get(int(p.unit_type), 0)
            exp_cat[1] = int(u.alliance)
            exp_cat[2] = int(p.display_type)
            exp_cat[3] = int(p.cloak)
            exp_cat[8] = 1 if p.is_flying else 0
            exp_cat[9] = 1 if p.is_burrowed else 0
            exp_cat[10] = 1 if p.is_hallucination else 0
            exp_cat[11] = 1 if p.is_active else 0
            exp_cat[12] = 1 if p.is_powered else 0
            exp_cat[13] = 1 if p.is_selected else 0
            exp_cat[14] = int(p.attack_upgrade_level)
            exp_cat[15] = int(p.armor_upgrade_level)
            exp_cat[16] = int(p.shield_upgrade_level)
            exp_cat[17] = min(len(u.orders), 8)
            exp_cat[18] = 1 if p.is_on_screen else 0
            exp_cat[19] = 1 if p.is_blip else 0
            exp_cat[20] = 0  # loaded units are cargo rows, not in all_units
            addon_tag = int(p.add_on_tag)
            if addon_tag != 0:
                if addon_tag in tag_to_type:
                    exp_cat[21] = UNIT_TYPE_DICT.get(tag_to_type[addon_tag], 1)
                else:
                    exp_cat[21] = 1
            engaged_tag = int(p.engaged_target_tag)
            if engaged_tag != 0:
                ttype = tag_to_type.get(engaged_tag)
                exp_cat[22] = (
                    UNIT_TYPE_DICT.get(ttype, 0) if ttype is not None else 0
                )
            exp_cat[23] = min(max(int(p.owner), 0), 15)
            live_buffs = [int(b) for b in p.buff_ids]
            if live_buffs:
                exp_cat[6] = BUFF_DICT.get(live_buffs[0], 0)
                exp_num[16] = clip01(float(p.buff_duration_remain) / 60.0)
                exp_num[17] = ratio(p.buff_duration_remain, p.buff_duration_max)
                if len(live_buffs) > 1:
                    exp_cat[7] = BUFF_DICT.get(live_buffs[1], 0)
            if u.orders:
                first = u.orders[0]
                ab = getattr(getattr(first, "ability", None), "id", None)
                ab = getattr(ab, "value", ab)
                try:
                    exp_cat[4] = ABILITY_DICT.get(int(ab), 0)
                except Exception:
                    exp_cat[4] = 0
                tgt = getattr(first, "target_unit_tag", None)
                if tgt is None:
                    tgt = getattr(first, "target", None)
                if isinstance(tgt, bool):
                    pass
                elif isinstance(tgt, int):
                    ttype = tag_to_type.get(int(tgt))
                    exp_cat[5] = UNIT_TYPE_DICT.get(ttype, 0) if ttype is not None else 0
                elif tgt is not None and hasattr(tgt, "x"):
                    exp_num[18] = clip01((float(tgt.x) - x0) / ext)
                    exp_num[19] = clip01((float(tgt.y) - y0) / ext)
            np.testing.assert_allclose(
                ent[row], exp_num, rtol=1e-5, atol=1e-6, err_msg=u.name
            )
            np.testing.assert_array_equal(cats[row], exp_cat, err_msg=u.name)

    def test_static_spatial_matches_source_grids(self, bot: BotAI, event_loop):
        """At the playable area's own size (scale 1) every grid plane must
        equal the raw playable crop (catches transposition / offset / scaling
        bugs that valid-looking output would hide)."""
        feats = Features(bot)
        h, w = int(feats.map_height), int(feats.map_width)
        pa = bot.game_info.playable_area
        x0, y0, pw, ph = int(pa.x), int(pa.y), int(pa.width), int(pa.height)
        _ent, _cats, pos, mask, _tags, aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        spatial, _ = feats._encode_spatial(
            entity_aux=aux, target_spatial_size=(ph, pw)
        )
        assert spatial.shape == (len(SPATIAL_CHANNEL_NAMES), ph, pw)
        chans = dict(zip(SPATIAL_CHANNEL_NAMES, spatial))
        np.testing.assert_array_equal(chans["playable"], 1.0)

        def native(grid):
            a = np.asarray(grid.data_numpy, dtype=np.float32)
            return a if a.shape == (h, w) else a.T

        crop = (slice(y0, y0 + ph), slice(x0, x0 + pw))
        height = native(bot.game_info.terrain_height) / 255.0  # absolute
        np.testing.assert_allclose(chans["height"], height[crop], atol=1e-6)
        for name, grid in (
            ("pathable", bot.game_info.pathing_grid),
            ("placement", bot.game_info.placement_grid),
        ):
            np.testing.assert_allclose(
                chans[name], np.clip(native(grid), 0.0, 1.0)[crop], atol=1e-6
            )
        np.testing.assert_allclose(
            chans["visibility"],
            np.nan_to_num(native(bot.state.visibility))[crop] / 2.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            chans["creep"],
            np.clip(np.nan_to_num(native(bot.state.creep)), 0.0, 1.0)[crop],
            atol=1e-6,
        )

    @pytest.mark.parametrize("size", [(64, 64), (48, 80), (16, 16)])
    def test_any_size_frame(self, bot: BotAI, event_loop, size):
        """Any grid size: one scale for both axes, top-left aligned with
        zero padding, area-preserving averages, and units in the cell their
        ``entity_positions`` point to."""
        feats = Features(bot)
        obs = feats.build_observation(target_spatial_size=size)
        th, tw = size
        assert obs.spatial.shape == (1, len(SPATIAL_CHANNEL_NAMES), th, tw)
        chans = dict(zip(SPATIAL_CHANNEL_NAMES, np.asarray(obs.spatial[0])))
        pa = bot.game_info.playable_area
        x0, y0, pw, ph = int(pa.x), int(pa.y), int(pa.width), int(pa.height)
        s = min(tw / pw, th / ph)
        # One scale: content spans ceil(extent * s) cells per axis, one axis
        # fills the grid, the rest is padding.
        inside = chans["playable"] > 0.0
        assert inside.any(axis=1).sum() == int(np.ceil(ph * s - 1e-9))
        assert inside.any(axis=0).sum() == int(np.ceil(pw * s - 1e-9))
        assert inside[0, 0] and (inside.all(axis=0).any() or inside.all(axis=1).any())
        # Area averaging conserves mass (nearest resampling would not).
        path = np.asarray(bot.game_info.pathing_grid.data_numpy, dtype=np.float32)
        expected = np.clip(path, 0.0, 1.0)[y0:y0 + ph, x0:x0 + pw].sum()
        assert chans["pathable"].sum() / s**2 == pytest.approx(expected, rel=1e-4)
        # Units land where entity_positions say, in the same frame as grids.
        pos = np.asarray(obs.entity_positions[0])
        by_tag = {t: i for i, t in enumerate(obs.unit_tags)}
        for u in bot.units:
            p = pos[by_tag[int(u.tag)]]
            cell = (int(p[1] * th), int(p[0] * tw))
            assert chans["rel_self"][cell] == 1.0  # drawn where the model scatters
            cy, cx = (u.position.y - y0) * s, (u.position.x - x0) * s
            # Exactly on a cell edge, float rounding may pick either side.
            if min(abs(cy - round(cy)), abs(cx - round(cx))) > 1e-4:
                assert cell == _cell(feats, u.position.x, u.position.y, size)
        # Small grids still mark the start location.
        assert chans["spawn"].max() == 1.0

    def test_order_unit_target(self, bot: BotAI, event_loop):
        feats = Features(bot)
        worker = next((u for u in bot.workers if u.orders), None)
        if worker is None:
            pytest.skip("no ordered worker on this map")
        first = worker.orders[0]
        tgt = getattr(first, "target_unit_tag", None)
        if tgt is None:
            tgt = getattr(first, "target", None)
        assert isinstance(tgt, int)
        target_unit = next(u for u in bot.all_units if int(u.tag) == int(tgt))
        expected = UNIT_TYPE_DICT.get(int(target_unit._proto.unit_type), 0)
        assert expected > 0
        _ent, cats, _pos, _mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        row = tags.index(int(worker.tag))
        assert cats[row, 5] == expected  # EC_ORDER_TARGET_UNIT

    @staticmethod
    def _scatter_add(values, gx, gy, h, w):
        """Summing scatter into cells (same convention as features.pyx)."""
        flat = np.zeros(h * w, dtype=np.float32)
        np.add.at(flat, gy * w + gx, values)
        return flat.reshape(h, w)

    def test_hp_mass_matches_cell_sums(self, bot: BotAI, event_loop):
        """Encoder hp_self plane must equal independently accumulated hp mass
        (up to its log-norm) on every playable cell."""
        feats = Features(bot)
        _ent, cats, pos, mask, _tags, aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        spatial, _ = feats._encode_spatial(entity_aux=aux)
        chans = dict(zip(SPATIAL_CHANNEL_NAMES, spatial))
        valid = np.isin(aux[:, 1], [1, 2])  # own + allied rows
        gx = np.clip((aux[valid, 4] * 128).astype(np.int64), 0, 127)
        gy = np.clip((aux[valid, 5] * 128).astype(np.int64), 0, 127)
        expected = np.log1p(
            self._scatter_add(aux[valid, 0], gx, gy, 128, 128)
        ) / np.log1p(4000.0)
        playable = chans["playable"] > 0.5
        np.testing.assert_allclose(
            chans["hp_self"][playable], expected[playable], rtol=1e-5, atol=1e-5
        )

    def test_density_matches_counts(self, bot: BotAI, event_loop):
        """Encoder density_self plane must equal independently accumulated
        unit counts (up to its log-norm) on every playable cell."""
        feats = Features(bot)
        _ent, cats, pos, mask, _tags, aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        spatial, _ = feats._encode_spatial(entity_aux=aux)
        chans = dict(zip(SPATIAL_CHANNEL_NAMES, spatial))
        valid = np.isin(aux[:, 1], [1, 2])  # own + allied rows
        n = int(valid.sum())
        gx = np.clip((aux[valid, 4] * 128).astype(np.int64), 0, 127)
        gy = np.clip((aux[valid, 5] * 128).astype(np.int64), 0, 127)
        expected = np.log1p(
            self._scatter_add(np.ones(n, dtype=np.float32), gx, gy, 128, 128)
        ) / np.log1p(32.0)
        playable = chans["playable"] > 0.5
        np.testing.assert_allclose(
            chans["density_self"][playable], expected[playable], rtol=1e-5, atol=1e-5
        )

    def test_unit_planes_ignore_entity_cap(self, bot: BotAI, event_loop):
        """Unit planes come from every unit: a tiny entity cap must leave
        the spatial helper rows and the whole stack unchanged."""
        feats = Features(bot)
        _e, _c, _p, mask, _t, aux_small = feats._encode_entities(
            bot.all_units, 20, True
        )
        _e, _c, _p, _m, _t, aux_full = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        assert int(mask.sum()) == 20
        assert aux_small.shape == aux_full.shape == (len(bot.all_units), 6)
        np.testing.assert_array_equal(aux_small, aux_full)
        small, _ = feats._encode_spatial(entity_aux=aux_small)
        full, _ = feats._encode_spatial(entity_aux=aux_full)
        np.testing.assert_array_equal(small, full)

    def test_layout_dimensions(self, bot: BotAI, event_loop):
        """Entity/scalar widths match the layout constants; all real rows
        are finite and padded rows are exact zeros."""
        from cython_extensions.features import ENTITY_CAT_DIM, ENTITY_NUM_DIM

        feats = Features(bot)
        ent, cats, _pos, mask, _tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        n = int(mask.sum())
        assert ent.shape == (MAX_ENTITIES, ENTITY_NUM_DIM)
        assert cats.shape == (MAX_ENTITIES, ENTITY_CAT_DIM)
        assert np.isfinite(ent[:n]).all()
        assert (ent[n:] == 0.0).all()
        assert (cats[n:] == 0).all()

    def test_facing_sincos_consistent(self, bot: BotAI, event_loop):
        """Sin/cos pair must sit on the unit circle and match raw facing."""
        import math

        feats = Features(bot)
        ent, _cats, _pos, mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        n = int(mask.sum())
        s, c = ent[:n, 2], ent[:n, 3]
        np.testing.assert_allclose(
            (2 * s - 1) ** 2 + (2 * c - 1) ** 2,
            np.ones(n, dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )
        for u in bot.all_units:
            row = tags.index(int(u.tag))
            facing = float(u._proto.facing) % (2 * math.pi)
            assert s[row] == pytest.approx(math.sin(facing) * 0.5 + 0.5, abs=1e-6)
            assert c[row] == pytest.approx(math.cos(facing) * 0.5 + 0.5, abs=1e-6)

    def test_screen_blip_owner_ranges(self, bot: BotAI, event_loop):
        """New mask/owner categoricals are bounded and match raw protos."""
        feats = Features(bot)
        _ent, cats, _pos, mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        n = int(mask.sum())
        on_screen, blip, in_cargo = cats[:n, 18], cats[:n, 19], cats[:n, 20]
        assert set(np.unique(on_screen).tolist()) <= {0, 1}
        assert set(np.unique(blip).tolist()) <= {0, 1}
        assert set(np.unique(in_cargo).tolist()) <= {0, 1}
        assert cats[:n, 23].min() >= 0 and cats[:n, 23].max() <= 15
        # Start-state pickles: own visible units on screen, no blips/cargo.
        assert on_screen.max() == 1
        assert blip.max() == 0
        assert in_cargo.max() == 0
        for u in bot.all_units:
            row = tags.index(int(u.tag))
            assert cats[row, 18] == (1 if u._proto.is_on_screen else 0)
            assert cats[row, 23] == min(max(int(u._proto.owner), 0), 15)

    def test_order_length_and_progress(self, bot: BotAI, event_loop):
        """Queue length matches len(orders); progress matches first order."""
        feats = Features(bot)
        ent, cats, _pos, mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        n = int(mask.sum())
        assert cats[:n, 17].min() >= 0 and cats[:n, 17].max() <= 8
        assert ent[:n, 21].min() >= 0.0 and ent[:n, 21].max() <= 1.0
        worker = bot.workers[0]
        row = tags.index(int(worker.tag))
        assert cats[row, 17] == min(len(worker.orders), 8)
        if worker.orders:
            assert ent[row, 21] == pytest.approx(
                min(max(float(worker.orders[0].progress), 0.0), 1.0)
            )

    def test_mined_only_on_resources(self, bot: BotAI, event_loop):
        """Mined column is zero for non-resources and bounded everywhere."""
        feats = Features(bot)
        ent, cats, _pos, mask, tags, _aux = feats._encode_entities(
            bot.all_units, MAX_ENTITIES, True
        )
        n = int(mask.sum())
        assert ent[:n, 22].min() >= 0.0 and ent[:n, 22].max() <= 1.0
        # Fresh start-state fields are full -> nothing mined yet.
        assert ent[:n, 22].max() == 0.0
        for u in bot.all_units:
            row = tags.index(int(u.tag))
            if (
                u._proto.mineral_contents == 0
                and u._proto.vespene_contents == 0
            ):
                assert ent[row, 22] == 0.0

    def test_scalar_killed_split_lost_spent(self, bot: BotAI, event_loop):
        """Split killed units/structures + lost/spent match score details."""
        import math

        feats = Features(bot)
        scalar = feats._encode_scalar()
        by_name = dict(zip(SCALAR_FEATURE_NAMES, scalar.tolist()))
        score = bot.state.score
        assert by_name["killed_units"] == pytest.approx(
            min(max(math.log1p(float(score.killed_value_units)) / math.log1p(10000.0), 0.0), 1.0)
        )
        assert by_name["killed_structures"] == pytest.approx(
            min(max(math.log1p(float(score.killed_value_structures)) / math.log1p(10000.0), 0.0), 1.0)
        )
        lost = sum(
            float(getattr(score, f"lost_minerals_{c}", 0.0))
            + float(getattr(score, f"lost_vespene_{c}", 0.0))
            for c in ("none", "army", "economy", "technology", "upgrade")
        )
        spent = float(getattr(score, "spent_minerals", 0.0)) + float(
            getattr(score, "spent_vespene", 0.0)
        )
        assert by_name["lost_value"] == pytest.approx(
            min(max(math.log1p(max(lost, 0.0)) / math.log1p(50000.0), 0.0), 1.0)
        )
        assert by_name["spent_value"] == pytest.approx(
            min(max(math.log1p(max(spent, 0.0)) / math.log1p(50000.0), 0.0), 1.0)
        )
