from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from vla_chess.cli import generate_dataset
from vla_chess.control.executor import ExecutionDiagnostics, ExecutionResult
from vla_chess.control.planner import MoveSpec, Phase
from vla_chess.control.sampling import LookKnobs, SampleKnobs, StartKnobs
from vla_chess.dataset.episode import Episode, EpisodeRunner, FunnelOutcome
from vla_chess.dataset.observe import Frame
from vla_chess.grasp.look import LookInfeasible
from vla_chess.grasp.solver import GRASP_HEIGHT
from vla_chess.sim.positions import NeighbourKnobs, pawns_position, random_board
from vla_chess.sim.scene import DEFAULT_APPEARANCE, DEFAULT_BOARD_POSE, Appearance, PieceType
from vla_chess.sim.variation import VariationKnobs, sample_variation

VARIATION = VariationKnobs(square_pitch=0.05, piece_scale=0.07, shade=0.10, tint=0.03)


@dataclass(frozen=True)
class _FunnelCall:
    move: str
    base_seed: int
    plan_seed: int | None
    rest_hold: float
    board: tuple[str, ...]
    instruction: str
    offsets: tuple[tuple[float, float], ...]
    pieces: tuple[tuple[str, str, str], ...]
    start_qpos: tuple[float, ...] | None
    square_pitch: float
    board_xy: tuple[float, float]
    piece_scale: float
    grasp_height: float
    appearance: Appearance
    look_start: tuple[float, ...] | None
    look_end: tuple[float, ...] | None


def _record_funnel_calls(monkeypatch: pytest.MonkeyPatch) -> list[_FunnelCall]:
    seen: list[_FunnelCall] = []

    def fake_run_funnel(
        self: EpisodeRunner,
        move: MoveSpec,
        knobs: SampleKnobs,
        *,
        base_seed: int = 0,
        plan_seed: int | None = None,
        rest_hold: float = 0.0,
        **_: object,
    ) -> FunnelOutcome:
        seen.append(
            _FunnelCall(
                move=f"{move.source}{move.target}",
                base_seed=base_seed,
                plan_seed=plan_seed,
                rest_hold=rest_hold,
                board=tuple(p.square for p in self._pieces),
                instruction=move.instruction(),
                offsets=tuple(p.offset for p in self._pieces),
                pieces=tuple((p.square, p.piece_type.value, p.color.value) for p in self._pieces),
                start_qpos=move.start_qpos,
                square_pitch=self._board_pose.square_pitch,
                board_xy=(self._board_pose.x, self._board_pose.y),
                piece_scale=move.piece_scale,
                grasp_height=move.grasp_height,
                appearance=self._appearance,
                look_start=move.look_start_qpos,
                look_end=move.look_end_qpos,
            )
        )
        return FunnelOutcome(episode=None, attempts=())

    monkeypatch.setattr(generate_dataset.EpisodeRunner, "run_funnel", fake_run_funnel)
    return seen


def test_every_slot_plans_from_its_own_seed_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel([("d7", "d6")], 3, SampleKnobs(attempts=2), tmp_path, 0, 30.0)
    assert [(c.base_seed, c.plan_seed) for c in seen] == [(0, None), (2, None), (4, None)]


def test_a_plan_seed_is_shared_by_every_slot_while_the_base_seeds_differ(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel(
        [("d7", "d6")], 3, SampleKnobs(attempts=2), tmp_path, 0, 30.0, plan_seeds={("d7", "d6"): 11}
    )
    assert [(c.base_seed, c.plan_seed) for c in seen] == [(0, 11), (2, 11), (4, 11)]


def test_each_move_plans_from_its_own_plan_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")],
        2,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        plan_seeds={("d7", "d6"): 86, ("e7", "e6"): 5},
    )
    assert [(c.move, c.plan_seed) for c in seen] == [
        ("d7d6", 86),
        ("e7e6", 5),
        ("d7d6", 86),
        ("e7e6", 5),
    ]
    assert manifest["plan_seeds"] == {"d7->d6": 86, "e7->e6": 5}


def test_a_first_slot_generates_only_the_later_slots_exactly_as_the_full_pool_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    moves = [("d7", "d6"), ("e7", "e6")]
    knobs = SampleKnobs(attempts=2)
    (tmp_path / "full").mkdir()
    (tmp_path / "tail").mkdir()
    seen_full = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel(
        moves, 3, knobs, tmp_path / "full", 7, 30.0, piece_jitter=0.008, neighbours=NeighbourKnobs()
    )
    seen_tail = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        moves,
        3,
        knobs,
        tmp_path / "tail",
        7,
        30.0,
        piece_jitter=0.008,
        neighbours=NeighbourKnobs(),
        first_slot=1,
    )
    assert seen_tail == seen_full[2:]
    assert manifest["slots"] == 4
    assert manifest["first_slot"] == 1
    assert sorted(manifest["layouts"]) == ["2", "3", "4", "5"]


def test_a_first_slot_past_the_pool_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="first slot"):
        generate_dataset.generate_funnel(
            [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0, first_slot=2
        )


def test_every_move_stands_alone_on_its_board_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")], 1, SampleKnobs(attempts=1), tmp_path, 0, 30.0
    )
    assert [c.board for c in seen] == [("d7",), ("e7",)]


def test_a_shared_board_stands_every_pawn_in_every_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")],
        1,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        board=pawns_position(["d7", "e7"]),
    )
    assert [c.board for c in seen] == [("d7", "e7"), ("d7", "e7")]
    assert manifest["board"] == ["d7", "e7"]


def test_the_label_phrases_each_episode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")],
        1,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        label=generate_dataset.square_instruction,
    )
    assert [c.instruction for c in seen] == [
        "move the pawn from d7 to d6",
        "move the pawn from e7 to e6",
    ]


def test_the_default_label_is_the_distance_phrasing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel([("d7", "d6")], 1, SampleKnobs(attempts=1), tmp_path, 0, 30.0)
    assert [c.instruction for c in seen] == [generate_dataset.ONE_STEP_INSTRUCTION]


def test_one_plan_seed_applies_to_every_move() -> None:
    moves = [("d7", "d6"), ("e7", "e6")]
    assert generate_dataset.plan_seeds_for(moves, [7]) == {("d7", "d6"): 7, ("e7", "e6"): 7}


def test_plan_seeds_pair_with_the_moves_in_order() -> None:
    moves = [("d7", "d6"), ("e7", "e6")]
    assert generate_dataset.plan_seeds_for(moves, [86, 5]) == {("d7", "d6"): 86, ("e7", "e6"): 5}


def test_plan_seeds_must_match_the_move_count() -> None:
    with pytest.raises(ValueError):
        generate_dataset.plan_seeds_for([("d7", "d6"), ("e7", "e6"), ("c7", "c6")], [1, 2])


def test_parse_moves_reads_source_target_pairs_in_order() -> None:
    assert generate_dataset.parse_moves("g7:g6,d6:d5") == [("g7", "g6"), ("d6", "d5")]


def test_parse_moves_tolerates_whitespace_and_trailing_commas() -> None:
    assert generate_dataset.parse_moves(" c7:c6 , d7:d6 ,") == [("c7", "c6"), ("d7", "d6")]


@pytest.mark.parametrize("bad", ["g7", "g7:", ":g6", "", "g7-g6"])
def test_parse_moves_rejects_malformed_items(bad: str) -> None:
    with pytest.raises(ValueError):
        generate_dataset.parse_moves(bad)


def test_the_cli_restricts_the_funnel_to_the_moves_given() -> None:
    args = generate_dataset.parse_args(
        ["--funnel", "--moves", "d7:d6,e7:e6", "--plan-seed", "86,5", "--shared-board"]
    )
    assert args.moves == [("d7", "d6"), ("e7", "e6")]
    assert args.plan_seed == [86, 5]
    assert args.shared_board


def test_the_cli_defaults_to_the_trained_pool_and_per_slot_plans() -> None:
    args = generate_dataset.parse_args(["--funnel"])
    assert args.moves is None
    assert args.plan_seed is None
    assert not args.shared_board
    assert not args.square_task


def test_every_slot_holds_at_rest_for_the_hold_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0, rest_hold=2.0
    )
    assert [c.rest_hold for c in seen] == [2.0, 2.0]
    assert manifest["rest_hold"] == 2.0


@pytest.mark.parametrize(
    "argv",
    [
        ["--moves", "d7:d6"],
        ["--plan-seed", "3"],
        ["--rest-hold", "2"],
        ["--shared-board"],
        ["--square-task"],
        ["--piece-jitter", "0.006"],
        ["--funnel", "--piece-jitter", "-0.001"],
        ["--neighbours"],
        ["--funnel", "--neighbours", "--shared-board"],
        ["--funnel", "--near-probability", "0.5"],
        ["--funnel", "--far-max", "3"],
        ["--funnel", "--neighbours", "--near-probability", "1.5"],
        ["--funnel", "--neighbours", "--far-max", "-1"],
        ["--funnel", "--diverse", "--plan-seed", "3"],
        ["--funnel", "--single-task", "--square-task"],
        ["--funnel", "--moves", "d7:d6,e7:e6", "--plan-seed", "1,2,3"],
        ["--funnel", "--plan-seed", "1,2"],
        ["--start-spread", "0.2"],
        ["--funnel", "--start-rest-fraction", "0.3"],
        ["--funnel", "--start-spread", "-0.1"],
        ["--funnel", "--start-spread", "0.2", "--start-rest-fraction", "1.5"],
        ["--shade-jitter", "0.1"],
        ["--funnel", "--piece-scale-jitter", "-0.1"],
        ["--funnel", "--square-pitch-jitter", "0.6"],
        ["--look"],
    ],
)
def test_the_cli_refuses_options_it_would_otherwise_ignore(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert generate_dataset.main(argv) == 2
    assert capsys.readouterr().err


def test_pieces_stand_on_their_square_centres_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0
    )
    assert [c.offsets for c in seen] == [((0.0, 0.0),), ((0.0, 0.0),)]
    assert manifest["piece_jitter"] == 0.0
    assert manifest["piece_offsets"] == {}


def test_piece_jitter_moves_every_piece_of_every_slot_inside_the_radius(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")],
        3,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        board=pawns_position(["d7", "e7"]),
        piece_jitter=0.006,
    )
    offsets = [offset for call in seen for offset in call.offsets]
    assert all(0.0 < np.hypot(*offset) <= 0.006 for offset in offsets)
    assert len(set(offsets)) == len(offsets)
    assert manifest["piece_jitter"] == 0.006
    assert manifest["piece_offsets"] == {
        str(i): {
            square: list(offset) for square, offset in zip(("d7", "e7"), call.offsets, strict=True)
        }
        for i, call in enumerate(seen)
    }


def test_piece_jitter_is_reproducible_from_the_master_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    for root in ("a", "b"):
        (tmp_path / root).mkdir()
        generate_dataset.generate_funnel(
            [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path / root, 4, 30.0, piece_jitter=0.006
        )
    assert [c.offsets for c in seen[:2]] == [c.offsets for c in seen[2:]]


def test_the_cli_reads_the_piece_jitter_in_metres() -> None:
    assert (
        generate_dataset.parse_args(["--funnel", "--piece-jitter", "0.006"]).piece_jitter == 0.006
    )


def test_neighbours_lay_out_each_slot_on_its_own_random_board(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    knobs = NeighbourKnobs(near_probability=0.5, far_max=4)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 3, SampleKnobs(attempts=1), tmp_path, 7, 30.0, neighbours=knobs
    )
    expected = [
        random_board(
            "d7",
            "d6",
            knobs,
            np.random.default_rng([7, i, generate_dataset.NEIGHBOUR_STREAM]),
        )
        for i in range(3)
    ]
    assert [c.pieces for c in seen] == [
        tuple((p.square, p.piece_type.value, p.color.value) for p in board) for board in expected
    ]
    assert len({c.pieces for c in seen}) == 3
    assert manifest["neighbours"] == {"near_probability": 0.5, "far_max": 4}
    assert manifest["layouts"] == {
        str(i): [list(piece) for piece in c.pieces] for i, c in enumerate(seen)
    }


def test_neighbours_are_jittered_like_every_other_piece(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel(
        [("d7", "d6")],
        2,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        neighbours=NeighbourKnobs(),
        piece_jitter=0.006,
    )
    offsets = [offset for call in seen for offset in call.offsets]
    assert len(offsets) > 2
    assert all(0.0 < np.hypot(*offset) <= 0.006 for offset in offsets)


def test_without_neighbours_the_manifest_records_no_layouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 1, SampleKnobs(attempts=1), tmp_path, 0, 30.0
    )
    assert manifest["neighbours"] is None
    assert manifest["layouts"] == {}


def test_neighbours_and_a_fixed_board_are_refused_together(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        generate_dataset.generate_funnel(
            [("d7", "d6")],
            1,
            SampleKnobs(attempts=1),
            tmp_path,
            0,
            30.0,
            board=pawns_position(["d7"]),
            neighbours=NeighbourKnobs(),
        )


def test_the_cli_reads_the_neighbour_knobs() -> None:
    args = generate_dataset.parse_args(
        ["--funnel", "--neighbours", "--near-probability", "0.3", "--far-max", "5"]
    )
    assert (args.neighbours, args.near_probability, args.far_max) == (True, 0.3, 5)


def test_every_move_starts_at_rest_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0
    )
    assert [c.start_qpos for c in seen] == [None] * 4
    assert manifest["start"] is None
    assert manifest["start_poses"] == {}


def test_each_slot_starts_from_its_own_drawn_pose(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    knobs = StartKnobs(spread=0.2)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0, start=knobs
    )
    starts = [c.start_qpos for c in seen]
    assert all(start is not None for start in starts)
    assert len(set(starts)) == 4
    assert manifest["start"] == {"spread": 0.2, "rest_fraction": 0.0, "limit_margin": 0.05}
    assert manifest["start_poses"] == {str(i): list(s) for i, s in enumerate(starts) if s}


def test_start_poses_are_reproducible_from_the_master_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    knobs = StartKnobs(spread=0.2)
    for name, master_seed in (("a", 0), ("b", 0), ("c", 3)):
        root = tmp_path / name
        root.mkdir()
        generate_dataset.generate_funnel(
            [("d7", "d6")], 2, SampleKnobs(attempts=1), root, master_seed, 30.0, start=knobs
        )
    a, b, c = (tuple(x.start_qpos for x in seen[i : i + 2]) for i in (0, 2, 4))
    assert a == b
    assert a != c


def test_the_cli_reads_the_start_knobs() -> None:
    args = generate_dataset.parse_args(
        ["--funnel", "--start-spread", "0.2", "--start-rest-fraction", "0.3"]
    )
    assert args.start_spread == 0.2
    assert args.start_rest_fraction == 0.3


def test_every_slot_builds_the_nominal_scene_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0
    )
    for call in seen:
        assert call.square_pitch == DEFAULT_BOARD_POSE.square_pitch
        assert call.piece_scale == 1.0
        assert call.grasp_height == GRASP_HEIGHT
        assert call.appearance == DEFAULT_APPEARANCE
    assert manifest["variation"] is None
    assert manifest["variations"] == {}


def test_each_slot_draws_its_own_scene_variation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e6")],
        2,
        SampleKnobs(attempts=1),
        tmp_path,
        5,
        30.0,
        variation=VARIATION,
    )
    for index, call in enumerate(seen):
        drawn = sample_variation(
            VARIATION,
            np.random.default_rng([5, index, generate_dataset.VARIATION_STREAM]),
        )
        assert call.square_pitch == drawn.square_pitch
        assert call.piece_scale == drawn.piece_scale
        assert call.grasp_height == pytest.approx(drawn.piece_scale * GRASP_HEIGHT)
        assert call.appearance == drawn.appearance
        recorded = manifest["variations"][str(index)]
        assert recorded["square_pitch"] == drawn.square_pitch
        assert recorded["piece_scale"] == drawn.piece_scale
        assert recorded["appearance"]["light_square_rgba"] == list(
            drawn.appearance.light_square_rgba
        )
    assert len({call.piece_scale for call in seen}) == len(seen)
    assert manifest["variation"] == {
        "square_pitch": 0.05,
        "piece_scale": 0.07,
        "shade": 0.10,
        "tint": 0.03,
    }


def test_a_varied_board_keeps_its_jittered_placement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel(
        [("d7", "d6")],
        1,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        board_xy_jitter=0.02,
        variation=VARIATION,
    )
    jittered = generate_dataset.sample_board_pose(np.random.default_rng([0, 0]), xy_jitter=0.02)
    assert seen[0].board_xy == (jittered.x, jittered.y)
    assert seen[0].square_pitch != DEFAULT_BOARD_POSE.square_pitch


def test_the_cli_draws_the_scene_variation_it_is_given() -> None:
    args = generate_dataset.parse_args(
        [
            "--funnel",
            "--square-pitch-jitter",
            "0.05",
            "--piece-scale-jitter",
            "0.07",
            "--shade-jitter",
            "0.1",
            "--tint-jitter",
            "0.03",
        ]
    )
    assert generate_dataset.variation_knobs(args) == VARIATION


def test_the_cli_varies_nothing_by_default() -> None:
    assert generate_dataset.variation_knobs(generate_dataset.parse_args(["--funnel"])) is None


def _record_look_draws(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    draws: list[dict[str, object]] = []

    def fake_draw(
        *args: object, scale: float = 1.0, ignore: int | None = None
    ) -> tuple[float, ...]:
        source, target, rng = args[3], args[4], args[6]
        assert isinstance(rng, np.random.Generator)
        draws.append({"move": f"{source}{target}", "ignore": ignore, "scale": scale})
        return (float(rng.uniform()), 0.0, 0.0, 0.0, 1.0 if ignore is not None else 0.0)

    monkeypatch.setattr(generate_dataset, "draw_look_qpos", fake_draw)
    return draws


def test_every_slot_moves_without_looks_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0
    )
    assert all(c.look_start is None and c.look_end is None for c in seen)
    assert manifest["look"] is None
    assert manifest["look_poses"] == {}


def test_each_slot_looks_at_its_move_before_and_after_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    draws = _record_look_draws(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6"), ("e7", "e5")],
        2,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        look=LookKnobs(),
    )
    assert [d["move"] for d in draws] == ["d7d6", "d7d6", "e7e5", "e7e5"] * 2
    # The start look sees the pawn where it stands; the end look lets it through on its source.
    assert [d["ignore"] is None for d in draws] == [True, False] * 4
    for index, call in enumerate(seen):
        assert call.look_start is not None and call.look_start[4] == 0.0
        assert call.look_end is not None and call.look_end[4] == 1.0
        recorded = manifest["look_poses"][str(index)]
        assert recorded == {"start": list(call.look_start), "end": list(call.look_end)}
    assert len({c.look_start for c in seen}) == len(seen)
    assert manifest["look"]["min_visible"] == LookKnobs().min_visible


def test_the_looks_check_visibility_at_the_slots_piece_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    draws = _record_look_draws(monkeypatch)
    generate_dataset.generate_funnel(
        [("d7", "d6")],
        1,
        SampleKnobs(attempts=1),
        tmp_path,
        0,
        30.0,
        look=LookKnobs(),
        variation=VARIATION,
    )
    assert draws[0]["scale"] == seen[0].piece_scale != 1.0


def test_a_slot_whose_move_cannot_be_looked_at_is_logged_as_a_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)

    def no_view(*_args: object, **_kwargs: object) -> tuple[float, ...]:
        raise LookInfeasible("no view")

    monkeypatch.setattr(generate_dataset, "draw_look_qpos", no_view)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0, look=LookKnobs()
    )
    assert seen == []
    assert manifest["kept"] == 0
    assert manifest["reason_totals"] == {"look_infeasible": 2}


def test_the_cli_looks_at_every_move_when_asked() -> None:
    args = generate_dataset.parse_args(["--funnel", "--look"])
    assert args.look


def _held_episode() -> Episode:
    states = np.zeros((1, 6))
    execution = ExecutionResult(
        states=states,
        actions=states.copy(),
        phases=(Phase.HOLD,),
        phase_boundaries={Phase.HOLD: (0, 0)},
        grasped=True,
        placed=True,
        final_square="d6",
        abort_reason=None,
        diagnostics=ExecutionDiagnostics(0.0, 0.0, 1, 1, 0.0),
    )
    frames = [
        Frame({}, np.zeros(6), np.full(6, 0.3), i / 30.0, i, i, phase)
        for i, phase in enumerate((Phase.SURVEY_START, Phase.APPROACH, Phase.HOLD))
    ]
    move = MoveSpec(source="d7", target="d6", piece_type=PieceType.PAWN)
    return Episode(move, "move the pawn from d7 to d6", frames, execution, "test", fps=30.0)


def test_serialized_episodes_carry_only_the_labels_asked_for() -> None:
    episode = _held_episode()
    plain = generate_dataset.label_episode(episode, start_flag=False, done_label=False)
    assert plain is episode
    both = generate_dataset.label_episode(episode, start_flag=True, done_label=True)
    assert [f.state.shape for f in both.frames] == [(7,)] * 3
    assert [float(f.action[-1]) for f in both.frames] == [0.0, 0.0, 1.0]


def test_the_cli_serializes_the_done_label_when_asked() -> None:
    assert generate_dataset.parse_args(["--funnel", "--done-label"]).done_label
    assert not generate_dataset.parse_args(["--funnel"]).done_label


def test_a_spool_keeps_only_each_shards_newest_captures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def keep_everything(
        self: EpisodeRunner, move: MoveSpec, knobs: SampleKnobs, **_: object
    ) -> FunnelOutcome:
        return FunnelOutcome(episode=_held_episode(), attempts=())

    monkeypatch.setattr(generate_dataset.EpisodeRunner, "run_funnel", keep_everything)
    generate_dataset.generate_funnel(
        [("d7", "d6")], 6, SampleKnobs(attempts=1), tmp_path, 0, 10.0, spool_keep=2
    )
    assert sorted(path.name for path in tmp_path.glob("ep-*")) == ["ep-0004", "ep-0005"]


def test_the_cli_spools_only_with_the_funnel() -> None:
    assert generate_dataset.parse_args(["--funnel", "--spool-keep", "50"]).spool_keep == 50
    assert generate_dataset.parse_args(["--funnel"]).spool_keep is None
    assert generate_dataset.main(["--spool-keep", "50"]) == 2
