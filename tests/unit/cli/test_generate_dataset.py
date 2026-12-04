from pathlib import Path

import pytest

from vla_chess.cli import generate_dataset
from vla_chess.control.planner import MoveSpec
from vla_chess.control.sampling import SampleKnobs
from vla_chess.dataset.episode import FunnelOutcome


def _record_funnel_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, int, int | None, float]]:
    seen: list[tuple[str, int, int | None, float]] = []

    def fake_run_funnel(
        self: object,
        move: MoveSpec,
        knobs: SampleKnobs,
        *,
        base_seed: int = 0,
        plan_seed: int | None = None,
        rest_hold: float = 0.0,
        **_: object,
    ) -> FunnelOutcome:
        seen.append((f"{move.source}{move.target}", base_seed, plan_seed, rest_hold))
        return FunnelOutcome(episode=None, attempts=())

    monkeypatch.setattr(generate_dataset.EpisodeRunner, "run_funnel", fake_run_funnel)
    return seen


def test_every_slot_plans_from_its_own_seed_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel([("d7", "d6")], 3, SampleKnobs(attempts=2), tmp_path, 0, 30.0)
    assert seen == [("d7d6", 0, None, 0.0), ("d7d6", 2, None, 0.0), ("d7d6", 4, None, 0.0)]


def test_a_plan_seed_is_shared_by_every_slot_while_the_base_seeds_differ(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    generate_dataset.generate_funnel(
        [("d7", "d6")], 3, SampleKnobs(attempts=2), tmp_path, 0, 30.0, plan_seed=11
    )
    assert seen == [("d7d6", 0, 11, 0.0), ("d7d6", 2, 11, 0.0), ("d7d6", 4, 11, 0.0)]


def test_parse_moves_reads_source_target_pairs_in_order() -> None:
    assert generate_dataset.parse_moves("g7:g6,d6:d5") == [("g7", "g6"), ("d6", "d5")]


def test_parse_moves_tolerates_whitespace_and_trailing_commas() -> None:
    assert generate_dataset.parse_moves(" c7:c6 , d7:d6 ,") == [("c7", "c6"), ("d7", "d6")]


@pytest.mark.parametrize("bad", ["g7", "g7:", ":g6", "", "g7-g6"])
def test_parse_moves_rejects_malformed_items(bad: str) -> None:
    with pytest.raises(ValueError):
        generate_dataset.parse_moves(bad)


def test_the_cli_restricts_the_funnel_to_the_moves_given() -> None:
    args = generate_dataset.parse_args(["--funnel", "--moves", "d7:d6", "--plan-seed", "5"])
    assert args.moves == [("d7", "d6")]
    assert args.plan_seed == 5


def test_the_cli_defaults_to_the_trained_pool_and_per_slot_plans() -> None:
    args = generate_dataset.parse_args(["--funnel"])
    assert args.moves is None
    assert args.plan_seed is None


def test_every_slot_holds_at_rest_for_the_hold_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _record_funnel_calls(monkeypatch)
    manifest = generate_dataset.generate_funnel(
        [("d7", "d6")], 2, SampleKnobs(attempts=1), tmp_path, 0, 30.0, rest_hold=2.0
    )
    assert [hold for *_, hold in seen] == [2.0, 2.0]
    assert manifest["rest_hold"] == 2.0


@pytest.mark.parametrize(
    "argv",
    [
        ["--moves", "d7:d6"],
        ["--plan-seed", "3"],
        ["--rest-hold", "2"],
        ["--funnel", "--diverse", "--plan-seed", "3"],
    ],
)
def test_the_cli_refuses_options_it_would_otherwise_ignore(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert generate_dataset.main(argv) == 2
    assert capsys.readouterr().err
