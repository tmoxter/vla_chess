import pytest

from vla_chess.analysis.plan_seeds import (
    PlanSeedCriteria,
    PlanSeedScore,
    choose_plan_seeds,
    passes,
    pick_plan_seed,
    score_plan_seed,
)


def _score(
    seed: int,
    *,
    succeeded: bool = True,
    grasp_roll_deg: float = -90.0,
    roll_travel_deg: float = 1.0,
    shove_mm: float = 1.0,
    final_mm: float = 1.0,
) -> PlanSeedScore:
    return PlanSeedScore(
        seed=seed,
        succeeded=succeeded,
        grasp_roll_deg=grasp_roll_deg,
        roll_travel_deg=roll_travel_deg,
        shove_mm=shove_mm,
        final_mm=final_mm,
    )


CRITERIA = PlanSeedCriteria(max_roll_travel_deg=15.0, max_shove_mm=2.0, max_final_mm=3.0)


def test_a_clean_successful_plan_passes() -> None:
    assert passes(_score(1), CRITERIA)


@pytest.mark.parametrize(
    "score",
    [
        _score(1, succeeded=False),
        _score(1, roll_travel_deg=15.5),
        _score(1, shove_mm=2.1),
        _score(1, final_mm=3.2),
    ],
)
def test_a_plan_failing_any_criterion_does_not_pass(score: PlanSeedScore) -> None:
    assert not passes(score, CRITERIA)


def test_an_infeasible_seed_never_passes() -> None:
    assert not passes(PlanSeedScore.infeasible(7), CRITERIA)


def test_the_passing_seed_nearest_the_rest_roll_is_picked() -> None:
    scores = [
        _score(1, grasp_roll_deg=-130.0),
        _score(2, grasp_roll_deg=-92.0),
        _score(3, grasp_roll_deg=-86.0, shove_mm=5.0),
        _score(4, grasp_roll_deg=-70.0),
    ]
    picked = pick_plan_seed(scores, CRITERIA, rest_roll_deg=-87.0)
    assert picked is not None and picked.seed == 2


def test_no_seed_is_picked_when_none_passes() -> None:
    assert pick_plan_seed([_score(1, final_mm=9.0)], CRITERIA, rest_roll_deg=-87.0) is None


def test_seeds_are_chosen_per_move_in_move_order() -> None:
    scores = {
        ("e7", "e6"): [_score(5, grasp_roll_deg=-80.0), _score(6, grasp_roll_deg=-88.0)],
        ("d7", "d6"): [_score(86, grasp_roll_deg=-93.0)],
    }
    chosen = choose_plan_seeds([("d7", "d6"), ("e7", "e6")], scores, CRITERIA, -87.0)
    assert [s.seed for s in chosen] == [86, 6]


def test_choosing_names_every_move_without_a_passing_seed() -> None:
    scores = {
        ("d7", "d6"): [_score(86)],
        ("a6", "a5"): [_score(1, succeeded=False)],
        ("c5", "c4"): [],
    }
    with pytest.raises(ValueError, match="a6->a5, c5->c4"):
        choose_plan_seeds([("d7", "d6"), ("a6", "a5"), ("c5", "c4")], scores, CRITERIA, -87.0)


@pytest.mark.slow
def test_the_known_d7d6_seed_scores_as_a_clean_plan() -> None:
    score = score_plan_seed("d7", "d6", 86, rest_hold=2.0)
    assert passes(score, CRITERIA)
    assert score.grasp_roll_deg == pytest.approx(-93.0, abs=3.0)
