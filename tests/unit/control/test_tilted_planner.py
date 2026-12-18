from dataclasses import replace

import numpy as np
import pytest

from vla_chess.control.planner import MoveSpec, Phase, Plan, plan_tilted_move
from vla_chess.grasp.solver import GRASP_HEIGHT, VerticalGraspSolver
from vla_chess.sim.positions import single_pawn_position
from vla_chess.sim.scene import (
    BIRDS_EYE_ARM_QPOS,
    DEFAULT_BOARD_POSE,
    PieceType,
    SceneDescription,
    SceneIndex,
    build_scene,
    make_data,
)

MOVE = MoveSpec(source="d7", target="d6", piece_type=PieceType.PAWN)


@pytest.fixture(scope="module")
def scene() -> tuple[object, SceneIndex]:
    description = SceneDescription(
        board_pose=DEFAULT_BOARD_POSE,
        pieces=single_pawn_position(MOVE.source),
        arm_qpos=BIRDS_EYE_ARM_QPOS,
    )
    return build_scene(description)


def _plan(scene: tuple[object, SceneIndex], **kwargs: object) -> Plan:
    model, index = scene
    data = make_data(model, index)
    solver = VerticalGraspSolver(model, data, index)
    plan, _ = plan_tilted_move(MOVE, model, data, index, solver, np.random.default_rng(0), **kwargs)
    return plan


def _grasp(plan: Plan) -> np.ndarray:
    (waypoint,) = [w for w in plan.waypoints if w.phase is Phase.GRASP]
    assert waypoint.position is not None
    return np.asarray(waypoint.position)


def test_the_grasp_sits_over_the_source_square_by_default(
    scene: tuple[object, SceneIndex],
) -> None:
    _, index = scene
    centre = index.board.square_to_world(MOVE.source, index.board_pose)
    grasp = _grasp(_plan(scene))
    np.testing.assert_allclose(grasp[:2], centre[:2], atol=1e-9)
    assert grasp[2] == pytest.approx(index.board.surface_height + GRASP_HEIGHT)


def test_a_grasp_point_moves_the_grasp_off_the_square_centre(
    scene: tuple[object, SceneIndex],
) -> None:
    _, index = scene
    centre = index.board.square_to_world(MOVE.source, index.board_pose)
    point = (float(centre[0]) + 0.006, float(centre[1]) - 0.004)
    grasp = _grasp(_plan(scene, grasp_xy=point))
    np.testing.assert_allclose(grasp[:2], point, atol=1e-9)
    assert grasp[2] == pytest.approx(index.board.surface_height + GRASP_HEIGHT)


def test_the_grasp_anchor_is_solved_toward_a_preferred_configuration(
    scene: tuple[object, SceneIndex],
) -> None:
    survey = _plan(scene)
    # The same reach with the wrist turned half a revolution: the anchor follows the preference
    # rather than the survey pose, so the approach does not spin the wrist back.
    turned = (*survey.hover_source_qpos[:4], survey.hover_source_qpos[4] + np.pi)
    preferred = _plan(scene, grasp_prefer=turned)
    roll_gap = abs(preferred.hover_source_qpos[4] - turned[4])
    assert roll_gap < abs(survey.hover_source_qpos[4] - turned[4])


START = (*(v + 0.1 for v in BIRDS_EYE_ARM_QPOS[:4]), BIRDS_EYE_ARM_QPOS[4])


def _plan_move(scene: tuple[object, SceneIndex], move: MoveSpec) -> Plan:
    model, index = scene
    data = make_data(model, index)
    solver = VerticalGraspSolver(model, data, index)
    plan, _ = plan_tilted_move(move, model, data, index, solver, np.random.default_rng(0))
    return plan


def test_a_move_begins_at_rest_by_default(scene: tuple[object, SceneIndex]) -> None:
    first = _plan_move(scene, MOVE).waypoints[0]
    assert first.phase is Phase.SURVEY_START
    assert first.qpos == MOVE.survey_qpos


def test_a_move_begins_from_its_start_pose_and_ends_at_rest(
    scene: tuple[object, SceneIndex],
) -> None:
    plan = _plan_move(scene, replace(MOVE, start_qpos=START))
    assert plan.waypoints[0].phase is Phase.SURVEY_START
    assert plan.waypoints[0].qpos == START
    assert plan.waypoints[-1].phase is Phase.SURVEY_END
    assert plan.waypoints[-1].qpos == MOVE.survey_qpos


def test_the_start_pose_leaves_the_grasp_untouched(scene: tuple[object, SceneIndex]) -> None:
    rest = _plan_move(scene, MOVE)
    started = _plan_move(scene, replace(MOVE, start_qpos=START))
    assert started.hover_source_qpos == rest.hover_source_qpos
    np.testing.assert_allclose(_grasp(started), _grasp(rest))


LOOK_START = (0.15, -1.10, 0.55, 1.57, -1.52)
LOOK_END = (0.10, -1.05, 0.50, 1.55, -1.50)


def test_a_move_with_a_look_turns_through_it_into_the_approach(
    scene: tuple[object, SceneIndex],
) -> None:
    move = replace(MOVE, look_start_qpos=LOOK_START)
    waypoints = _plan_move(scene, move).waypoints
    assert [w.phase for w in waypoints[:3]] == [Phase.SURVEY_START, Phase.LOOK, Phase.APPROACH]
    turn, approach = waypoints[1:3]
    assert turn.qpos == LOOK_START
    assert turn.duration == move.look_duration
    assert approach.lead == move.blend


def test_a_look_dwell_holds_the_look_and_the_approach_starts_from_rest(
    scene: tuple[object, SceneIndex],
) -> None:
    move = replace(MOVE, look_start_qpos=LOOK_START, look_dwell=0.5)
    waypoints = _plan_move(scene, move).waypoints
    assert [w.phase for w in waypoints[:4]] == [
        Phase.SURVEY_START,
        Phase.LOOK,
        Phase.LOOK,
        Phase.APPROACH,
    ]
    assert waypoints[2].qpos == LOOK_START and waypoints[2].duration == 0.5
    assert waypoints[3].lead == 0.0


def test_free_space_legs_flow_into_each_other_and_contact_legs_start_from_rest(
    scene: tuple[object, SceneIndex],
) -> None:
    plan = _plan_move(scene, replace(MOVE, look_start_qpos=LOOK_START, look_end_qpos=LOOK_END))
    leads = {w.phase: w.lead for w in plan.waypoints if w.phase is not Phase.LOOK}
    blended = {Phase.APPROACH, Phase.DESCEND, Phase.TRANSPORT, Phase.PLACE, Phase.SURVEY_END}
    assert {phase for phase, lead in leads.items() if lead == MOVE.blend} == blended
    assert all(lead == 0.0 for phase, lead in leads.items() if phase not in blended)


def test_no_blend_flies_every_leg_from_rest(scene: tuple[object, SceneIndex]) -> None:
    plan = _plan_move(scene, replace(MOVE, look_start_qpos=LOOK_START, blend=0.0))
    assert all(w.lead == 0.0 for w in plan.waypoints)


def test_a_move_with_an_end_look_returns_to_it_rather_than_to_rest(
    scene: tuple[object, SceneIndex],
) -> None:
    plan = _plan_move(scene, replace(MOVE, look_start_qpos=LOOK_START, look_end_qpos=LOOK_END))
    assert plan.waypoints[-1].phase is Phase.SURVEY_END
    assert plan.waypoints[-1].qpos == LOOK_END


def test_a_move_without_looks_has_no_look_leg(scene: tuple[object, SceneIndex]) -> None:
    assert Phase.LOOK not in {w.phase for w in _plan_move(scene, MOVE).waypoints}


def test_the_grasp_roll_is_chosen_from_the_look_the_approach_leaves(
    scene: tuple[object, SceneIndex],
) -> None:
    turned_look = (*LOOK_START[:4], LOOK_START[4] + np.pi)
    plan = _plan_move(scene, replace(MOVE, look_start_qpos=turned_look))
    rest = _plan_move(scene, MOVE)
    assert abs(plan.hover_source_qpos[4] - turned_look[4]) < abs(
        rest.hover_source_qpos[4] - turned_look[4]
    )


def test_a_look_leg_must_take_time() -> None:
    with pytest.raises(ValueError, match="look_duration"):
        replace(MOVE, look_duration=0.0)


@pytest.mark.parametrize("field", ["look_dwell", "blend"])
def test_a_dwell_or_blend_cannot_be_negative(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        replace(MOVE, **{field: -0.1})
