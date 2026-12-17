import mujoco
import numpy as np
import pytest

from vla_chess.control.planner import MoveSpec
from vla_chess.dataset.episode import move_scene_description
from vla_chess.grasp.look import (
    LookInfeasible,
    LookView,
    camera_pose,
    solve_look,
    square_visibility,
)
from vla_chess.grasp.solver import joint_limits
from vla_chess.sim.positions import single_pawn_position
from vla_chess.sim.scene import (
    BIRDS_EYE_ARM_QPOS,
    DEFAULT_BOARD_POSE,
    GRIPPER_BODY_NAME,
    PieceType,
    SceneIndex,
    build_scene,
    make_data,
)


def _scene(source: str, target: str) -> tuple[mujoco.MjModel, SceneIndex, mujoco.MjData]:
    move = MoveSpec(source=source, target=target, piece_type=PieceType.PAWN)
    description = move_scene_description(
        move, single_pawn_position(source), DEFAULT_BOARD_POSE, BIRDS_EYE_ARM_QPOS
    )
    model, index = build_scene(description)
    return model, index, make_data(model, index)


def _between(index: SceneIndex, source: str, target: str, height: float) -> np.ndarray:
    a = np.asarray(index.board.square_to_world(source, index.board_pose))
    b = np.asarray(index.board.square_to_world(target, index.board_pose))
    return (a + b) / 2.0 + np.array([0.0, 0.0, height])


def _view(index: SceneIndex, source: str = "d7", target: str = "d6") -> LookView:
    aim = _between(index, source, target, 0.015)
    return LookView(aim=(aim[0], aim[1], aim[2]), pitch_deg=75.0, distance=0.20, image_v=0.3)


class TestSolveLook:
    def test_the_aim_lands_on_the_centre_column_at_the_asked_height(self) -> None:
        model, index, data = _scene("d7", "d6")
        view = _view(index)
        qpos = solve_look(model, data, index, view)
        position, rotation, tan_half = camera_pose(model, data, index, qpos)
        relative = rotation.T @ (np.asarray(view.aim) - position)
        depth = -relative[2]
        assert relative[0] / depth / tan_half == pytest.approx(0.0, abs=0.02)
        assert relative[1] / depth / tan_half == pytest.approx(0.3, abs=0.02)
        assert np.linalg.norm(np.asarray(view.aim) - position) == pytest.approx(0.20, abs=0.005)
        forward = -rotation[:, 2]
        assert np.degrees(np.arcsin(-forward[2])) == pytest.approx(75.0, abs=2.0)
        assert abs(np.degrees(np.arcsin(rotation[2, 0]))) < 2.0

    def test_the_pose_stays_inside_the_joint_limits(self) -> None:
        model, index, data = _scene("c5", "b4")
        qpos = np.asarray(solve_look(model, data, index, _view(index, "c5", "b4")))
        lo, hi = joint_limits(model, index)
        assert np.all(qpos >= lo) and np.all(qpos <= hi)

    def test_solving_leaves_the_state_untouched(self) -> None:
        model, index, data = _scene("d7", "d6")
        before = data.qpos.copy()
        solve_look(model, data, index, _view(index))
        np.testing.assert_array_equal(data.qpos, before)

    def test_a_view_the_arm_cannot_take_is_refused(self) -> None:
        model, index, data = _scene("d7", "d6")
        far = LookView(aim=_view(index).aim, pitch_deg=75.0, distance=0.8, image_v=0.5)
        with pytest.raises(LookInfeasible):
            solve_look(model, data, index, far)

    def test_a_view_must_aim_inside_the_image(self) -> None:
        with pytest.raises(ValueError, match="image_v"):
            LookView(aim=(0.3, 0.0, 0.02), pitch_deg=75.0, distance=0.2, image_v=1.2)


class TestSquareVisibility:
    # At rest the jaws hide a pawn on e7 almost entirely; looking over the move uncovers it.
    def test_the_jaws_hide_e7_at_rest_and_a_look_uncovers_it(self) -> None:
        model, index, data = _scene("e7", "e6")
        assert square_visibility(model, data, index, "e7", BIRDS_EYE_ARM_QPOS) < 0.2
        qpos = solve_look(model, data, index, _view(index, "e7", "e6"))
        assert square_visibility(model, data, index, "e7", qpos) >= 0.9

    def test_an_empty_square_in_view_is_seen(self) -> None:
        model, index, data = _scene("d7", "d6")
        qpos = solve_look(model, data, index, _view(index))
        assert square_visibility(model, data, index, "d6", qpos) >= 0.9

    def test_a_square_behind_the_camera_is_not_seen(self) -> None:
        model, index, data = _scene("d7", "d6")
        qpos = solve_look(model, data, index, _view(index))
        assert square_visibility(model, data, index, "d1", qpos) < 0.5

    # At rest the fixed jaw, part of the gripper body, is what hides e7.
    def test_an_ignored_body_does_not_hide_what_is_behind_it(self) -> None:
        model, index, data = _scene("e7", "e6")
        gripper = model.body(GRIPPER_BODY_NAME).id
        assert square_visibility(model, data, index, "e7", BIRDS_EYE_ARM_QPOS) < 0.2
        assert square_visibility(
            model, data, index, "e7", BIRDS_EYE_ARM_QPOS, ignore=gripper
        ) == pytest.approx(1.0)

    def test_solving_visibility_leaves_the_state_untouched(self) -> None:
        model, index, data = _scene("d7", "d6")
        before = data.qpos.copy()
        square_visibility(model, data, index, "d7", BIRDS_EYE_ARM_QPOS)
        np.testing.assert_array_equal(data.qpos, before)
