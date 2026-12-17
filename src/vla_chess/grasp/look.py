from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import mujoco
import numpy as np
import numpy.typing as npt

from vla_chess.grasp.solver import joint_limits
from vla_chess.sim.scene import ARM_JOINT_NAMES, BIRDS_EYE_ARM_QPOS, VISUAL_GROUP, SceneIndex

ArmQpos = tuple[float, float, float, float, float]

# How close to each joint limit a look pose may come, radians.
LOOK_LIMIT_MARGIN: Final = 0.05
# Weight pulling the solution toward the preferred configuration, per radian: small enough to
# leave the view terms exact, large enough to pick one of the arm's equivalent postures.
POSTURE_WEIGHT: Final = 0.02
# Accepted residuals of a solved view: image coordinates, metres and degrees.
IMAGE_TOLERANCE: Final = 0.02
DISTANCE_TOLERANCE: Final = 0.005
ANGLE_TOLERANCE_DEG: Final = 2.0
MAX_ITERATIONS: Final = 200

# The column a square is checked for visibility along: sample heights above the board surface
# and a ring around the square's centre, metres for the nominal piece set, covering the body of
# a pawn standing there. The pawn's head is left out: a column that shows the stem shows a pawn.
VISIBILITY_HEIGHTS: Final = (0.004, 0.012, 0.020, 0.028, 0.036)
VISIBILITY_RING_RADIUS: Final = 0.004
VISIBILITY_RING_POINTS: Final = 6
# Share of the half field of view a sample may sit at and still count as in frame.
FRAME_MARGIN: Final = 0.95


class LookInfeasible(Exception):
    """No arm configuration takes the asked view within tolerance."""


@dataclass(frozen=True)
class LookView:
    """A view of the board from the wrist camera.

    Attributes:
        aim: World point the camera looks at, metres.
        pitch_deg: How far the view direction points below the horizontal, degrees.
        distance: Distance from the camera to the aim, metres.
        image_v: Where the aim sits in the image: -1 at the bottom edge, 0 at the centre, 1 at
            the top edge, always on the centre column.
    """

    aim: tuple[float, float, float]
    pitch_deg: float
    distance: float
    image_v: float

    def __post_init__(self) -> None:
        """Reject a view that cannot be taken by any camera.

        Raises:
            ValueError: If the aim falls outside the image, the distance is not positive, or the
                pitch leaves [0, 90] degrees.
        """
        if not -1.0 < self.image_v < 1.0:
            raise ValueError(f"image_v must lie inside the image, (-1, 1), got {self.image_v}")
        if self.distance <= 0.0:
            raise ValueError(f"distance must be positive, got {self.distance}")
        if not 0.0 <= self.pitch_deg <= 90.0:
            raise ValueError(f"pitch_deg must lie in [0, 90], got {self.pitch_deg}")


def camera_pose(
    model: mujoco.MjModel, data: mujoco.MjData, index: SceneIndex, qpos: ArmQpos
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Place the wrist camera for an arm configuration, without touching the given state.

    Args:
        model: Scene model.
        data: State whose pieces stay where they are; only a copy is posed.
        index: Name-to-id lookup for the scene.
        qpos: Arm joint angles in `ARM_JOINT_NAMES` order, radians.

    Returns:
        The camera's world position, its world rotation (columns: image right, image up, and
        backward along the view), and the tangent of half its vertical field of view.
    """
    scratch = _posed(model, data, index, np.asarray(qpos, dtype=np.float64))
    camera = index.wrist_camera_id
    rotation = scratch.cam_xmat[camera].reshape(3, 3).copy()
    tan_half = float(np.tan(np.radians(model.cam_fovy[camera]) / 2.0))
    return scratch.cam_xpos[camera].copy(), rotation, tan_half


def solve_look(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    index: SceneIndex,
    view: LookView,
    prefer: ArmQpos = BIRDS_EYE_ARM_QPOS,
) -> ArmQpos:
    """Find the arm configuration that takes a view, with the camera's horizon level.

    Args:
        model: Scene model.
        data: State whose pieces stay where they are; it is not modified.
        index: Name-to-id lookup for the scene.
        view: The view to take.
        prefer: Configuration the search starts from and stays nearest to.

    Returns:
        Arm joint angles in `ARM_JOINT_NAMES` order, radians, inside the joint limits.

    Raises:
        LookInfeasible: If the best configuration found misses the view by more than the
            tolerances.
    """
    lo, hi = joint_limits(model, index)
    lo, hi = lo + LOOK_LIMIT_MARGIN, hi - LOOK_LIMIT_MARGIN
    home = np.asarray(prefer, dtype=np.float64)
    scratch = _posed(model, data, index, home)
    aim = np.asarray(view.aim, dtype=np.float64)

    def view_error(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        _pose_into(model, scratch, index, q)
        return _view_error(model, scratch, index, aim, view)

    def residual(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.concatenate([_scaled(view_error(q)), POSTURE_WEIGHT * (q - home)])

    q = np.clip(home, lo, hi)
    r = residual(q)
    damping = 1e-3
    for _ in range(MAX_ITERATIONS):
        jacobian = np.empty((r.size, q.size))
        for j in range(q.size):
            step = np.zeros_like(q)
            step[j] = 1e-6
            jacobian[:, j] = (residual(q + step) - r) / 1e-6
        candidate = q + _bounded_step(jacobian, r, damping, q, lo, hi)
        r_candidate = residual(candidate)
        if r_candidate @ r_candidate < r @ r:
            converged = np.max(np.abs(candidate - q)) < 1e-8
            q, r, damping = candidate, r_candidate, max(damping / 3.0, 1e-9)
            if converged:
                break
        else:
            damping *= 5.0
            if damping > 1e6:
                break
    error = view_error(q)
    if not _within_tolerance(error):
        raise LookInfeasible(
            f"best pose misses the view by image ({error[0]:.3f}, {error[1]:.3f}), "
            f"{error[2] * 1000:.1f} mm, pitch {error[3]:.1f} deg, horizon {error[4]:.1f} deg"
        )
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4]))


def _bounded_step(
    jacobian: npt.NDArray[np.float64],
    residual: npt.NDArray[np.float64],
    damping: float,
    q: npt.NDArray[np.float64],
    lo: npt.NDArray[np.float64],
    hi: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Take one damped least-squares step that stays inside the joint limits.

    A joint resting on a limit that the step would push further out is held there and the
    step is re-solved over the others, so the search slides along the limit rather than
    stalling against it.

    Returns:
        The step to add to `q`, already clipped to the limits.
    """
    free = np.ones(q.size, dtype=bool)
    for _ in range(q.size):
        step = np.zeros_like(q)
        a = jacobian[:, free]
        step[free] = -np.linalg.solve(a.T @ a + damping * np.eye(int(free.sum())), a.T @ residual)
        pushing_out = ((q <= lo + 1e-12) & (step < 0.0)) | ((q >= hi - 1e-12) & (step > 0.0))
        if not np.any(pushing_out & free):
            break
        free &= ~pushing_out
        if not np.any(free):
            return np.zeros_like(q)
    return np.clip(q + step, lo, hi) - q


def square_visibility(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    index: SceneIndex,
    square: str,
    qpos: ArmQpos,
    *,
    scale: float = 1.0,
    ignore: int | None = None,
) -> float:
    """Measure how much of a pawn-sized column on a square the wrist camera sees.

    Rays are cast from the camera to sample points on the column, against what the camera draws.
    A point counts as seen when it is in frame and the ray reaches it, or first strikes the piece
    standing on the square.

    Args:
        model: Scene model.
        data: State whose pieces stay where they are; it is not modified.
        index: Name-to-id lookup for the scene.
        square: Square to check, e.g. "d6".
        qpos: Arm configuration to look from, `ARM_JOINT_NAMES` order, radians.
        scale: Size of the piece set; the column scales with it.
        ignore: Body the rays pass through, e.g. a piece that will have moved away.

    Returns:
        Fraction of the column's sample points seen, in [0, 1].
    """
    scratch = _posed(model, data, index, np.asarray(qpos, dtype=np.float64))
    camera = index.wrist_camera_id
    origin = scratch.cam_xpos[camera].copy()
    rotation = scratch.cam_xmat[camera].reshape(3, 3)
    tan_half = float(np.tan(np.radians(model.cam_fovy[camera]) / 2.0)) * FRAME_MARGIN
    base = np.asarray(index.board.square_to_world(square, index.board_pose), dtype=np.float64)
    owner = index.piece_body_id.get(square)
    drawn = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
    drawn[: VISUAL_GROUP + 1] = 1
    hit_geom = np.array([-1], dtype=np.int32)
    seen = 0
    points = _column(base, scale)
    for point in points:
        relative = rotation.T @ (point - origin)
        depth = -relative[2]
        if depth <= 0.0 or max(abs(relative[0]), abs(relative[1])) > tan_half * depth:
            continue
        ray = point - origin
        length = float(np.linalg.norm(ray))
        hit = mujoco.mj_ray(
            model,
            scratch,
            origin,
            ray / length,
            drawn,
            1,
            -1 if ignore is None else ignore,
            hit_geom,
        )
        struck_owner = hit_geom[0] >= 0 and int(model.geom_bodyid[hit_geom[0]]) == owner
        if hit < 0.0 or hit >= length - 1e-4 or struck_owner:
            seen += 1
    return seen / len(points)


def _column(base: npt.NDArray[np.float64], scale: float) -> list[npt.NDArray[np.float64]]:
    """Lay out the sample points of a square's visibility column."""
    angles = np.linspace(0.0, 2.0 * np.pi, VISIBILITY_RING_POINTS, endpoint=False)
    offsets = [(0.0, 0.0)] + [
        (VISIBILITY_RING_RADIUS * float(np.cos(a)), VISIBILITY_RING_RADIUS * float(np.sin(a)))
        for a in angles
    ]
    return [
        base + scale * np.array([dx, dy, height])
        for height in VISIBILITY_HEIGHTS
        for dx, dy in offsets
    ]


def _view_error(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    index: SceneIndex,
    aim: npt.NDArray[np.float64],
    view: LookView,
) -> npt.NDArray[np.float64]:
    """Measure how far a posed camera misses a view.

    Returns:
        Horizontal and vertical image offsets of the aim from where the view puts it, the
        distance error in metres, and the pitch and horizon-roll errors in degrees.
    """
    camera = index.wrist_camera_id
    position = data.cam_xpos[camera]
    rotation = data.cam_xmat[camera].reshape(3, 3)
    tan_half = float(np.tan(np.radians(model.cam_fovy[camera]) / 2.0))
    relative = rotation.T @ (aim - position)
    depth = max(-relative[2], 1e-6)
    forward = -rotation[:, 2]
    pitch = np.degrees(np.arcsin(np.clip(-forward[2], -1.0, 1.0)))
    horizon = np.degrees(np.arcsin(np.clip(rotation[2, 0], -1.0, 1.0)))
    return np.array(
        [
            relative[0] / depth / tan_half,
            relative[1] / depth / tan_half - view.image_v,
            float(np.linalg.norm(aim - position)) - view.distance,
            pitch - view.pitch_deg,
            horizon,
        ]
    )


def _scaled(error: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Weigh the view errors against each other by their tolerances."""
    tolerances = np.array(
        [
            IMAGE_TOLERANCE,
            IMAGE_TOLERANCE,
            DISTANCE_TOLERANCE,
            ANGLE_TOLERANCE_DEG,
            ANGLE_TOLERANCE_DEG,
        ],
        dtype=np.float64,
    )
    scaled: npt.NDArray[np.float64] = error / tolerances
    return scaled


def _within_tolerance(error: npt.NDArray[np.float64]) -> bool:
    """Report whether every view error is inside its tolerance."""
    return bool(np.all(np.abs(_scaled(error)) <= 1.0))


def _posed(
    model: mujoco.MjModel, data: mujoco.MjData, index: SceneIndex, qpos: npt.NDArray[np.float64]
) -> mujoco.MjData:
    """Copy a state and pose the copy's arm, leaving the original alone."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    _pose_into(model, scratch, index, qpos)
    return scratch


def _pose_into(
    model: mujoco.MjModel, data: mujoco.MjData, index: SceneIndex, qpos: npt.NDArray[np.float64]
) -> None:
    """Write arm joint angles into a state and place its bodies and cameras."""
    for name, value in zip(ARM_JOINT_NAMES, qpos, strict=True):
        data.qpos[model.jnt_qposadr[index.arm_joint_id[name]]] = value
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
