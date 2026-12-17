"""MuJoCo scene assembly and chess-square/world coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
from itertools import pairwise
from typing import Final

import mujoco
import numpy as np
import numpy.typing as npt

from vla_chess import paths
from vla_chess.sim.meshing import Mesh, extrude, lathe

ASSETS_DIR: Final = paths.ASSETS_DIR
SO101_XML_PATH: Final = ASSETS_DIR / "so101" / "so101_new_calib.xml"

RENDER_OFFWIDTH: Final = 512
RENDER_OFFHEIGHT: Final = 512

# World frame: z=0 is the tabletop. The arm's `base` body sits at the world origin (fixed
# by the vendored asset), so everything else is placed relative to that same surface.
#
# UNCONFIRMED BY REAL HARDWARE: TABLE_TOP_Z, TABLE_HALF_THICKNESS, and every board-placement
# constant below were chosen in simulation only — no measured SO-101 mount height or physical
# chessboard exists behind any of them. docs/reachability.md's "64/64 reachable" verdict is
# internal consistency of this guessed geometry, not confirmation it matches real hardware;
# that stays open through Step 5's IK check too, and is only closed by measuring an actual
# arm/board/table and re-running the probe against those numbers.
TABLE_TOP_Z: Final = 0.0
TABLE_HALF_THICKNESS: Final = 0.18
TABLE_HALF_EXTENT_X: Final = 0.35
TABLE_HALF_EXTENT_Y: Final = 0.35
TABLE_CENTER_X: Final = 0.2
TABLE_RGBA: Final = (0.55, 0.42, 0.30, 1.0)
# The physical arm is printed in white, and the wrist camera sees its jaws in every frame, so the
# printed parts are drawn in that colour rather than the vendored asset's yellow. The servos, whose
# materials share SERVO_MATERIAL_PREFIX, keep their own black.
PRINTED_PART_RGBA: Final = (0.92, 0.92, 0.90, 1.0)
SERVO_MATERIAL_PREFIX: Final = "sts3215"

BOARD_BASE_HALF_THICKNESS: Final = 0.008
SQUARE_HALF_THICKNESS: Final = 0.004
SQUARE_MARGIN: Final = 0.002
BOARD_BORDER: Final = 0.01
BOARD_BASE_RGBA: Final = (0.30, 0.20, 0.14, 1.0)
LIGHT_SQUARE_RGBA: Final = (0.92, 0.88, 0.78, 1.0)
DARK_SQUARE_RGBA: Final = (0.35, 0.24, 0.16, 1.0)

# This offset is not a tuning parameter with a smooth optimum: everything solved, rendered and
# recorded against the board assumes it, and the birds-eye survey view bounds it from above.
#
# The ceiling: BIRDS_EYE_ARM_QPOS frames all 64 squares from a fixed
# arm pose, so pushing the board out walks the far corners toward the edge of frame. That is a
# property of the searched pose rather than of the arm: the pose committed at 0.295 ran out of
# frame at 0.297, and re-running the search at 0.300 found one with more margin *and* better
# visibility than the pose it replaced (`pixi run search-survey-pose`).
#
# 0.300 is where the scene was inspected by eye and signed off, on
# 2026-08-15: the observation views and the back-rank grasps in `docs/reference-views/` are what
# this board distance looks like, and the framing figures recorded in this module are what those
# renders measure. `pixi run render-reference-views` regenerates them.
#
# What does *not* justify moving this is a reach or coverage count. Square-coverage numbers move
# by a few squares between nearby offsets and will happily argue for a placement nobody has ever
# looked at, which is how a second board distance got into the tree once already. If it moves,
# the views have to be re-inspected by eye and every board-dependent figure in this module
# re-derived. Pitch and offset remain unconfirmed guesses (see caveat above), not a measured
# board's dimensions.
DEFAULT_SQUARE_PITCH: Final = 0.05
DEFAULT_BOARD_X: Final = 0.300
DEFAULT_BOARD_Y: Final = 0.0

# The arm plays from behind the black back rank, not from a neutral side seat. The arm's base
# is pinned at the world origin by the vendored asset, so this is expressed by rotating the
# board rather than moving the arm: files a->h run along board-local x and ranks 1->8 along
# board-local y, so a quarter turn puts rank 8 on the near (arm) side and rank 1 on the far
# side, with the a1-h8 diagonal running away to the arm's right.
#
# Rotating a square board a quarter turn about its own centre maps the board onto itself, so
# the 64 square centres keep exactly the same world positions and only their labels move.
# docs/reachability.md's verdicts carry over unchanged rather than needing a re-probe — that
# holds for the jittered envelope too, since yaw jitter about 90 deg is congruent to the same
# jitter about 0 deg.
DEFAULT_BOARD_YAW: Final = np.pi / 2

# Playing-surface height (world z where a piece's base rests): the board base's top face
# plus the square overlay's own half-thickness, both stacked on the tabletop.
#
# The square overlays collide. They are decoration to look at, but making them visual-only puts
# the physical surface 4 mm below this constant, on the board base: pieces then start 4 mm in
# the air, drop on the first step (overshooting to 5.5 mm mid-bounce) and settle where no
# grasp was solved for. Every grasp height in this project is measured from here, so the
# surface the renderer draws and the surface the solver reaches for have to be the same one.
SURFACE_HEIGHT: Final = TABLE_TOP_Z + 2 * BOARD_BASE_HALF_THICKNESS + SQUARE_HALF_THICKNESS

GRIPPER_BODY_NAME: Final = "gripper"
MOVING_JAW_BODY_NAME: Final = "moving_jaw_so101_v1"
FIXED_FINGER_MESH: Final = "wrist_roll_follower_so101_v1"
MOVING_JAW_MESH: Final = "moving_jaw_so101_v1"

# The vendored asset carries each part twice: a visual geom in group 2 and a collision geom in
# group 3, both pointing at the same mesh. Group 2 is what the renderer draws and what a
# clearance question is asked against; group 3 is what the engine collides.
VISUAL_GROUP: Final = 2
COLLISION_GROUP: Final = 3

# MuJoCo collides a mesh as its convex hull, and the fixed finger is an L: a wide mount plate
# at the top, a forked finger reaching 100 mm down from its outboard edge. The hull of that L
# fills the mouth between the two arms — which is the space a gripped piece occupies. Measured
# at the `d7` grasp: the drawn finger stood 10.6 mm clear of the pawn while the engine reported
# 2.0 mm of penetration and held the piece on a contact force across open air. The observation
# is the wrist camera, so that gap is in the training pixels, and the jaw command sized against
# the hull is an angle that grips in simulation and closes on nothing on real hardware.
#
# So each collision mesh is cut into slabs across the part's own long axis and each slab is
# hulled separately: a hull per slab cannot span the mouth, because no slab reaches both arms
# of the L. The moving jaw gets the same treatment for the same reason in a milder form — it is
# a curved lever, and one hull over the whole curve stood 2-4 mm proud of the drawn face at
# approach openings. The cuts are in each part's own body frame: z down the finger from a tip at
# -104 mm, y along the jaw from a tip at -82 mm. `pixi run gripper-probe` reports what the split
# is worth and `docs/trajectory.md` records the measurement. The visual geoms are not touched:
# the point is to collide the hand the renderer already draws.
FINGER_SLAB_CUTS: Final = (-0.088, -0.072, -0.056, -0.040, -0.024)
JAW_SLAB_CUTS: Final = (-0.070, -0.054, -0.038, -0.022, -0.006)
SLAB_OVERLAP: Final = 0.002

WRIST_CAMERA_NAME: Final = "wrist"
WRIST_CAMERA_BODY: Final = GRIPPER_BODY_NAME


@dataclass(frozen=True)
class WristCameraMount:
    """A wrist-camera mount: position, orientation, and field of view, all in the
    `gripper` body's local frame. Four are provided (`WRIST_CAMERA_MOUNT_OVERHEAD`,
    `WRIST_CAMERA_MOUNT_SIDE`, `WRIST_CAMERA_MOUNT_SIDE_RESTING`, and
    `WRIST_CAMERA_MOUNT_RESTING_OVER_JAWS`) as alternatives to compare empirically, since
    none is obviously better a priori — see the module-level comment above each for the
    tradeoff.

    A mount's orientation is only meaningful together with an arm pose: the camera is
    rigidly attached to the gripper, so `xyaxes` fixes the view relative to the mechanism,
    not relative to the board. `WRIST_CAMERA_MOUNT_RESTING_OVER_JAWS` in particular is
    solved for `RESTING_ARM_QPOS` and is not a general-purpose framing.
    """

    pos: tuple[float, float, float]
    xyaxes: tuple[float, float, float, float, float, float]
    fovy: float


# Mirrors TheRobotStudio/SO-ARM100's own wrist-cam mounts (see `VENDORED.md` and
# `Optional/Wrist_Cam_Mount_*` upstream): bolted on above the wrist-roll body, tipped down
# to look over the fingers at the workspace beyond, rather than straight along the roll
# axis or into the mechanism. `gripperframe` and the moving jaw both sit ~9-10 cm
# along the body's local -z axis, which is also ~world-up when the arm reaches down at the
# board — so the camera's "right" axis is the body's local -y (the arm's own lateral
# direction, stable across reach poses), not local x (the arm's own forward-reach
# direction): aiming "right" along local x made renders look sideways, wiring
# image-horizontal to depth instead of to lateral. "Up" spans local x/z so it tips
# forward-and-up out of the downward view, not sideways.
#
# Tradeoff: the gripper's open/close joint rotates about the body's local y axis (the same
# axis this mount uses as image-right), so the jaw's swing is confined to the local x-z
# plane — the same plane this mount's "up" spans. That makes the jaw's motion project as
# mostly vertical (up/down) in the rendered image, not left-right, no matter how this
# mount's tilt is tuned: right and up are two directions within one shared 2D plane, and
# there is no roll of that plane which puts the swing on "right" without also rotating the
# board out of "upright" by nearly the same amount (verified: at the halfway compromise
# roll, the board was visibly ~45 deg off-level). Board orientation was prioritized here.
WRIST_CAMERA_MOUNT_OVERHEAD: Final = WristCameraMount(
    pos=(0.0, 0.0, 0.14),
    xyaxes=(0.0, -1.0, 0.0, 1.4, 0.0, 0.5),
    fovy=75.0,
)

# Alternative mount: matches the reference hardware photo, which bolts the camera directly
# onto the gripper's own fixed follower piece (`wrist_roll_follower_so101_v1`, the 3D-printed
# body this camera is already attached to) near its distal end, not onto the wrist-roll servo
# housing further back. In the `gripper` body's local frame, the follower piece's own mesh and
# the jaw pivot sit around local z=-0.02 to -0.03, while the wrist-roll servo housing and the
# wrist_flex joint (one body up the chain) sit around local z=+0.02 to +0.06 — so placing the
# camera at negative local z, rather than the positive z used by WRIST_CAMERA_MOUNT_OVERHEAD,
# puts the servo housing and that extra joint behind the camera instead of in frame, matching
# the photo. Right/up axes are unchanged from WRIST_CAMERA_MOUNT_OVERHEAD (already proven to
# read the board as upright); only the position moved forward along the mechanism. Verified
# before picking these numbers: rendered at the hover pose, the servo housing and wrist_flex
# joint are fully out of frame, and open vs. closed jaw renders still show real fingertip
# separation (not just a differently angled static shot).
WRIST_CAMERA_MOUNT_SIDE: Final = WristCameraMount(
    pos=(0.0, 0.03, -0.02),
    xyaxes=(0.0, -1.0, 0.0, 1.4, 0.0, 0.5),
    fovy=75.0,
)

# Same follower-piece placement philosophy as WRIST_CAMERA_MOUNT_SIDE (forward of the
# servo/wrist_flex joint, never behind it), but for the resting/board-reading pose rather
# than close-up move execution. WRIST_CAMERA_MOUNT_SIDE's tight framing is a poor fit there:
# at rest the arm pulls back and the whole board needs to read, not just the jaw's immediate
# neighbourhood. Simply widening WRIST_CAMERA_MOUNT_SIDE's fovy in place doesn't work — at
# that position the lens is close enough to the jaw's own bulk that a wider cone just frames
# more of the mount's own housing, not more board (verified by rendering it: the jaw's mesh
# fills over half the image). This mount adds standoff instead: pushed further out along
# local y and z than WRIST_CAMERA_MOUNT_SIDE so the jaw housing clears the frame, paired with
# a wider fovy and a shallower tilt. Verified before picking these numbers: at the resting
# pose, board coverage is comparable to the original (pre-fix) reference render while the
# servo housing and wrist_flex joint stay out of frame. Trade-off: reused at the close hover
# pose, this framing is too wide for jaw-tracking (the jaw mechanism re-enters frame) — this
# mount is for the resting pose specifically, not a drop-in replacement for
# WRIST_CAMERA_MOUNT_SIDE.
WRIST_CAMERA_MOUNT_SIDE_RESTING: Final = WristCameraMount(
    pos=(0.0, 0.06, -0.05),
    xyaxes=(0.0, -1.0, 0.0, 0.6, 0.0, 1.0),
    fovy=100.0,
)

# The resting mount that pairs with RESTING_ARM_QPOS below: the camera looks out over the
# jaws at the board, so the jaws sit in the lower half of the frame and occlude part of it
# (the centre when closed, spreading toward the corners as they open). That occlusion is
# intended — the policy is expected to move the arm to see what the jaws hide.
#
# Placement follows WRIST_CAMERA_MOUNT_SIDE's rule (forward of the servo housing and the
# wrist_flex joint, so neither is ever in frame) but with 7 cm of standoff along local +y,
# which at RESTING_ARM_QPOS is world-up. Orientation was not hand-tuned: it is a look-at
# construction — forward toward (0.42, 0, SURFACE_HEIGHT) on the board, right = forward x
# world-up, up = right x forward. Deriving right from world-up is what makes the board read
# level *and* the (horizontal) jaw swing read sideways rather than tilted; earlier attempts
# tuned roll by hand and traded one against the other.
#
# Verified by rendering and inspecting, not by numbers alone: board level, both back ranks
# and the two far corners in frame, servo housing and wrist_flex out of frame, and jaws that
# visibly separate left-to-right between fully closed and fully open.
#
# Known limit, structural rather than a tuning miss: the jaw's swing direction is ~42 deg off
# the gripper's lateral axis, tipped along the finger/view axis, so a camera looking out over
# the fingers always sees part of that motion as approach-in-depth. The jaws therefore track
# ~38 deg off image-horizontal (still predominantly sideways). A sweep over gripper position,
# standoff, aim point and fovy bottoms out near 34 deg; only a camera aimed away from the
# board does better, so this is the floor for a board-reading view.
WRIST_CAMERA_MOUNT_RESTING_OVER_JAWS: Final = WristCameraMount(
    pos=(0.0, 0.07, -0.02),
    xyaxes=(1.0, 0.0, -0.000889, -0.000644, 0.689655, -0.724138),
    fovy=90.0,
)

# The over-jaws resting mount is the project's canonical observation view: unless a caller
# deliberately asks for one of the alternatives above, this is what the policy sees. The other
# three mounts are kept as comparison baselines, not as live options.
DEFAULT_WRIST_CAMERA_MOUNT: Final = WRIST_CAMERA_MOUNT_RESTING_OVER_JAWS

ARM_JOINT_NAMES: Final = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

# Resting pose: what the arm holds while the policy reads the board, in ARM_JOINT_NAMES order.
#
# The defining constraint is that the jaws' swing plane is parallel to the board, so opening
# and closing reads as lateral motion from the wrist camera. The jaw hinge axis is the
# gripper body's local y, so that constraint is exactly "local y is world-vertical" — and
# because wrist_roll turns about the finger axis (local z), local y can only be brought
# vertical when the finger axis is horizontal. That makes it a solvable equality, not a
# trade-off: this pose holds it to 0.0000 deg with shoulder_pan at zero and no joint against
# a limit, placing the gripper origin at (0.20, 0, 0.16) with the fingers level.
#
# An earlier search reported a hard ~32 deg floor on this. That was wrong: it fixed
# shoulder_lift/elbow_flex/wrist_flex and swept only wrist_roll, so it measured a subspace,
# not the arm.
RESTING_ARM_QPOS: Final = (
    0.0,  # shoulder_pan
    -0.697406345,  # shoulder_lift
    1.203682785,  # elbow_flex
    -0.506276440,  # wrist_flex
    -1.522116821,  # wrist_roll
)
# Birds-eye pose: the survey pose the policy raises to when it needs the whole board, as
# opposed to RESTING_ARM_QPOS which trades coverage for a manipulation-ready stance. Same arm
# root, same board, same camera mount — only joint angles differ.
#
# The camera ends up 0.28 m over the surface looking down at 83 deg, near enough straight down
# that the board reads as a flat grid rather than in perspective. All 64 squares fall inside
# the frame with 6.2% of the half-frame to spare at the worst corner, and 60 of them are also
# unoccluded; the gripper's own jaws cover c7, c8, e7 and f8. Compare the resting pose, which
# has 46 squares in frame and 27 unoccluded.
#
# Framing the board is the constraint here, not the objective. Several poses fit all 64 squares
# and they differ by up to 17 squares in how many the arm's own body then hides, so maximising
# corner margin alone buys headroom with visibility: the widest-margin pose at this distance
# reaches +46% by pulling back to 64 deg, and sees 42 squares against this one's 60. What is
# maximised is squares visible, with the margin held to a 6% floor.
#
# Found by search (`pixi run search-survey-pose`), with two constraints that matter more than
# they look. The horizon is held level by solving for wrist_roll rather than tuning it: with the
# other four joints fixed, the world z-component of the camera's right axis is
# `A cos(roll) + B sin(roll) + C`, so level is a closed-form root, and sampling for it instead
# wastes essentially every draw. Both roots have to be tried — wrist_roll is not the camera's
# optical axis, so one of the two level solutions swings the camera off the board entirely
# rather than merely rolling the image, and taking the first root silently searches a space of
# upward-looking poses. And poses within 0.05 rad of any joint limit were rejected — the
# unconstrained optimum pins wrist_flex against its stop, which leaves the pose no headroom and
# the actuator sitting on a limit.
BIRDS_EYE_ARM_QPOS: Final = (
    0.118154982,  # shoulder_pan
    -1.219742027,  # shoulder_lift
    0.319910277,  # elbow_flex
    1.539854067,  # wrist_flex
    -1.521454882,  # wrist_roll
)

GRIPPER_JOINT_NAME: Final = "gripper"
GRIPPER_SITE_NAME: Final = "gripperframe"

# The gripper closes along the `gripper` body's local x: the fixed finger's face sits at
# x = -0.0079 and the moving jaw sweeps in from positive x. `gripperframe`, the site the
# vendored asset ships, sits *on* that face — it is where the two fingers meet when shut, not
# the centreline between jaws opened wide enough to admit anything. Solving a pose against it
# therefore parks the fixed finger inside the piece: 12.7 mm deep at the d7 reference grasp,
# and screened clean, because the contact check exempted the piece being grasped. The vendored
# site stays in the model and stays untouched; nothing solves against it. See docs/trajectory.md.
#
# The pinch site is that frame shifted along +x to the middle of the closed jaws, so a piece
# standing on the TCP ends up centred between the two faces rather than shoved against one.
# `pinch_offset_for` is where that number comes from, and it is per piece, carried by the
# scene (`SceneDescription.pinch_offset`) rather than fixed by this module: the offset depends
# on what the fingers close on, and one site sized for the widest piece leaves a pawn with
# millimetres of run-up before the second jaw arrives — the shove that toppled the d7 pawn into
# the king on e8 and aborted the first episode that got this far.
#
# The default below is for callers with no piece in mind — the reference-grasp solver and the
# reachability sweep, which place a TCP rather than close on anything.
DEFAULT_GRIP_RADIUS: Final = 0.014
TCP_SITE_NAME: Final = "pinchframe"

FILES: Final = "abcdefgh"
RANKS: Final = "12345678"


class PieceType(Enum):
    PAWN = "pawn"
    KNIGHT = "knight"
    BISHOP = "bishop"
    ROOK = "rook"
    QUEEN = "queen"
    KING = "king"


class PieceColor(Enum):
    WHITE = "white"
    BLACK = "black"


PIECE_COLOR_RGBA: Final = {
    PieceColor.WHITE: (0.90, 0.88, 0.82, 1.0),
    PieceColor.BLACK: (0.12, 0.11, 0.10, 1.0),
}

Rgba = tuple[float, float, float, float]


@dataclass(frozen=True)
class Appearance:
    """The shades a scene draws its board and pieces in, as RGBA in [0, 1].

    Attributes:
        light_square_rgba: The light squares.
        dark_square_rgba: The dark squares.
        board_base_rgba: The slab the squares sit on, visible in the border and the gaps.
        white_piece_rgba: Every white piece.
        black_piece_rgba: Every black piece.
    """

    light_square_rgba: Rgba
    dark_square_rgba: Rgba
    board_base_rgba: Rgba
    white_piece_rgba: Rgba
    black_piece_rgba: Rgba

    def __post_init__(self) -> None:
        """Reject a shade that is not an opaque colour.

        Raises:
            ValueError: If a channel lies outside [0, 1] or a shade is not fully opaque.
        """
        for name in (
            "light_square_rgba",
            "dark_square_rgba",
            "board_base_rgba",
            "white_piece_rgba",
            "black_piece_rgba",
        ):
            rgba = getattr(self, name)
            if not all(0.0 <= value <= 1.0 for value in rgba) or rgba[3] != 1.0:
                raise ValueError(f"{name} must be an opaque RGBA in [0, 1], got {rgba}")

    def piece_rgba(self, color: PieceColor) -> Rgba:
        """Look up the shade of one side's pieces."""
        return self.white_piece_rgba if color is PieceColor.WHITE else self.black_piece_rgba


DEFAULT_APPEARANCE: Final = Appearance(
    light_square_rgba=LIGHT_SQUARE_RGBA,
    dark_square_rgba=DARK_SQUARE_RGBA,
    board_base_rgba=BOARD_BASE_RGBA,
    white_piece_rgba=PIECE_COLOR_RGBA[PieceColor.WHITE],
    black_piece_rgba=PIECE_COLOR_RGBA[PieceColor.BLACK],
)


@dataclass(frozen=True)
class PiecePlacement:
    square: str
    piece_type: PieceType
    color: PieceColor
    # Where the piece stands relative to its square centre, metres along the files (a to h) and
    # the ranks (1 to 8) of the board.
    offset: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class BoardPose:
    """World-frame placement of a board: centre position, yaw, and square pitch."""

    x: float
    y: float
    yaw: float
    square_pitch: float = DEFAULT_SQUARE_PITCH

    def __post_init__(self) -> None:
        """Reject a board whose squares have no size.

        Raises:
            ValueError: If the square pitch is not positive.
        """
        if self.square_pitch <= 0.0:
            raise ValueError(f"square_pitch must be positive, got {self.square_pitch}")


# The board placement, and the only one. Everything solved against the board — the reference
# grasps in `assets/reference_grasps.json` above all — is solved against this pose, so a second
# "but the grasps were solved at ..." placement must not reappear: poses that hold at one board
# distance miss by tens of millimetres at another, which is small enough to look right in a
# render and large enough to grip air.
DEFAULT_BOARD_POSE: Final = BoardPose(
    DEFAULT_BOARD_X, DEFAULT_BOARD_Y, DEFAULT_BOARD_YAW, DEFAULT_SQUARE_PITCH
)


def _parse_square(square: str) -> tuple[int, int]:
    """Split an algebraic square name into zero-based file and rank indices.

    Args:
        square: Square name, e.g. "e4".

    Returns:
        File index along the board's local x axis and rank index along its local y axis,
        both counted from a1.

    Raises:
        ValueError: If the name is not a square on an 8x8 board.
    """
    if len(square) != 2 or square[0] not in FILES or square[1] not in RANKS:
        raise ValueError(f"not a valid square name: {square!r}")
    return FILES.index(square[0]), RANKS.index(square[1])


def _rotate2d(v: npt.NDArray[np.float64], angle: float) -> npt.NDArray[np.float64]:
    """Rotate a planar vector counter-clockwise by an angle in radians."""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    result: npt.NDArray[np.float64] = rotation @ v
    return result


class Board:
    """8x8 chess board algebra: square names <-> world-frame poses.

    Pure coordinate math, independent of any MuJoCo model. Files (a..h) run along a board's
    local x axis and ranks (1..8) along its local y axis, both centred on the board pose.
    """

    def __init__(self, surface_height: float = SURFACE_HEIGHT) -> None:
        """Fix the height every square on this board is placed at.

        Args:
            surface_height: World z in metres of the squares' top faces, which is what a
                piece stands on and what a grasp height is measured from.
        """
        self._surface_height = surface_height

    @property
    def surface_height(self) -> float:
        """Report the height the squares' top faces sit at.

        Returns:
            World z in metres.
        """
        return self._surface_height

    def squares(self) -> list[str]:
        """Name every square on the board.

        Returns:
            All 64 names, "a1" through "h8", file-major.
        """
        return [f"{f}{r}" for f in FILES for r in RANKS]

    def square_to_world(self, square: str, board: BoardPose) -> npt.NDArray[np.float64]:
        """Place a square's centre in the world.

        Args:
            square: Square name, e.g. "e4".
            board: Where the board stands, supplying its centre, yaw and square pitch.

        Returns:
            Centre of that square's top surface in the world frame, in metres.

        Raises:
            ValueError: If the name is not a square on an 8x8 board.
        """
        file_index, rank_index = _parse_square(square)
        local = np.array(
            [(file_index - 3.5) * board.square_pitch, (rank_index - 3.5) * board.square_pitch]
        )
        world_xy = _rotate2d(local, board.yaw) + np.array([board.x, board.y])
        return np.array([world_xy[0], world_xy[1], self._surface_height])

    def placement_to_world(
        self, placement: PiecePlacement, board: BoardPose
    ) -> npt.NDArray[np.float64]:
        """Place a piece's foot centre in the world, its in-square offset included.

        Args:
            placement: The piece, with its square and its offset from the square centre.
            board: Where the board stands, supplying its centre, yaw and square pitch.

        Returns:
            Centre of the piece's foot on the board's top surface in the world frame, in metres.

        Raises:
            ValueError: If the placement's square is not on an 8x8 board.
        """
        centre = self.square_to_world(placement.square, board)
        shift = _rotate2d(np.asarray(placement.offset, dtype=np.float64), board.yaw)
        return np.array([centre[0] + shift[0], centre[1] + shift[1], centre[2]])

    def world_to_square(self, xyz: npt.ArrayLike, board: BoardPose) -> str | None:
        """Name the square a point stands over.

        Args:
            xyz: Point in the world frame, in metres. Its z is ignored, so a point hovering
                above a square answers the same as one on it.
            board: Where the board stands, supplying its centre, yaw and square pitch.

        Returns:
            The square whose centre is nearest in the board's plane, or None when the point
            falls outside the 8x8 grid.
        """
        xy = np.asarray(xyz, dtype=np.float64)[:2]
        local = _rotate2d(xy - np.array([board.x, board.y]), -board.yaw)
        file_index = round(float(local[0] / board.square_pitch + 3.5))
        rank_index = round(float(local[1] / board.square_pitch + 3.5))
        if not (0 <= file_index < 8 and 0 <= rank_index < 8):
            return None
        return f"{FILES[file_index]}{RANKS[rank_index]}"


def apply_resting_pose(model: mujoco.MjModel, data: mujoco.MjData, index: SceneIndex) -> None:
    """Drive the arm to the scene's resting pose, leaving the pieces where they stand.

    Actuator targets are set alongside the joint angles, so a stepped simulation holds the
    pose instead of drifting out of it on the first step.

    Deliberately not routed through the model's qpos0: MuJoCo applies `qpos - qpos0` for
    hinge joints, so seeding qpos0 with these angles would redefine them as the zero rather
    than move the arm to them, leaving the joint values correct and the geometry wrong.

    Args:
        model: Scene model to run forward dynamics on.
        data: State to pose, mutated in place. Only the arm's own addresses are written;
            piece and board state are untouched.
        index: Name-to-id lookup for the scene, supplying the resting angles. A scene built
            with a custom pose therefore rests at that pose, not at the module default.
    """
    pose_arm(model, data, index, index.arm_qpos)


def pose_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    index: SceneIndex,
    qpos: tuple[float, float, float, float, float],
) -> None:
    """Put the arm at a configuration, with its actuators commanded to hold it there.

    Args:
        model: Scene model to run forward dynamics on.
        data: State to pose, mutated in place. Only the arm's own addresses are written;
            piece and board state are untouched.
        index: Name-to-id lookup for the scene.
        qpos: Arm joint angles in `ARM_JOINT_NAMES` order, radians.
    """
    for name, value in zip(ARM_JOINT_NAMES, qpos, strict=True):
        data.qpos[model.jnt_qposadr[index.arm_joint_id[name]]] = value
        data.ctrl[index.arm_actuator_id[name]] = value
    mujoco.mj_forward(model, data)


def arm_joint_limits(model: mujoco.MjModel, index: SceneIndex) -> tuple[tuple[float, float], ...]:
    """Read the arm's joint ranges off the model.

    Args:
        model: Scene model whose joint ranges to read.
        index: Name-to-id lookup for the scene.

    Returns:
        One (lower, upper) pair per arm joint in `ARM_JOINT_NAMES` order, radians.
    """
    return tuple(
        (
            float(model.jnt_range[index.arm_joint_id[name]][0]),
            float(model.jnt_range[index.arm_joint_id[name]][1]),
        )
        for name in ARM_JOINT_NAMES
    )


def make_data(model: mujoco.MjModel, index: SceneIndex) -> mujoco.MjData:
    """Build a fresh state for a scene, with the arm already at the resting pose.

    Args:
        model: Scene model to allocate state for.
        index: Name-to-id lookup for the scene, supplying the resting pose.

    Returns:
        State at rest and already forward-evaluated. Use this rather than `mujoco.MjData`
        directly: a bare state starts at the arm's XML home pose, which is not a pose the
        policy is ever meant to observe from.
    """
    data = mujoco.MjData(model)
    apply_resting_pose(model, data, index)
    return data


# Everything below describes the hand *as the physics engine collides it*, measured rather than
# read off the meshes: `pixi run gripper-probe` slides a piece across the closed jaws and
# bisects each face for first contact, which is the only method that cannot disagree with what
# the simulator then does. Re-measure if the hand's collision geometry changes — the numbers
# here are from the split fixed finger (`FINGER_SLAB_CUTS`), and `docs/trajectory.md` records
# both the run and the ones from before the split, which were 11.6 mm out.
#
# The fixed face lands within half a millimetre of `gripperframe`, which is where the vendored
# asset draws it, so the frame the arm was shipped with is the face a piece is pushed against.
FIXED_FACE_INSET: Final = -0.00096

# Gap between the two faces as a function of the jaw's joint angle. Not a line: the moving jaw
# bears on a piece with its pad below ~0.11 rad and with its tip above, and the two travel at
# 78 and 56 mm/rad. A single slope through both is ~2 mm out at each end of the working range,
# which spans grips (16-21 mm) on the lower branch and approach openings (28-33 mm) on the
# upper one. Sampled either side of the knee and interpolated instead; the entries are the
# probe's own output, measured with a pawn (10 mm) as the sliding piece.
JAW_GAP_TABLE: Final = (
    (-0.150, 0.00582),
    (-0.100, 0.00977),
    (-0.050, 0.01377),
    (0.000, 0.01773),
    (0.050, 0.02136),
    (0.075, 0.02317),
    (0.100, 0.02499),
    (0.125, 0.02679),
    (0.150, 0.02825),
    (0.200, 0.03116),
    (0.250, 0.03404),
    (0.300, 0.03692),
    (0.350, 0.03982),
)

# The fingers' own extent along the piece's axis, relative to the TCP: they reach 8 mm below it
# and 26 mm above. The hand has to clear whatever a piece presents in that band, which is why
# `grip_radius` is not a stem radius: on a pawn the head (10 mm) is wider than the stem (9 mm)
# and stands inside the band.
FINGER_BAND: Final = (-0.008, 0.026)

# How far inside `grip_radius` a grip closes. The jaw faces converge toward their tips, so on a
# pawn they bear on the stem about 27 mm up while the head stands ~1 mm clear of each; the
# squeeze carries them past the head's radius onto the stem. It sets where the jaws are
# commanded to, not how hard they grip: once the faces stop on the piece the servo stalls at
# its torque limit (`GRIPPER_TORQUE_FRACTION`), whatever the command past contact.
GRIP_SQUEEZE: Final = 0.004

# Slack in the opening the hand approaches and leaves a piece at, over what the piece and its
# standoff need. It buys the descent its clearance on the jaw side; the fixed side gets the
# standoff itself.
APPROACH_MARGIN: Final = 0.003

# Friction has to resolve as stiffly as the normal direction, or a pinch creeps. MuJoCo's
# defaults (pyramidal cone, impratio 1) let a correctly-sized grip slide: measured on the
# `d7 -> d6` episode, the same plan that places the pawn at these settings leaves it on its own
# square at the defaults, at every squeeze tried up to 6 mm, because the piece slips down
# through the closed jaws while the arm lifts. Elliptic cone plus this ratio holds it. The
# ratio is a plateau rather than a tuned point — 8, 10, 12 and 15 all place the piece — but
# 20 does not: contacts that stiff go unstable at this timestep and throw the piece.
FRICTION_IMPEDANCE_RATIO: Final = 10.0

# Soft friction still lets a held pinch creep, just more slowly, and a smaller timestep does not
# change that: over the expert's carries a pawn held at the servo's torque limit slides a median
# 0.14 mm in the hand. The noslip post-pass solves the friction rows again without the softness,
# and the same carries slide 0.03 mm. It costs ~50% more time per physics step.
NOSLIP_ITERATIONS: Final = 10

# Sliding friction on every surface. PLA jaws on a lacquered piece and a felted base on a board
# both sit around 0.3-0.5; MuJoCo's default of 1.0 is rubber on wood.
CONTACT_FRICTION: Final = 0.4

# Contact softness between the jaw faces and a piece. At MuJoCo's defaults the faces sink ~2.5 mm
# into a pawn and the overlap sets the squeeze (~6 N with the servo at ~0.2 N·m), so a jaw
# command just past contact grips as weakly as the overlap it leaves. At this time constant, the
# smallest the 2 ms step resolves stably, and this impedance the faces stop within ~0.3 mm of
# the surface and the squeeze is whatever the servo produces: the torque limit, from any command
# that closes past the piece.
GRIP_CONTACT_SOLREF: Final = (0.004, 1.0)
GRIP_CONTACT_SOLIMP: Final = (0.95, 0.99, 0.0005, 0.5, 2.0)

# Share of the vendored gripper torque the servo is allowed, as LeRobot sets the SO-101's gripper
# (`Max_Torque_Limit` 500 of 1000) to keep a stalled grip from burning the motor out. A stalled
# grip on a pawn squeezes ~47 N in total at this limit.
GRIPPER_TORQUE_FRACTION: Final = 0.5


def _radius_at(geom: _PieceGeom, height: float) -> float:
    """Measure the radius one piece geom presents at a height.

    Args:
        geom: Primitive to measure, in the piece's own frame.
        height: Height in metres above the piece's base to slice it at.

    Returns:
        Radius in metres of that slice, or zero where the primitive does not reach the
        height. Boxes answer with their larger half-extent.
    """
    if geom.shape == "cylinder":
        spans = geom.pos[2] - geom.size[1] <= height <= geom.pos[2] + geom.size[1]
        return geom.size[0] if spans else 0.0
    if geom.shape == "sphere":
        offset = abs(height - geom.pos[2])
        return float(np.sqrt(geom.size[0] ** 2 - offset**2)) if offset <= geom.size[0] else 0.0
    if geom.shape == "capsule":
        offset = abs(height - geom.pos[2])
        if offset <= geom.size[1]:
            return geom.size[0]
        offset -= geom.size[1]
        return float(np.sqrt(geom.size[0] ** 2 - offset**2)) if offset <= geom.size[0] else 0.0
    # Boxes are the knight's and king's decorations, well above any grasp height.
    half = max(geom.size[0], geom.size[1])
    return half if abs(height - geom.pos[2]) <= geom.size[2] else 0.0


def grip_radius(piece_type: PieceType, tcp_height: float, scale: float = 1.0) -> float:
    """Measure the widest radius a piece presents where the fingers are.

    The hand has to clear the widest thing between the fingers, not only the part the TCP
    happens to sit beside, so this is what every jaw command and the pinch offset are sized
    from.

    Args:
        piece_type: Piece to measure.
        tcp_height: Height in metres above the piece's base the TCP sits at. The fingers
            span `FINGER_BAND` around it, and only that band is measured.
        scale: Size of the piece set relative to `PIECE_GEOMS`; see `piece_geoms`.

    Returns:
        Radius in metres the jaws would first bear on.

    Raises:
        ValueError: If the piece presents nothing in that band for the jaws to close on.
    """
    lo, hi = max(tcp_height + FINGER_BAND[0], 0.0), tcp_height + FINGER_BAND[1]
    # Every shape here is widest at its own centre height and narrows away from it, so the
    # widest point inside the band is the centre clamped into it — exactly, without sampling.
    radius = max(
        _radius_at(geom, min(max(geom.pos[2], lo), hi)) for geom in piece_geoms(piece_type, scale)
    )
    if radius <= 0.0:
        raise ValueError(
            f"{piece_type.value} presents nothing between {lo * 1000:.0f} and {hi * 1000:.0f} mm, "
            "so the fingers have nothing to close on there"
        )
    return radius


def pinch_offset_for(radius: float) -> float:
    """Place the pinch site for the piece the hand is built to lift.

    Args:
        radius: Widest radius in metres the piece presents to the fingers, from `grip_radius`.

    Returns:
        Offset in metres along the closing axis from the gripper frame, positioned so the
        piece ends up centred between the faces rather than shoved against one of them.
    """
    return FIXED_FACE_INSET + radius - GRIP_SQUEEZE / 2.0


DEFAULT_PINCH_OFFSET: Final = FIXED_FACE_INSET + DEFAULT_GRIP_RADIUS - GRIP_SQUEEZE / 2.0


def jaw_gap(qpos: float) -> float:
    """Measure how far apart the jaws stand at one joint angle.

    Args:
        qpos: Gripper joint angle in radians.

    Returns:
        Gap in metres between the faces the engine collides, interpolated within
        `JAW_GAP_TABLE`.

    Raises:
        ValueError: If the angle is outside the measured range.
    """
    angles = [angle for angle, _ in JAW_GAP_TABLE]
    if not angles[0] <= qpos <= angles[-1]:
        raise ValueError(
            f"jaw angle {qpos:.4f} rad is outside the measured range "
            f"[{angles[0]:.3f}, {angles[-1]:.3f}]"
        )
    return float(np.interp(qpos, angles, [gap for _, gap in JAW_GAP_TABLE]))


def gripper_qpos_for_gap(gap: float) -> float:
    """Solve for the joint angle that holds the jaws a given distance apart.

    Args:
        gap: Distance in metres wanted between the faces the engine collides.

    Returns:
        Gripper joint angle in radians, interpolated within `JAW_GAP_TABLE`.

    Raises:
        ValueError: If the gap is outside the measured range. This raises rather than
            extrapolating: the gap is only linear in stretches, so a line carried past the
            last sample is a guess about a jaw feature nobody slid a piece across.
    """
    gaps = [g for _, g in JAW_GAP_TABLE]
    if not gaps[0] <= gap <= gaps[-1]:
        raise ValueError(
            f"a {gap * 1000:.1f} mm gap is outside the measured range "
            f"[{gaps[0] * 1000:.1f}, {gaps[-1] * 1000:.1f}] mm"
        )
    return float(np.interp(gap, gaps, [angle for angle, _ in JAW_GAP_TABLE]))


def grip_command(radius: float, joint_range: tuple[float, float]) -> float:
    """Size the jaw command that grips a piece.

    Args:
        radius: Widest radius in metres the piece presents to the fingers, from `grip_radius`.
        joint_range: Lower and upper gripper joint angles in radians the command is
            normalised against.

    Returns:
        Command on the [0, 100] closed-to-open scale, closing `GRIP_SQUEEZE` inside
        `radius` rather than driving to the mechanical stop.

    Raises:
        ValueError: If that opening is outside the measured jaw range.
    """
    return normalize_gripper(
        gripper_qpos_for_gap(2.0 * radius - GRIP_SQUEEZE),
        joint_range,
    )


def ready_command(radius: float, standoff: float, joint_range: tuple[float, float]) -> float:
    """Size the jaw command the hand approaches and leaves a piece at.

    Wide enough to swallow the piece with a margin, and no wider: the jaw is a lever that
    reaches 100 mm past the pinch when it is opened fully, which sweeps clean through
    whatever stands on the neighbouring square. Held to this opening it reaches 34 mm, and
    the nearest neighbour's stem is 34 mm away.

    Args:
        radius: Widest radius in metres the piece presents to the fingers, from `grip_radius`.
        standoff: How far in metres the piece sits off the pinch axis on the descent, paid
            for on the fixed side.
        joint_range: Lower and upper gripper joint angles in radians the command is
            normalised against.

    Returns:
        Command on the [0, 100] closed-to-open scale.

    Raises:
        ValueError: If that opening is outside the measured jaw range.
    """
    return normalize_gripper(
        gripper_qpos_for_gap(2.0 * radius + standoff + APPROACH_MARGIN),
        joint_range,
    )


def normalize_gripper(qpos: float, joint_range: tuple[float, float]) -> float:
    """Convert a raw gripper joint angle into the command convention.

    Args:
        qpos: Gripper joint angle in radians.
        joint_range: Lower and upper joint angles in radians the scale is anchored to.

    Returns:
        The angle on the [0, 100] closed-to-open scale, unclamped, so an angle outside the
        range maps outside the scale.
    """
    lo, hi = joint_range
    return (qpos - lo) / (hi - lo) * 100.0


def denormalize_gripper(value: float, joint_range: tuple[float, float]) -> float:
    """Convert a gripper command back into a raw joint angle.

    Args:
        value: Command on the [0, 100] closed-to-open scale.
        joint_range: Lower and upper joint angles in radians the scale is anchored to.

    Returns:
        The joint angle in radians, unclamped.
    """
    lo, hi = joint_range
    return lo + (value / 100.0) * (hi - lo)


@dataclass(frozen=True)
class SceneDescription:
    """Everything needed to assemble one MuJoCo scene: board placement and piece layout.

    The board's size is its pose's square pitch; `piece_scale` sizes the piece set and
    `appearance` shades the board and pieces.
    """

    board_pose: BoardPose = DEFAULT_BOARD_POSE
    pieces: tuple[PiecePlacement, ...] = ()
    wrist_camera_mount: WristCameraMount = DEFAULT_WRIST_CAMERA_MOUNT
    arm_qpos: tuple[float, float, float, float, float] = RESTING_ARM_QPOS
    pinch_offset: float = DEFAULT_PINCH_OFFSET
    piece_scale: float = 1.0
    appearance: Appearance = DEFAULT_APPEARANCE

    def __post_init__(self) -> None:
        """Reject a layout that stands two pieces in the same place, or a sizeless piece set.

        Raises:
            ValueError: If any square carries more than one piece, or `piece_scale` is not
                positive.
        """
        if self.piece_scale <= 0.0:
            raise ValueError(f"piece_scale must be positive, got {self.piece_scale}")
        squares = [p.square for p in self.pieces]
        duplicates = sorted({s for s in squares if squares.count(s) > 1})
        if duplicates:
            raise ValueError(f"more than one piece placed on the same square: {duplicates}")


@dataclass(frozen=True)
class SceneIndex:
    """Name -> id lookups into a model built by `build_scene`."""

    board: Board
    board_pose: BoardPose
    arm_joint_id: dict[str, int]
    arm_actuator_id: dict[str, int]
    gripper_joint_id: int
    gripper_actuator_id: int
    gripper_joint_range: tuple[float, float]
    tcp_site_id: int
    wrist_camera_id: int
    board_body_id: int
    square_geom_id: dict[str, int]
    piece_body_id: dict[str, int]
    arm_qpos: tuple[float, float, float, float, float]


_GEOM_TYPES: Final = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
}


@dataclass(frozen=True)
class _PieceGeom:
    shape: str
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    mass: float
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


# Every piece stands on a squat cylindrical foot for a stable, flat-bottomed base. Pieces are
# drawn as turned meshes (`PIECE_PROFILES`) and collide as the coarser primitive stacks below,
# which bound those meshes within a millimetre or two. Heights and masses follow Staunton-set
# proportions scaled to DEFAULT_SQUARE_PITCH.
PIECE_FOOT_RADIUS: Final = 0.013
_FOOT: Final = _PieceGeom("cylinder", (PIECE_FOOT_RADIUS, 0.006, 0.0), (0.0, 0.0, 0.006), 0.006)
_LOW_FOOT: Final = _PieceGeom("cylinder", (PIECE_FOOT_RADIUS, 0.004, 0.0), (0.0, 0.0, 0.004), 0.006)

PIECE_GEOMS: Final[dict[PieceType, tuple[_PieceGeom, ...]]] = {
    PieceType.PAWN: (
        _FOOT,
        _PieceGeom("cylinder", (0.009, 0.010, 0.0), (0.0, 0.0, 0.022), 0.006),
        _PieceGeom("sphere", (0.010, 0.0, 0.0), (0.0, 0.0, 0.042), 0.003),
    ),
    PieceType.ROOK: (
        _LOW_FOOT,
        _PieceGeom("cylinder", (0.0095, 0.012, 0.0), (0.0, 0.0, 0.020), 0.010),
        _PieceGeom("cylinder", (0.0115, 0.0055, 0.0), (0.0, 0.0, 0.0375), 0.004),
    ),
    # The knight's boxes face +x, like `KNIGHT_HEAD_OUTLINE`; a scene turns them with the head.
    PieceType.KNIGHT: (
        _PieceGeom("cylinder", (PIECE_FOOT_RADIUS, 0.0045, 0.0), (0.0, 0.0, 0.0045), 0.006),
        _PieceGeom("cylinder", (0.0095, 0.002, 0.0), (0.0, 0.0, 0.011), 0.003),
        _PieceGeom("box", (0.0065, 0.005, 0.016), (-0.0035, 0.0, 0.029), 0.004),
        _PieceGeom("box", (0.006, 0.005, 0.0065), (0.009, 0.0, 0.0345), 0.002),
        _PieceGeom("box", (0.006, 0.005, 0.005), (-0.001, 0.0, 0.050), 0.001),
    ),
    PieceType.BISHOP: (
        _LOW_FOOT,
        _PieceGeom("cylinder", (0.0065, 0.0135, 0.0), (0.0, 0.0, 0.0215), 0.004),
        _PieceGeom("cylinder", (0.0085, 0.001, 0.0), (0.0, 0.0, 0.033), 0.001),
        _PieceGeom("sphere", (0.0084, 0.0, 0.0), (0.0, 0.0, 0.0445), 0.002),
        _PieceGeom("sphere", (0.003, 0.0, 0.0), (0.0, 0.0, 0.060), 0.0005),
    ),
    PieceType.QUEEN: (
        _LOW_FOOT,
        _PieceGeom("cylinder", (0.0068, 0.019, 0.0), (0.0, 0.0, 0.027), 0.008),
        _PieceGeom("cylinder", (0.009, 0.0015, 0.0), (0.0, 0.0, 0.0475), 0.001),
        _PieceGeom("cylinder", (0.0095, 0.0055, 0.0), (0.0, 0.0, 0.0585), 0.003),
        _PieceGeom("sphere", (0.004, 0.0, 0.0), (0.0, 0.0, 0.0695), 0.001),
    ),
    PieceType.KING: (
        _LOW_FOOT,
        _PieceGeom("cylinder", (0.007, 0.0205, 0.0), (0.0, 0.0, 0.0285), 0.009),
        _PieceGeom("cylinder", (0.0095, 0.0015, 0.0), (0.0, 0.0, 0.0515), 0.001),
        _PieceGeom("cylinder", (0.0095, 0.006, 0.0), (0.0, 0.0, 0.0615), 0.003),
        _PieceGeom("box", (0.0016, 0.0016, 0.0065), (0.0, 0.0, 0.0765), 0.0005),
        _PieceGeom("box", (0.0048, 0.0016, 0.0016), (0.0, 0.0, 0.0785), 0.0005),
    ),
}


def _ball(radius: float, centre: float, from_deg: float) -> tuple[tuple[float, float], ...]:
    """Outline a ball of `radius` on the axis at height `centre`, from a latitude to its top."""
    angles = np.radians(np.linspace(from_deg, 90.0, 12))
    return tuple((radius * float(np.cos(a)), centre + radius * float(np.sin(a))) for a in angles)


# Outlines of the drawn pieces, in millimetres of the nominal set: a 50 mm square, the king
# 83 mm tall to the top of its cross. A scene scales them to metres and to its set's size.
# Each turned piece's outline runs as (radius, height) pairs from the centre of its base, up
# its side and back to the axis at its top. Proportions follow the Staunton pattern.
# fmt: off
PIECE_PROFILES: Final[dict[PieceType, tuple[tuple[float, float], ...]]] = {
    # The pawn is the piece the hand grips, so its outline stays inside the primitives it
    # collides as, and its head is the same 10 mm ball the jaws close on.
    PieceType.PAWN: (
        (0.0, 0.0), (13.0, 0.0), (13.0, 2.5), (12.0, 3.5), (12.0, 5.0), (10.5, 6.5),
        (9.0, 8.0), (8.0, 9.5), (7.2, 12.0), (6.2, 20.0), (5.6, 26.5), (5.8, 28.5),
        (8.5, 30.0), (8.8, 31.0), (8.3, 31.8), (4.4, 32.0),
        *_ball(10.0, 42.0, -64.0)[:-1], (0.0, 52.0),
    ),
    PieceType.ROOK: (
        (0.0, 0.0), (13.5, 0.0), (13.5, 2.5), (12.5, 3.5), (12.5, 5.0), (11.0, 6.5),
        (10.0, 8.0), (9.0, 9.5), (8.5, 12.0), (8.2, 30.0), (9.0, 32.0), (10.5, 33.5),
        (10.5, 35.0), (11.5, 36.0), (11.5, 43.0), (9.0, 43.0), (9.0, 40.0), (0.0, 40.0),
    ),
    PieceType.KNIGHT: (
        (0.0, 0.0), (13.5, 0.0), (13.5, 2.5), (12.5, 3.5), (12.5, 5.0), (11.0, 6.5),
        (10.5, 8.0), (10.0, 9.0), (9.5, 12.0), (8.0, 13.0), (0.0, 13.0),
    ),
    PieceType.BISHOP: (
        (0.0, 0.0), (13.0, 0.0), (13.0, 2.5), (12.0, 3.5), (12.0, 5.0), (10.5, 6.5),
        (9.5, 8.0), (8.0, 9.5), (7.0, 12.0), (5.8, 20.0), (5.0, 29.0), (5.0, 31.0),
        (8.0, 32.0), (8.5, 33.0), (8.0, 34.0), (5.5, 35.0), (5.2, 36.5), (6.8, 38.5),
        (8.0, 41.0), (8.4, 44.0), (8.0, 48.0), (6.7, 52.0), (4.6, 55.0), (2.4, 57.0),
        (1.6, 57.5), (2.4, 58.2), (3.0, 59.5), (3.0, 61.0), (2.2, 62.3), (0.0, 63.0),
    ),
    PieceType.QUEEN: (
        (0.0, 0.0), (13.5, 0.0), (13.5, 2.5), (12.5, 3.5), (12.5, 5.5), (11.0, 7.0),
        (10.0, 8.5), (8.5, 10.0), (7.3, 14.0), (6.0, 26.0), (5.2, 40.0), (5.2, 45.0),
        (8.5, 46.5), (9.0, 47.5), (8.5, 48.5), (5.6, 49.5), (5.2, 51.0), (6.0, 54.0),
        (7.8, 58.0), (9.6, 62.0), (10.2, 63.5), (9.8, 64.5), (7.0, 65.0), (4.0, 65.5),
        (3.0, 66.5), (3.6, 67.5), (4.0, 69.5), (3.6, 71.5), (2.2, 73.0), (0.0, 73.5),
    ),
    PieceType.KING: (
        (0.0, 0.0), (13.5, 0.0), (13.5, 2.5), (12.5, 3.5), (12.5, 5.5), (11.2, 7.0),
        (10.2, 8.5), (8.8, 10.0), (7.6, 14.0), (6.3, 28.0), (5.5, 44.0), (5.5, 49.0),
        (9.0, 50.5), (9.5, 51.5), (9.0, 52.5), (6.0, 53.5), (5.5, 55.0), (6.5, 58.0),
        (8.5, 62.0), (10.0, 65.0), (10.0, 66.5), (8.5, 67.5), (6.0, 69.0), (3.0, 70.0),
        (0.0, 70.3),
    ),
}
# fmt: on

# The knight's head and neck seen from its side, as (forward, height) pairs, counter-clockwise.
# It faces +forward and stands on the turned base, whose top is at 13 mm.
KNIGHT_HEAD_OUTLINE: Final[tuple[tuple[float, float], ...]] = (
    (7.5, 12.0),
    (5.5, 18.0),
    (4.0, 24.0),
    (5.0, 28.0),
    (9.0, 30.5),
    (13.5, 31.5),
    (15.0, 34.0),
    (14.5, 37.5),
    (12.0, 40.5),
    (8.0, 45.5),
    (4.5, 50.0),
    (2.0, 53.0),
    (1.5, 57.5),
    (-1.0, 54.5),
    (-4.0, 53.0),
    (-7.0, 48.5),
    (-9.5, 42.0),
    (-10.5, 34.0),
    (-10.5, 24.0),
    (-9.5, 12.0),
)
# Half the head's thickness across its face.
KNIGHT_HEAD_HALF_THICKNESS: Final = 5.0


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """Express a rotation about the world z axis as a wxyz quaternion."""
    return (float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0)))


def _rim(
    count: int, radius: float, height: float, size: tuple[float, float, float]
) -> tuple[_PieceGeom, ...]:
    """Ring `count` boxes or spheres evenly around the axis, in millimetres."""
    geoms = []
    for k in range(count):
        angle = 2.0 * np.pi * k / count
        shape = "sphere" if size[1] == 0.0 else "box"
        geoms.append(
            _PieceGeom(
                shape,
                size,
                (radius * float(np.cos(angle)), radius * float(np.sin(angle)), height),
                0.0,
                _yaw_quat(angle),
            )
        )
    return tuple(geoms)


# Drawn details the turned outlines cannot carry, in millimetres: the rook's battlements, the
# queen's coronet and the king's cross. They have no mass and do not collide.
PIECE_ORNAMENTS: Final[dict[PieceType, tuple[_PieceGeom, ...]]] = {
    PieceType.ROOK: _rim(6, 10.25, 45.0, (1.25, 2.4, 2.0)),
    PieceType.QUEEN: _rim(8, 9.6, 64.8, (1.6, 0.0, 0.0)),
    PieceType.KING: (
        _PieceGeom("box", (1.6, 1.6, 6.5), (0.0, 0.0, 76.5), 0.0),
        _PieceGeom("box", (4.8, 1.6, 1.6), (0.0, 0.0, 78.5), 0.0),
    ),
}


def piece_geoms(piece_type: PieceType, scale: float = 1.0) -> tuple[_PieceGeom, ...]:
    """Size one piece type's primitives for a piece set of another size.

    Args:
        piece_type: Piece to build.
        scale: Size of the set relative to `PIECE_GEOMS`. Every length, offsets from the base
            included, is multiplied by it, and every mass by its cube.

    Returns:
        The piece's primitives in its own frame, base at the origin.

    Raises:
        ValueError: If `scale` is not positive.
    """
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    nominal = PIECE_GEOMS[piece_type]
    if scale == 1.0:
        return nominal
    return tuple(
        replace(
            geom,
            size=(scale * geom.size[0], scale * geom.size[1], scale * geom.size[2]),
            pos=(scale * geom.pos[0], scale * geom.pos[1], scale * geom.pos[2]),
            mass=scale**3 * geom.mass,
        )
        for geom in nominal
    )


def _add_piece(
    parent: mujoco.MjsBody,
    name: str,
    placement: PiecePlacement,
    pos: npt.NDArray[np.float64],
    scale: float,
    appearance: Appearance,
    facing: float,
) -> mujoco.MjsBody:
    """Add one free-floating piece to a scene under construction.

    The piece collides as its primitive stack, hidden in the collision group, and is drawn as
    its turned mesh and ornaments, which neither collide nor carry mass; the knight's head is
    its own mesh.

    Args:
        parent: Body to attach the piece under.
        name: Body name for the piece, also prefixing its geom names.
        placement: Which piece of which colour to build.
        pos: Where the piece's base sits in the parent's frame, in metres.
        scale: Size of the piece set; see `piece_geoms`.
        appearance: Shades the piece is drawn in.
        facing: World yaw, radians, the piece's +x axis is turned to: where the knight looks.

    Returns:
        The piece's body, carrying a free joint, one geom named `<name>_g<i>` per collision
        primitive and drawn geoms named `<name>_v<i>`.
    """
    body = parent.add_body(name=name, pos=list(pos))
    body.add_freejoint()
    rgba = list(appearance.piece_rgba(placement.color))
    turn = np.asarray(_yaw_quat(facing))
    for i, geom in enumerate(piece_geoms(placement.piece_type, scale)):
        body.add_geom(
            name=f"{name}_g{i}",
            type=_GEOM_TYPES[geom.shape],
            size=list(geom.size),
            pos=list(_turned(geom.pos, facing)),
            quat=list(_compose(turn, geom.quat)),
            mass=geom.mass,
            rgba=rgba,
            group=COLLISION_GROUP,
            solref=list(GRIP_CONTACT_SOLREF),
            solimp=list(GRIP_CONTACT_SOLIMP),
        )
    visuals = [_PieceGeom("mesh", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)]
    if placement.piece_type is PieceType.KNIGHT:
        visuals.append(_PieceGeom("head", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0))
    visuals.extend(PIECE_ORNAMENTS.get(placement.piece_type, ()))
    millimetre = 0.001 * scale
    for i, geom in enumerate(visuals):
        common = {
            "name": f"{name}_v{i}",
            "rgba": rgba,
            "group": VISUAL_GROUP,
            "contype": 0,
            "conaffinity": 0,
            "mass": 0.0,
        }
        if geom.shape in ("mesh", "head"):
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=_piece_mesh_name(placement.piece_type, head=geom.shape == "head"),
                quat=list(turn),
                **common,
            )
            continue
        local = (millimetre * geom.pos[0], millimetre * geom.pos[1], millimetre * geom.pos[2])
        body.add_geom(
            type=_GEOM_TYPES[geom.shape],
            size=[millimetre * v for v in geom.size],
            pos=list(_turned(local, facing)),
            quat=list(_compose(turn, geom.quat)),
            **common,
        )
    return body


def _turned(pos: tuple[float, float, float], yaw: float) -> tuple[float, float, float]:
    """Rotate a body-frame offset about the vertical axis."""
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return (c * pos[0] - s * pos[1], s * pos[0] + c * pos[1], pos[2])


def _compose(first: npt.NDArray[np.float64], then: tuple[float, ...]) -> npt.NDArray[np.float64]:
    """Return the quaternion of rotating by `then`, then by `first`."""
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, first, np.asarray(then, dtype=np.float64))
    return out


def _piece_mesh_name(piece_type: PieceType, *, head: bool = False) -> str:
    """Name the mesh a piece type is drawn with: its turned body, or the knight's head."""
    return "piece_knight_head" if head else f"piece_{piece_type.value}"


def _add_piece_meshes(spec: mujoco.MjSpec, piece_types: set[PieceType], scale: float) -> None:
    """Load the drawn meshes of every piece type a scene uses, sized to its set.

    Args:
        spec: The scene under construction.
        piece_types: Types standing in the scene; the pawn needs no mesh.
        scale: Size of the piece set; see `piece_geoms`.
    """
    shapes: list[tuple[str, Mesh]] = [
        (_piece_mesh_name(t), lathe(PIECE_PROFILES[t])) for t in piece_types if t in PIECE_PROFILES
    ]
    if PieceType.KNIGHT in piece_types:
        shapes.append(
            (
                _piece_mesh_name(PieceType.KNIGHT, head=True),
                extrude(KNIGHT_HEAD_OUTLINE, KNIGHT_HEAD_HALF_THICKNESS),
            )
        )
    for name, (verts, faces) in shapes:
        mesh = spec.add_mesh(name=name)
        mesh.uservert = verts.ravel().tolist()
        mesh.userface = faces.ravel().tolist()
        mesh.scale = [0.001 * scale] * 3


@lru_cache(maxsize=4)
def mesh_vertices(body_name: str, mesh_name: str) -> npt.NDArray[np.float64]:
    """Read one collision mesh's vertices out of the vendored arm asset.

    Args:
        body_name: Body carrying the mesh.
        mesh_name: Mesh to read, matched against that body's collision geoms.

    Returns:
        Vertices as (n, 3) in the body's own frame, in metres, with the geom's own offset
        and rotation already applied.
    """
    model = mujoco.MjModel.from_xml_path(str(SO101_XML_PATH))
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    geom = next(
        g
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) == body
        and int(model.geom_dataid[g]) >= 0
        and int(model.geom_group[g]) == COLLISION_GROUP
        and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g]))
        == mesh_name
    )
    mesh = int(model.geom_dataid[geom])
    start = int(model.mesh_vertadr[mesh])
    vertices = model.mesh_vert[start : start + int(model.mesh_vertnum[mesh])].astype(np.float64)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    return np.asarray(model.geom_pos[geom] + vertices @ rotation.reshape(3, 3).T, dtype=np.float64)


def _slab_collision_mesh(
    spec: mujoco.MjSpec,
    body_name: str,
    mesh_name: str,
    axis: int,
    cuts: tuple[float, ...],
) -> None:
    """Replace one collision mesh with per-slab hulls of itself.

    MuJoCo collides a mesh as a single convex hull, which on these jaws fills the mouth a
    gripped piece occupies. Cutting the mesh into slabs and hulling each one keeps the
    collided shape close to the drawn one.

    Args:
        spec: Scene under construction, mutated in place.
        body_name: Body carrying the mesh to replace.
        mesh_name: Collision mesh to replace, also prefixing the slab names.
        axis: Which of the body frame's axes to cut across, as an index.
        cuts: Positions in metres along that axis to cut at. Slabs overlap by
            `SLAB_OVERLAP` either side, so a vertex on a cut belongs to both.
    """
    body = spec.body(body_name)
    vendored = next(
        geom
        for geom in body.geoms
        if geom.meshname == mesh_name and int(geom.group) == COLLISION_GROUP
    )
    vertices = mesh_vertices(body_name, mesh_name)
    span = vertices[:, axis]
    bounds = (float(span.min()), *cuts, float(span.max()))
    for i, (low, high) in enumerate(pairwise(bounds)):
        inside = vertices[(span >= low - SLAB_OVERLAP) & (span <= high + SLAB_OVERLAP)]
        name = f"{mesh_name}_slab{i}"
        mesh = spec.add_mesh(name=name)
        mesh.uservert = inside.flatten().tolist()
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            group=COLLISION_GROUP,
            mass=0.0,
            solref=list(GRIP_CONTACT_SOLREF),
            solimp=list(GRIP_CONTACT_SOLIMP),
        )
    spec.delete(vendored)


def _paint_printed_parts(spec: mujoco.MjSpec) -> None:
    """Draw every arm material except the servos' in the printed-part colour.

    Args:
        spec: The freshly loaded arm asset, before anything else adds materials to it.
    """
    for material in spec.materials:
        if not material.name.startswith(SERVO_MATERIAL_PREFIX):
            material.rgba = list(PRINTED_PART_RGBA)


def _split_hand_collision(spec: mujoco.MjSpec) -> None:
    """Give both jaws collision geometry that follows the meshes they are drawn from.

    Args:
        spec: Scene under construction, mutated in place.
    """
    _slab_collision_mesh(spec, GRIPPER_BODY_NAME, FIXED_FINGER_MESH, 2, FINGER_SLAB_CUTS)
    _slab_collision_mesh(spec, MOVING_JAW_BODY_NAME, MOVING_JAW_MESH, 1, JAW_SLAB_CUTS)


def _add_pinch_site(spec: mujoco.MjSpec, offset: float) -> None:
    """Add the pinch site to the gripper body, as the vendored frame shifted along the jaws.

    Orientation is copied rather than chosen. The grasp solver reads the approach direction
    off this site's own z axis, so rotating it would silently redefine what fingers-down
    means.

    Args:
        spec: Scene under construction, mutated in place.
        offset: Distance in metres to shift along the closing axis, from
            `pinch_offset_for`.
    """
    gripper = spec.body(GRIPPER_BODY_NAME)
    vendored = next(site for site in gripper.sites if site.name == GRIPPER_SITE_NAME)
    pos = np.array(vendored.pos, dtype=float)
    pos[0] += offset
    gripper.add_site(
        name=TCP_SITE_NAME,
        pos=pos.tolist(),
        quat=np.array(vendored.quat, dtype=float).tolist(),
        group=int(vendored.group),
    )


def build_scene(desc: SceneDescription) -> tuple[mujoco.MjModel, SceneIndex]:
    """Assemble the arm, table, board and pieces into one compiled scene.

    Args:
        desc: What to build: where the board stands and how large its squares are, which
            pieces are on it at what size, the shades of both, where the wrist camera is
            mounted, the arm's resting pose, and the pinch offset the hand is built for. The
            offset must match the piece the episode lifts, since the site it places is what
            every grasp is solved against.

    Returns:
        The compiled model and the name-to-id lookup into it. Take state from `make_data`
        rather than building it directly, so the arm starts at rest.
    """
    spec = mujoco.MjSpec.from_file(str(SO101_XML_PATH))
    _paint_printed_parts(spec)
    spec.visual.global_.offwidth = RENDER_OFFWIDTH
    spec.visual.global_.offheight = RENDER_OFFHEIGHT
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = FRICTION_IMPEDANCE_RATIO
    spec.option.noslip_iterations = NOSLIP_ITERATIONS
    gripper_actuator = spec.actuator(GRIPPER_JOINT_NAME)
    gripper_actuator.forcerange = GRIPPER_TORQUE_FRACTION * np.asarray(gripper_actuator.forcerange)
    _split_hand_collision(spec)
    _add_pinch_site(spec, desc.pinch_offset)

    worldbody = spec.worldbody
    worldbody.add_light(
        name="key", pos=[0.35, -0.35, 1.2], dir=[-0.3, 0.3, -1.0], diffuse=[0.7, 0.7, 0.7]
    )
    worldbody.add_light(
        name="fill", pos=[-0.2, 0.4, 1.0], dir=[0.4, -0.4, -1.0], diffuse=[0.25, 0.25, 0.25]
    )

    table = worldbody.add_body(
        name="table", pos=[TABLE_CENTER_X, 0.0, TABLE_TOP_Z - TABLE_HALF_THICKNESS]
    )
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[TABLE_HALF_EXTENT_X, TABLE_HALF_EXTENT_Y, TABLE_HALF_THICKNESS],
        rgba=list(TABLE_RGBA),
    )

    board_pose = desc.board_pose
    board_body = worldbody.add_body(
        name="board",
        pos=[board_pose.x, board_pose.y, TABLE_TOP_Z + BOARD_BASE_HALF_THICKNESS],
        quat=list(_yaw_quat(board_pose.yaw)),
    )
    board_half_extent = 4.0 * board_pose.square_pitch + BOARD_BORDER
    board_body.add_geom(
        name="board_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[board_half_extent, board_half_extent, BOARD_BASE_HALF_THICKNESS],
        rgba=list(desc.appearance.board_base_rgba),
    )

    board = Board()
    square_geom_names: dict[str, str] = {}
    for file_index, file_name in enumerate(FILES):
        for rank_index, rank_name in enumerate(RANKS):
            square = f"{file_name}{rank_name}"
            geom_name = f"sq_{square}"
            half_square = board_pose.square_pitch / 2.0 - SQUARE_MARGIN
            dark = (file_index + rank_index) % 2 == 0
            board_body.add_geom(
                name=geom_name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[half_square, half_square, SQUARE_HALF_THICKNESS],
                pos=[
                    (file_index - 3.5) * board_pose.square_pitch,
                    (rank_index - 3.5) * board_pose.square_pitch,
                    BOARD_BASE_HALF_THICKNESS,
                ],
                rgba=list(
                    desc.appearance.dark_square_rgba if dark else desc.appearance.light_square_rgba
                ),
            )
            square_geom_names[square] = geom_name

    _add_piece_meshes(spec, {p.piece_type for p in desc.pieces}, desc.piece_scale)
    piece_body_names: dict[str, str] = {}
    # Every piece faces the opponent's side of the board: black down the ranks, white up them.
    for placement in desc.pieces:
        pos = board.placement_to_world(placement, board_pose)
        name = f"piece_{placement.square}"
        facing = board_pose.yaw + (
            -np.pi / 2.0 if placement.color is PieceColor.BLACK else np.pi / 2.0
        )
        _add_piece(worldbody, name, placement, pos, desc.piece_scale, desc.appearance, facing)
        piece_body_names[placement.square] = name

    mount = desc.wrist_camera_mount
    gripper_body = spec.body(WRIST_CAMERA_BODY)
    gripper_body.add_camera(
        name=WRIST_CAMERA_NAME,
        pos=list(mount.pos),
        xyaxes=list(mount.xyaxes),
        fovy=mount.fovy,
    )

    for geom in spec.geoms:
        geom.friction[0] = CONTACT_FRICTION
    model = spec.compile()
    index = _build_scene_index(
        model, board, board_pose, square_geom_names, piece_body_names, desc.arm_qpos
    )

    return model, index


def _build_scene_index(
    model: mujoco.MjModel,
    board: Board,
    board_pose: BoardPose,
    square_geom_names: dict[str, str],
    piece_body_names: dict[str, str],
    arm_qpos: tuple[float, float, float, float, float],
) -> SceneIndex:
    """Resolve a compiled model's names into the ids the rest of the package uses.

    Args:
        model: Compiled scene to resolve names against.
        board: Board algebra carried through onto the index.
        board_pose: Where that board stands, carried through onto the index.
        square_geom_names: Geom name per square, from the board's assembly.
        piece_body_names: Body name per occupied square, from the pieces' assembly.
        arm_qpos: Resting arm angles in radians, ordered as the arm's joint names.

    Returns:
        The lookup, holding the arm's joints and actuators, the gripper's joint and its
        range, the TCP site, the wrist camera, and one id per square and per piece.
    """

    def body_id(name: str) -> int:
        """Resolve a body name to its id."""
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))

    def joint_id(name: str) -> int:
        """Resolve a joint name to its id."""
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))

    def actuator_id(name: str) -> int:
        """Resolve an actuator name to its id."""
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

    def geom_id(name: str) -> int:
        """Resolve a geom name to its id."""
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))

    def site_id(name: str) -> int:
        """Resolve a site name to its id."""
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name))

    def camera_id(name: str) -> int:
        """Resolve a camera name to its id."""
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name))

    gripper_joint = joint_id(GRIPPER_JOINT_NAME)
    gripper_range = model.jnt_range[gripper_joint]

    return SceneIndex(
        board=board,
        board_pose=board_pose,
        arm_joint_id={name: joint_id(name) for name in ARM_JOINT_NAMES},
        arm_actuator_id={name: actuator_id(name) for name in ARM_JOINT_NAMES},
        gripper_joint_id=gripper_joint,
        gripper_actuator_id=actuator_id(GRIPPER_JOINT_NAME),
        gripper_joint_range=(float(gripper_range[0]), float(gripper_range[1])),
        tcp_site_id=site_id(TCP_SITE_NAME),
        wrist_camera_id=camera_id(WRIST_CAMERA_NAME),
        board_body_id=body_id("board"),
        square_geom_id={sq: geom_id(nm) for sq, nm in square_geom_names.items()},
        piece_body_id={sq: body_id(nm) for sq, nm in piece_body_names.items()},
        arm_qpos=arm_qpos,
    )
