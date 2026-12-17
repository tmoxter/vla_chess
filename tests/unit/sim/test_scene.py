import mujoco
import numpy as np
import pytest

from vla_chess.grasp.solver import GRASP_HEIGHT
from vla_chess.sim.meshing import lathe
from vla_chess.sim.scene import (
    APPROACH_MARGIN,
    COLLISION_GROUP,
    CONTACT_FRICTION,
    DEFAULT_BOARD_POSE,
    DEFAULT_GRIP_RADIUS,
    DEFAULT_PINCH_OFFSET,
    FIXED_FACE_INSET,
    FRICTION_IMPEDANCE_RATIO,
    GRIP_CONTACT_SOLIMP,
    GRIP_CONTACT_SOLREF,
    GRIP_SQUEEZE,
    GRIPPER_BODY_NAME,
    GRIPPER_TORQUE_FRACTION,
    MOVING_JAW_BODY_NAME,
    NOSLIP_ITERATIONS,
    PIECE_PROFILES,
    PRINTED_PART_RGBA,
    SERVO_MATERIAL_PREFIX,
    SO101_XML_PATH,
    VISUAL_GROUP,
    Appearance,
    Board,
    BoardPose,
    PieceColor,
    PiecePlacement,
    PieceType,
    SceneDescription,
    _radius_at,
    build_scene,
    denormalize_gripper,
    grip_command,
    grip_radius,
    jaw_gap,
    normalize_gripper,
    piece_geoms,
    pinch_offset_for,
    ready_command,
)

RNG = np.random.default_rng(0)


def random_poses(n: int) -> list[BoardPose]:
    """`n` board poses with position within a plausible table region and yaw in [-pi, pi]."""
    poses = []
    for _ in range(n):
        x = float(RNG.uniform(0.05, 0.5))
        y = float(RNG.uniform(-0.3, 0.3))
        yaw = float(RNG.uniform(-np.pi, np.pi))
        pitch = float(RNG.uniform(0.02, 0.06))
        poses.append(BoardPose(x, y, yaw, pitch))
    return poses


class TestBoardPose:
    def test_rejects_nonpositive_pitch(self) -> None:
        with pytest.raises(ValueError, match="square_pitch"):
            BoardPose(0.0, 0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="square_pitch"):
            BoardPose(0.0, 0.0, 0.0, -0.01)


class TestBoardSquares:
    def test_lists_all_64_squares(self) -> None:
        board = Board()
        squares = board.squares()
        assert len(squares) == 64
        assert len(set(squares)) == 64
        assert "a1" in squares
        assert "h8" in squares

    def test_rejects_invalid_square_name(self) -> None:
        board = Board()
        pose = BoardPose(0.3, 0.0, 0.0, 0.05)
        with pytest.raises(ValueError, match="not a valid square"):
            board.square_to_world("i1", pose)
        with pytest.raises(ValueError, match="not a valid square"):
            board.square_to_world("a9", pose)
        with pytest.raises(ValueError, match="not a valid square"):
            board.square_to_world("a", pose)


class TestRoundTrip:
    @pytest.mark.parametrize("pose", random_poses(20))
    def test_world_to_square_inverts_square_to_world(self, pose: BoardPose) -> None:
        board = Board()
        for square in board.squares():
            world = board.square_to_world(square, pose)
            assert board.world_to_square(world, pose) == square


class TestBoundaries:
    def test_small_offset_stays_on_square(self) -> None:
        board = Board()
        pose = BoardPose(0.3, 0.0, 0.0, 0.05)
        centre = board.square_to_world("d4", pose)
        offset = centre.copy()
        offset[0] += 0.45 * pose.square_pitch
        assert board.world_to_square(offset, pose) == "d4"

    def test_large_offset_moves_to_adjacent_square(self) -> None:
        board = Board()
        pose = BoardPose(0.3, 0.0, 0.0, 0.05)
        centre = board.square_to_world("d4", pose)
        offset = centre.copy()
        offset[0] += 0.55 * pose.square_pitch
        assert board.world_to_square(offset, pose) == "e4"

    def test_far_off_board_is_none(self) -> None:
        board = Board()
        pose = BoardPose(0.3, 0.0, 0.0, 0.05)
        centre = board.square_to_world("a1", pose)
        far = centre.copy()
        far[0] -= 3 * pose.square_pitch
        assert board.world_to_square(far, pose) is None


class TestSquareToWorld:
    def test_spacing_matches_configured_pitch(self) -> None:
        board = Board()
        pose = BoardPose(0.3, 0.0, 0.0, 0.05)
        a1 = board.square_to_world("a1", pose)
        b1 = board.square_to_world("b1", pose)
        a2 = board.square_to_world("a2", pose)
        assert np.linalg.norm(b1 - a1) == pytest.approx(pose.square_pitch, abs=1e-9)
        assert np.linalg.norm(a2 - a1) == pytest.approx(pose.square_pitch, abs=1e-9)

    def test_z_is_the_board_surface_height(self) -> None:
        board = Board(surface_height=0.123)
        pose = BoardPose(0.3, 0.0, 0.4, 0.05)
        for square in ("a1", "h8", "d4"):
            assert board.square_to_world(square, pose)[2] == pytest.approx(0.123)


class TestGripperNormalization:
    def test_round_trips(self) -> None:
        joint_range = (-0.1745, 1.7453)
        for value in (0.0, 12.5, 50.0, 87.0, 100.0):
            qpos = denormalize_gripper(value, joint_range)
            assert normalize_gripper(qpos, joint_range) == pytest.approx(value)

    def test_endpoints(self) -> None:
        joint_range = (-0.1745, 1.7453)
        assert normalize_gripper(joint_range[0], joint_range) == pytest.approx(0.0)
        assert normalize_gripper(joint_range[1], joint_range) == pytest.approx(100.0)


class TestSceneDescription:
    def test_rejects_two_pieces_on_the_same_square(self) -> None:
        with pytest.raises(ValueError, match="e4"):
            SceneDescription(
                pieces=(
                    PiecePlacement("e4", PieceType.PAWN, PieceColor.WHITE),
                    PiecePlacement("e4", PieceType.ROOK, PieceColor.BLACK),
                )
            )

    def test_accepts_disjoint_squares(self) -> None:
        desc = SceneDescription(
            pieces=(
                PiecePlacement("e4", PieceType.PAWN, PieceColor.WHITE),
                PiecePlacement("e5", PieceType.PAWN, PieceColor.BLACK),
            )
        )
        assert len(desc.pieces) == 2


class TestGripRadius:
    """What the jaws close on is the widest thing between the fingers, not the stem."""

    def radii(self) -> dict[PieceType, float]:
        return {piece_type: grip_radius(piece_type, GRASP_HEIGHT) for piece_type in PieceType}

    def test_every_piece_type_offers_the_fingers_something_at_grasp_height(self) -> None:
        assert set(self.radii()) == set(PieceType)
        assert all(radius > 0.0 for radius in self.radii().values())

    # The pawn is the case that taught this: its head is 1 mm wider than the stem the TCP sits
    # beside, stands inside the fingers' own band, and so is what the faces actually bear on.
    def test_a_pawn_is_gripped_by_its_head_not_its_stem(self) -> None:
        assert grip_radius(PieceType.PAWN, GRASP_HEIGHT) == pytest.approx(0.010)

    # The default is what a scene gets when the caller names no piece, so nothing in the set
    # may be wider than it.
    def test_the_default_grip_radius_covers_the_piece_set(self) -> None:
        assert max(self.radii().values()) <= DEFAULT_GRIP_RADIUS + 1e-9


class TestPieceScale:
    """A piece set drawn at another size is the same shape, scaled about its base."""

    @pytest.mark.parametrize("piece_type", list(PieceType))
    def test_every_primitive_grows_about_the_base(self, piece_type: PieceType) -> None:
        for nominal, scaled in zip(
            piece_geoms(piece_type), piece_geoms(piece_type, 1.1), strict=True
        ):
            assert scaled.shape == nominal.shape
            assert scaled.size == pytest.approx(tuple(1.1 * v for v in nominal.size))
            assert scaled.pos == pytest.approx(tuple(1.1 * v for v in nominal.pos))
            assert scaled.mass == pytest.approx(1.1**3 * nominal.mass)

    def test_unit_scale_is_the_nominal_set(self) -> None:
        assert piece_geoms(PieceType.PAWN, 1.0) == piece_geoms(PieceType.PAWN)

    def test_a_scale_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="scale"):
            piece_geoms(PieceType.PAWN, 0.0)

    def test_a_scaled_pawn_is_gripped_by_its_scaled_head(self) -> None:
        assert grip_radius(PieceType.PAWN, 1.1 * GRASP_HEIGHT, 1.1) == pytest.approx(0.011)

    def test_the_built_pieces_carry_the_scene_scale(self) -> None:
        pawn = PiecePlacement("d7", PieceType.PAWN, PieceColor.BLACK)
        model, _ = build_scene(SceneDescription(pieces=(pawn,), piece_scale=0.9))
        head = piece_geoms(PieceType.PAWN, 0.9)[-1]
        geom = model.geom("piece_d7_g2")
        assert geom.size[0] == pytest.approx(head.size[0])
        assert geom.pos[2] == pytest.approx(head.pos[2])

    def test_a_scene_rejects_a_nonpositive_scale(self) -> None:
        with pytest.raises(ValueError, match="piece_scale"):
            SceneDescription(piece_scale=0.0)


class TestDrawnPieces:
    """Pieces other than the pawn are drawn as meshes over hidden collision primitives."""

    @staticmethod
    def _scene(*placements: PiecePlacement) -> mujoco.MjModel:
        model, _ = build_scene(SceneDescription(pieces=placements))
        return model

    @staticmethod
    def _geoms(model: mujoco.MjModel, body: str) -> list[int]:
        body_id = model.body(body).id
        return [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body_id]

    @pytest.mark.parametrize("piece_type", list(PieceType))
    def test_the_drawn_geoms_neither_collide_nor_weigh(self, piece_type: PieceType) -> None:
        model = self._scene(PiecePlacement("d4", piece_type, PieceColor.WHITE))
        drawn = [
            g for g in self._geoms(model, "piece_d4") if model.geom(g).name.startswith("piece_d4_v")
        ]
        assert any(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in drawn)
        for g in drawn:
            assert model.geom_group[g] == VISUAL_GROUP
            assert model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
        nominal = sum(geom.mass for geom in piece_geoms(piece_type))
        assert model.body_mass[model.body("piece_d4").id] == pytest.approx(nominal)

    @pytest.mark.parametrize("piece_type", list(PieceType))
    def test_the_collision_primitives_are_hidden(self, piece_type: PieceType) -> None:
        model = self._scene(PiecePlacement("d4", piece_type, PieceColor.WHITE))
        names = [f"piece_d4_g{i}" for i in range(len(piece_geoms(piece_type)))]
        assert all(model.geom(name).group == COLLISION_GROUP for name in names)

    def test_the_pawn_is_drawn_inside_the_primitives_it_collides_as(self) -> None:
        verts, _ = lathe(PIECE_PROFILES[PieceType.PAWN])
        radius = np.hypot(verts[:, 0], verts[:, 1]) / 1000.0
        height = verts[:, 2] / 1000.0
        bound = np.zeros_like(radius)
        for geom in piece_geoms(PieceType.PAWN):
            bound = np.maximum(bound, [_radius_at(geom, h) for h in height])
        assert np.all(radius <= bound + 1e-6)

    def test_the_pawn_is_drawn_with_the_head_the_jaws_close_on(self) -> None:
        profile = PIECE_PROFILES[PieceType.PAWN]
        head = piece_geoms(PieceType.PAWN)[-1]
        widest = max(r for r, z in profile if z > 0.034 * 1000)
        assert widest / 1000.0 == pytest.approx(head.size[0], abs=1e-4)

    @pytest.mark.parametrize(
        ("color", "forward"), [(PieceColor.BLACK, -1.0), (PieceColor.WHITE, 1.0)]
    )
    def test_a_knight_looks_toward_the_opponent(self, color: PieceColor, forward: float) -> None:
        model = self._scene(PiecePlacement("d4", PieceType.KNIGHT, color))
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        snout = model.geom("piece_d4_g3").id
        base = model.body("piece_d4").id
        offset = data.geom_xpos[snout] - data.xpos[base]
        rank_axis = np.array([-np.sin(DEFAULT_BOARD_POSE.yaw), np.cos(DEFAULT_BOARD_POSE.yaw), 0.0])
        assert forward * float(offset @ rank_axis) > 0.005


class TestAppearance:
    """Board and piece shades come from the scene's appearance."""

    SHADES = Appearance(
        light_square_rgba=(0.8, 0.7, 0.6, 1.0),
        dark_square_rgba=(0.3, 0.2, 0.1, 1.0),
        board_base_rgba=(0.2, 0.15, 0.1, 1.0),
        white_piece_rgba=(0.85, 0.8, 0.75, 1.0),
        black_piece_rgba=(0.15, 0.1, 0.05, 1.0),
    )

    def test_squares_base_and_pieces_take_their_shades(self) -> None:
        pieces = (
            PiecePlacement("d7", PieceType.PAWN, PieceColor.BLACK),
            PiecePlacement("e2", PieceType.PAWN, PieceColor.WHITE),
        )
        model, _ = build_scene(SceneDescription(pieces=pieces, appearance=self.SHADES))
        assert model.geom("sq_a1").rgba == pytest.approx(self.SHADES.dark_square_rgba)
        assert model.geom("sq_b1").rgba == pytest.approx(self.SHADES.light_square_rgba)
        assert model.geom("board_base").rgba == pytest.approx(self.SHADES.board_base_rgba)
        assert model.geom("piece_d7_g0").rgba == pytest.approx(self.SHADES.black_piece_rgba)
        assert model.geom("piece_e2_g0").rgba == pytest.approx(self.SHADES.white_piece_rgba)

    def test_a_shade_must_be_an_opaque_colour(self) -> None:
        with pytest.raises(ValueError, match="light_square_rgba"):
            Appearance(
                light_square_rgba=(1.2, 0.7, 0.6, 1.0),
                dark_square_rgba=(0.3, 0.2, 0.1, 1.0),
                board_base_rgba=(0.2, 0.15, 0.1, 1.0),
                white_piece_rgba=(0.85, 0.8, 0.75, 1.0),
                black_piece_rgba=(0.15, 0.1, 0.05, 1.0),
            )


class TestPinchOffset:
    """The pinch site is the middle of the jaws when they are closed on the piece."""

    def test_a_piece_ends_up_centred_between_the_faces(self) -> None:
        for piece_type in PieceType:
            radius = grip_radius(piece_type, GRASP_HEIGHT)
            offset = pinch_offset_for(radius)
            # The fixed face lands a squeeze inside the piece's own surface, and the jaw closes
            # to a gap of the same depth on the other side, so the two are symmetric about the
            # site rather than one of them holding the piece against the other.
            face_to_axis = offset - FIXED_FACE_INSET
            assert radius - face_to_axis == pytest.approx(GRIP_SQUEEZE / 2.0)

    def test_the_default_offset_follows_the_same_rule(self) -> None:
        assert pinch_offset_for(DEFAULT_GRIP_RADIUS) == pytest.approx(DEFAULT_PINCH_OFFSET)


class TestJawCommands:
    """What the hand is told to do with the piece between its fingers."""

    RANGE = (-0.17453297762778586, 1.7453291995659765)
    STANDOFF = 0.005

    def commands(self, piece_type: PieceType) -> tuple[float, float]:
        radius = grip_radius(piece_type, GRASP_HEIGHT)
        return (
            grip_command(radius, self.RANGE),
            ready_command(radius, self.STANDOFF, self.RANGE),
        )

    def test_every_piece_can_be_gripped_and_approached_within_the_joint(self) -> None:
        for piece_type in PieceType:
            for command in self.commands(piece_type):
                assert 0.0 < command < 100.0, piece_type.value

    def test_the_approach_opening_is_wider_than_the_grip(self) -> None:
        for piece_type in PieceType:
            grip, ready = self.commands(piece_type)
            assert ready > grip, piece_type.value

    # Opening fully swings the jaw 100 mm past the pinch, through whatever stands on the next
    # square; the approach opening has to stay far short of it. See docs/trajectory.md.
    def test_the_approach_opening_stays_well_short_of_the_stop(self) -> None:
        for piece_type in PieceType:
            assert self.commands(piece_type)[1] < 50.0, piece_type.value

    def test_the_approach_opening_admits_the_piece_and_its_standoff(self) -> None:
        for piece_type in PieceType:
            radius = grip_radius(piece_type, GRASP_HEIGHT)
            _, ready = self.commands(piece_type)
            gap = jaw_gap(denormalize_gripper(ready, self.RANGE))
            assert gap == pytest.approx(2 * radius + self.STANDOFF + APPROACH_MARGIN)

    def test_a_wider_piece_is_gripped_with_the_jaws_further_apart(self) -> None:
        pawn = grip_command(grip_radius(PieceType.PAWN, GRASP_HEIGHT), self.RANGE)
        rook = grip_command(grip_radius(PieceType.ROOK, GRASP_HEIGHT), self.RANGE)
        assert grip_radius(PieceType.ROOK, GRASP_HEIGHT) > grip_radius(PieceType.PAWN, GRASP_HEIGHT)
        assert rook > pawn


class TestArmColour:
    """The printed parts of the arm are drawn in the colour of the physical arm."""

    def test_every_printed_part_is_drawn_in_the_printed_colour(self) -> None:
        model, _ = build_scene(SceneDescription())
        printed = [
            model.mat_rgba[i]
            for i in range(model.nmat)
            if model.material(i).name.endswith("_so101_v1_material")
            or model.material(i).name.endswith("_so101_v2_material")
        ]
        assert printed
        np.testing.assert_allclose(printed, [PRINTED_PART_RGBA] * len(printed))

    def test_the_servos_keep_their_own_colour(self) -> None:
        vendored = mujoco.MjModel.from_xml_path(str(SO101_XML_PATH))
        model, _ = build_scene(SceneDescription())
        servos = [
            model.material(i).name
            for i in range(model.nmat)
            if model.material(i).name.startswith(SERVO_MATERIAL_PREFIX)
        ]
        assert servos
        for name in servos:
            np.testing.assert_allclose(model.material(name).rgba, vendored.material(name).rgba)


class TestContactModel:
    """MuJoCo's defaults let a correctly-sized pinch creep, and the piece slides out of it."""

    def test_the_scene_resolves_friction_as_stiffly_as_the_normal_direction(self) -> None:
        model, _ = build_scene(SceneDescription())
        assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        assert model.opt.impratio == pytest.approx(FRICTION_IMPEDANCE_RATIO)

    def test_the_scene_removes_the_slip_soft_friction_leaves_in_a_held_pinch(self) -> None:
        model, _ = build_scene(SceneDescription())
        assert NOSLIP_ITERATIONS > 0
        assert model.opt.noslip_iterations == NOSLIP_ITERATIONS

    def test_every_surface_slides_at_the_contact_friction(self) -> None:
        model, _ = build_scene(SceneDescription())
        np.testing.assert_allclose(model.geom_friction[:, 0], CONTACT_FRICTION)

    def test_the_jaw_faces_and_the_pieces_collide_stiffly(self) -> None:
        model, index = build_scene(
            SceneDescription(pieces=(PiecePlacement("e2", PieceType.PAWN, PieceColor.WHITE),))
        )
        hands = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in (GRIPPER_BODY_NAME, MOVING_JAW_BODY_NAME)
        }
        faces = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in hands
            and "_slab" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
        ]
        piece = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == index.piece_body_id["e2"] and model.geom_contype[g] != 0
        ]
        assert faces and piece
        for g in faces + piece:
            np.testing.assert_allclose(model.geom_solref[g], GRIP_CONTACT_SOLREF)
            np.testing.assert_allclose(model.geom_solimp[g], GRIP_CONTACT_SOLIMP)

    def test_the_gripper_servo_is_held_to_its_torque_fraction(self) -> None:
        model, index = build_scene(SceneDescription())
        vendored = mujoco.MjModel.from_xml_path(str(SO101_XML_PATH))
        np.testing.assert_allclose(
            model.actuator_forcerange[index.gripper_actuator_id],
            GRIPPER_TORQUE_FRACTION * vendored.actuator_forcerange[index.gripper_actuator_id],
        )


class TestPlacementToWorld:
    pose = BoardPose(0.3, 0.0, np.pi / 2, 0.05)

    def test_a_centred_piece_stands_on_its_square_centre(self) -> None:
        board = Board()
        placement = PiecePlacement("d7", PieceType.PAWN, PieceColor.BLACK)
        np.testing.assert_array_equal(
            board.placement_to_world(placement, self.pose), board.square_to_world("d7", self.pose)
        )

    def test_the_offset_runs_along_the_files_and_ranks_of_the_turned_board(self) -> None:
        board = Board()
        centre = board.square_to_world("d7", self.pose)
        toward_e = board.square_to_world("e7", self.pose) - centre
        toward_8 = board.square_to_world("d8", self.pose) - centre
        placement = PiecePlacement("d7", PieceType.PAWN, PieceColor.BLACK, offset=(0.01, -0.005))
        np.testing.assert_allclose(
            board.placement_to_world(placement, self.pose),
            centre + 0.2 * toward_e - 0.1 * toward_8,
            atol=1e-12,
        )

    def test_the_built_piece_stands_where_its_placement_puts_it(self) -> None:
        placement = PiecePlacement("d7", PieceType.PAWN, PieceColor.BLACK, offset=(0.006, 0.004))
        desc = SceneDescription(pieces=(placement,))
        model, index = build_scene(desc)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        expected = index.board.placement_to_world(placement, index.board_pose)
        np.testing.assert_allclose(
            data.xpos[index.piece_body_id["d7"]][:2], expected[:2], atol=1e-9
        )


def test_pose_arm_puts_the_joints_and_their_actuators_at_the_pose() -> None:
    from vla_chess.sim.scene import ARM_JOINT_NAMES, make_data, pose_arm

    model, index = build_scene(SceneDescription())
    data = make_data(model, index)
    pose = tuple(value + 0.05 for value in index.arm_qpos)
    pose_arm(model, data, index, pose)
    for name, value in zip(ARM_JOINT_NAMES, pose, strict=True):
        assert data.qpos[model.jnt_qposadr[index.arm_joint_id[name]]] == pytest.approx(value)
        assert data.ctrl[index.arm_actuator_id[name]] == pytest.approx(value)


def test_arm_joint_limits_are_the_models_ranges_in_joint_order() -> None:
    from vla_chess.sim.scene import ARM_JOINT_NAMES, arm_joint_limits

    model, index = build_scene(SceneDescription())
    limits = arm_joint_limits(model, index)
    assert len(limits) == len(ARM_JOINT_NAMES)
    for name, (lo, hi) in zip(ARM_JOINT_NAMES, limits, strict=True):
        assert (lo, hi) == tuple(model.jnt_range[index.arm_joint_id[name]])
        assert lo < hi
