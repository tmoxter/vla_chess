from collections import Counter

import numpy as np
import pytest

from vla_chess.sim.meshing import extrude, lathe, triangulate
from vla_chess.sim.scene import KNIGHT_HEAD_OUTLINE, PIECE_PROFILES, PieceType

SQUARE = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
# A U shape: concave, so a fan from one vertex would cover the notch.
NOTCHED = [
    (0.0, 0.0),
    (3.0, 0.0),
    (3.0, 3.0),
    (2.0, 3.0),
    (2.0, 1.0),
    (1.0, 1.0),
    (1.0, 3.0),
    (0.0, 3.0),
]


def _volume(verts: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _closed(faces: np.ndarray) -> bool:
    edges = Counter()
    for tri in faces:
        for i in range(3):
            edges[tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))] += 1
    return all(count == 2 for count in edges.values())


def _polygon_area(points: list[tuple[float, float]]) -> float:
    xy = np.asarray(points)
    nxt = np.roll(xy, -1, axis=0)
    return 0.5 * float((xy[:, 0] * nxt[:, 1] - xy[:, 1] * nxt[:, 0]).sum())


@pytest.mark.parametrize("polygon", [SQUARE, NOTCHED, KNIGHT_HEAD_OUTLINE])
def test_triangulation_covers_the_polygon_exactly(polygon: list[tuple[float, float]]) -> None:
    triangles = triangulate(polygon)
    assert len(triangles) == len(polygon) - 2
    xy = np.asarray(polygon)
    covered = sum(_polygon_area([tuple(xy[i]) for i in tri]) for tri in triangles)
    assert covered == pytest.approx(abs(_polygon_area(polygon)))
    assert all(_polygon_area([tuple(xy[i]) for i in tri]) > 0.0 for tri in triangles)


def test_triangulation_accepts_either_winding() -> None:
    assert len(triangulate(list(reversed(NOTCHED)))) == len(NOTCHED) - 2


def test_a_lathed_cylinder_is_closed_and_has_the_cylinders_volume() -> None:
    verts, faces = lathe([(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 2.0)], segments=256)
    assert _closed(faces)
    assert _volume(verts, faces) == pytest.approx(2.0 * np.pi, rel=1e-3)


@pytest.mark.parametrize("piece_type", list(PIECE_PROFILES))
def test_every_piece_body_is_a_closed_outward_facing_solid(piece_type: PieceType) -> None:
    verts, faces = lathe(PIECE_PROFILES[piece_type])
    assert _closed(faces)
    assert _volume(verts, faces) > 0.0


def test_a_profile_must_start_and_end_on_the_axis() -> None:
    with pytest.raises(ValueError, match="axis"):
        lathe([(1.0, 0.0), (1.0, 2.0), (0.0, 2.0)])


def test_an_extruded_outline_is_closed_and_as_thick_as_asked() -> None:
    verts, faces = extrude(NOTCHED, half_thickness=0.5)
    assert _closed(faces)
    assert _volume(verts, faces) == pytest.approx(abs(_polygon_area(NOTCHED)) * 1.0)
    assert verts[:, 1].min() == pytest.approx(-0.5)
    assert verts[:, 1].max() == pytest.approx(0.5)


def test_the_extruded_knight_head_is_an_outward_facing_solid() -> None:
    verts, faces = extrude(KNIGHT_HEAD_OUTLINE, half_thickness=5.0)
    assert _closed(faces)
    assert _volume(verts, faces) > 0.0
