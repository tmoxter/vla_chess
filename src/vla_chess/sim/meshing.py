from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

Mesh = tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]

LATHE_SEGMENTS: Final = 40


def lathe(profile: Sequence[tuple[float, float]], segments: int = LATHE_SEGMENTS) -> Mesh:
    """Turn a side outline about the vertical axis into a closed mesh.

    Args:
        profile: (radius, height) pairs running from the axis, up the outside, back to the axis.
        segments: Facets around the axis.

    Returns:
        Vertices (n, 3) and outward-facing triangles (m, 3) of the solid.

    Raises:
        ValueError: If the outline does not start and end on the axis, or touches it between.
    """
    if profile[0][0] != 0.0 or profile[-1][0] != 0.0:
        raise ValueError("a turned profile has to start and end on the axis")
    if any(radius <= 0.0 for radius, _ in profile[1:-1]):
        raise ValueError("a turned profile may only touch the axis at its ends")
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    rings = profile[1:-1]
    verts = [(0.0, 0.0, profile[0][1])]
    for radius, height in rings:
        verts.extend((radius * np.cos(a), radius * np.sin(a), height) for a in angles)
    verts.append((0.0, 0.0, profile[-1][1]))
    top = len(verts) - 1

    def ring(k: int, j: int) -> int:
        return 1 + k * segments + j % segments

    faces = [(0, ring(0, j + 1), ring(0, j)) for j in range(segments)]
    for k in range(len(rings) - 1):
        for j in range(segments):
            a, b = ring(k, j), ring(k, j + 1)
            c, d = ring(k + 1, j), ring(k + 1, j + 1)
            faces.extend(((a, b, d), (a, d, c)))
    last = len(rings) - 1
    faces.extend((top, ring(last, j), ring(last, j + 1)) for j in range(segments))
    return _outward(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))


def extrude(outline: Sequence[tuple[float, float]], half_thickness: float) -> Mesh:
    """Thicken a side outline, drawn in the x-z plane, into a closed slab along y.

    Args:
        outline: (x, z) corners of a simple polygon, in either winding.
        half_thickness: Half the slab's thickness along y.

    Returns:
        Vertices (n, 3) and outward-facing triangles (m, 3) of the slab.
    """
    n = len(outline)
    xz = np.asarray(outline, dtype=np.float64)
    front = np.column_stack([xz[:, 0], np.full(n, half_thickness), xz[:, 1]])
    back = np.column_stack([xz[:, 0], np.full(n, -half_thickness), xz[:, 1]])
    caps = triangulate(outline)
    faces = [(a, b, c) for a, b, c in caps]
    faces += [(n + a, n + c, n + b) for a, b, c in caps]
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((i, n + i, n + j), (i, n + j, j)))
    verts = np.vstack([front, back])
    return _outward(verts, np.asarray(faces, dtype=np.int32))


def triangulate(polygon: Sequence[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Split a simple polygon into triangles by clipping ears.

    Args:
        polygon: Corners of a simple polygon, in either winding.

    Returns:
        Index triples into `polygon`, each counter-clockwise, covering it exactly.

    Raises:
        ValueError: If no ear can be found, which a simple polygon always has.
    """
    xy = np.asarray(polygon, dtype=np.float64)
    order = list(range(len(polygon)))
    nxt = np.roll(xy, -1, axis=0)
    if float((xy[:, 0] * nxt[:, 1] - xy[:, 1] * nxt[:, 0]).sum()) < 0.0:
        order.reverse()
    triangles: list[tuple[int, int, int]] = []
    while len(order) > 3:
        for k in range(len(order)):
            a, b, c = order[k - 1], order[k], order[(k + 1) % len(order)]
            if _cross(xy[a], xy[b], xy[c]) <= 0.0:
                continue
            others = (i for i in order if i not in (a, b, c))
            if any(_inside(xy[i], xy[a], xy[b], xy[c]) for i in others):
                continue
            triangles.append((a, b, c))
            order.pop(k)
            break
        else:
            raise ValueError("polygon has no ear; it is not simple")
    triangles.append((order[0], order[1], order[2]))
    return triangles


def _cross(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], c: npt.NDArray[np.float64]
) -> float:
    """Return twice the signed area of triangle abc; positive when counter-clockwise."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _inside(
    p: npt.NDArray[np.float64],
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    c: npt.NDArray[np.float64],
) -> bool:
    """Report whether p lies inside or on counter-clockwise triangle abc."""
    return _cross(a, b, p) >= 0.0 and _cross(b, c, p) >= 0.0 and _cross(c, a, p) >= 0.0


def _outward(verts: npt.NDArray[np.float64], faces: npt.NDArray[np.int32]) -> Mesh:
    """Flip every triangle if the mesh's signed volume says they face inward."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0.0:
        faces = faces[:, ::-1].copy()
    return verts, faces
