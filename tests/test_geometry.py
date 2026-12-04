import math

from drifting_agent.geometry import (
    Segment,
    bboxes_overlap,
    cast_rays,
    corner_segments,
    quadrant_flags,
    rotated_corners,
    select_by_quadrants,
)


def test_segment_intersection_and_point() -> None:
    crossing = Segment(0, 0, 10, 10)
    other = Segment(0, 10, 10, 0)
    assert crossing.intersects(other)
    assert crossing.intersection_point(other) == (5, 5)


def test_parallel_and_disjoint_segments() -> None:
    assert not Segment(0, 0, 10, 0).intersects(Segment(0, 1, 10, 1))
    assert not Segment(0, 0, 2, 0).intersects(Segment(5, -1, 5, 1))
    assert bboxes_overlap((0, 0, 2, 2), (1, 1, 3, 3))
    assert not bboxes_overlap((0, 0, 2, 2), (3, 3, 4, 4))


def test_degenerate_segment_rejected() -> None:
    try:
        Segment(1, 1, 1, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate endpoints should raise")


def test_ray_casting_returns_closest_wall() -> None:
    walls = [Segment(5, -10, 5, 10), Segment(8, -10, 8, 10)]
    # The three-ray fan points down, ahead, and up: only the middle ray hits.
    distances = cast_rays((0, 0), 0.0, 3, walls, 100.0)
    expected = [100.0, 5.0, 100.0]
    assert all(math.isclose(a, b) for a, b in zip(distances, expected, strict=True))
    assert math.isclose(cast_rays((0, 0), 0.0, 1, walls[1:], 100.0)[0], 8.0)


def test_ray_casting_uses_bounding_box_culling() -> None:
    walls = [Segment(5, 5, 6, 6)]  # behind a ray pointing right
    assert cast_rays((0, 0), 0.0, 1, walls, 10.0) == [10.0]


def test_rotated_corners_and_quadrants() -> None:
    corners = rotated_corners(0, 0, 0.0, 10, 4)
    assert len(corners) == 4
    edges = corner_segments(corners)
    assert len(edges) == 4
    neighbours = zip(edges, edges[1:] + edges[:1], strict=True)
    assert all(edge.intersects(other) for edge, other in neighbours)
    assert quadrant_flags(1, 1, 10, 10) == [True, False, False, False]
    assert quadrant_flags(9, 9, 10, 10) == [False, False, False, True]


def test_select_by_quadrants() -> None:
    segments = [Segment(1, 1, 2, 2), Segment(8, 8, 9, 9)]
    flags = [[True, False, False, False], [False, False, False, True]]
    selected = select_by_quadrants(segments, flags, [True, False, False, False])
    assert selected == [segments[0]]
