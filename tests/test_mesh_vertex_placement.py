"""A mesh vertex goes where the field itself changes side, not where two samples say.

Marching cubes places a crossing by the samples at the ends of its grid edge.
That is wrong wherever one of them measures to something nearer than the face
the edge crosses: in a wall under two voxels thick, and beside a face that two
touching pieces of one solid share. A block drawn as a stack of plates one
voxel thick lost half its volume that way.

The side of a sample that reads zero is asked of the field as well, so that a
hole whose cutter starts flush with a face stays open.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("skimage")

from software_defined_matter import (  # noqa: E402
    MaterialRegion,
    Part,
    sdf_op,
    sdf_primitive,
    sdf_transform,
)
from software_defined_matter._meshing import MeshCleanupConfig  # noqa: E402
from software_defined_matter._meshing.mesh import cleanup_mesh, extract_mesh  # noqa: E402
from software_defined_matter._meshing.topology import (  # noqa: E402
    edge_census,
    euler_characteristic,
    n_bodies,
)
from software_defined_matter.export import export_part  # noqa: E402
from software_defined_matter.grid_sampling import (  # noqa: E402
    BBox3,
    bind_sdf,
    eval_chunked,
    make_grid,
)
from tests.conftest import PRIMITIVES  # noqa: E402

VOXEL = 1.0
#: A vertex may sit a thousandth of a voxel off its place. Over the surface of
#: the blocks below, all of it on the same side, that is this part of a volume.
VOLUME_TOL = 1e-3

#: A face on a plane of the grid reads as the level within float32 rounding.
LEVEL_TOL = 1e-5

LOW, HIGH = (0.4, 0.4, 0.5), (10.4, 3.6, 7.5)


def _box(low, high):
    half = [0.5 * (b - a) for a, b in zip(low, high, strict=True)]
    middle = [0.5 * (b + a) for a, b in zip(low, high, strict=True)]
    return sdf_transform("translate", sdf_primitive("box", b=half), t=middle)


def _cut_at(x=(), y=(), z=(), low=LOW, high=HIGH):
    """The box from ``low`` to ``high``, drawn as the boxes between those cuts."""
    sides = [(a, *cuts, b) for a, cuts, b in zip(low, (x, y, z), high, strict=True)]
    return sdf_op(
        "union",
        [
            _box(
                [side[n] for side, n in zip(sides, at, strict=True)],
                [side[n + 1] for side, n in zip(sides, at, strict=True)],
            )
            for at in np.ndindex(*(len(side) - 1 for side in sides))
        ],
    )


def _part(*trees):
    regions = [
        MaterialRegion(material_id=n, name=f"m{n}", sdf_tree=tree) for n, tree in enumerate(trees)
    ]
    return Part(name="p", materials=regions)


def _field(tree):
    """``tree``'s field at any points, which the mesher takes for its samples and its vertices."""
    return partial(eval_chunked, bind_sdf(tree, _part(tree)))


def _raw_mesh(field, low, high, voxel=VOXEL):
    """Meshed on a grid laid as given and not from the part."""
    points, shape = make_grid(BBox3(np.asarray(low, float), np.asarray(high, float)), voxel)
    return extract_mesh(field(points).reshape(shape), low, voxel, field=field)


def _mesh(field, low, high, voxel=VOXEL):
    return cleanup_mesh(_raw_mesh(field, low, high, voxel), MeshCleanupConfig())


def _block_mesh(tree):
    """Meshed on a grid whose planes are whole numbers, so that a seam at 4 lies on one."""
    return _mesh(_field(tree), (-2.0, -2.0, -2.0), (13.0, 6.0, 10.0))


def _volume(mesh):
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False).volume


# ---------------------------------------------------------------------------
# Where a vertex goes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(PRIMITIVES))
def test_the_field_changes_side_at_every_vertex_on_a_grid_line(name):
    """Read off the mesh and the field alone, a step to either side along the line."""
    kwargs, half = PRIMITIVES[name]
    field = _field(sdf_primitive(name, **kwargs))
    voxel = 2.0 * half / 50.0
    low = np.full(3, -half)
    vertices = _raw_mesh(field, low, -low, voxel).vertices

    steps = (vertices - low) / voxel
    along = np.abs(steps - np.round(steps)) > 1e-5
    on_a_line = along.sum(axis=1) <= 1  # the others sit inside an ambiguous cell
    assert on_a_line.mean() > 0.9
    # A vertex at a node lies on each line through it, and one of them will do.
    ways = 2e-3 * voxel * np.stack([-np.eye(3), np.eye(3)])
    beside = (vertices + ways[:, :, None]).reshape(-1, 3)
    before, after = (field(beside) <= LEVEL_TOL).reshape(2, 3, -1)
    assert np.all(np.any(before != after, axis=0)[on_a_line])


def test_a_ball_keeps_its_vertices_on_its_surface():
    """The samples alone put them up to a hundredth of a voxel inside."""
    mesh = _mesh(_field(sdf_primitive("sphere", r=5.0)), (-6.0,) * 3, (6.0,) * 3, voxel=0.5)
    off = np.linalg.norm(mesh.vertices, axis=1) - 5.0
    assert np.abs(off).max() < 1e-3 * 0.5


@pytest.mark.parametrize("thickness", [1.05, 1.25, 1.5])
@pytest.mark.parametrize("height", [0.05, 0.3, 0.55, 0.8])
def test_a_plate_under_two_voxels_keeps_its_thickness(thickness, height):
    """By the samples alone it came out up to 29% too thin."""
    plate = _field(_box((0.5, 0.5, height), (12.5, 12.5, height + thickness)))
    vertices = _mesh(plate, (-2.0,) * 3, (15.0, 15.0, 5.0)).vertices
    middle = vertices[np.all(np.abs(vertices[:, :2] - 6.5) < 3.0, axis=1), 2]
    assert middle.max() - middle.min() == pytest.approx(thickness, abs=2e-3)


def test_a_field_that_is_no_distance_is_placed_as_well():
    """Its size is off by a factor that changes from place to place. Its sides are right."""
    ball = _field(sdf_primitive("sphere", r=5.0))

    def scaled(points):
        return ball(points) * (3.0 + 2.0 * np.sin(9.0 * points[:, 0]))

    mesh = _mesh(scaled, (-6.5,) * 3, (6.5,) * 3)
    assert np.linalg.norm(mesh.vertices, axis=1) == pytest.approx(5.0, abs=1e-3)


@pytest.mark.parametrize("away", [0.0, 64.0])
def test_crossings_around_a_node_stay_apart(away):
    """Every face lies on a plane of the grid, so three crossings meet at each corner.

    Put on the node itself they are one vertex to cleanup, which drops the
    triangles between them.
    """
    low = np.full(3, away)
    high = low + [4.0, 3.0, 2.0]
    raw = _raw_mesh(_field(_box(low, high)), low - 2.0, high + 2.0)
    cleaned = cleanup_mesh(raw, MeshCleanupConfig())
    assert len(cleaned.vertices) == len(raw.vertices)
    assert len(cleaned.faces) == len(raw.faces)
    assert _volume(cleaned) == pytest.approx(24.0, rel=VOLUME_TOL)


# ---------------------------------------------------------------------------
# A solid drawn as pieces that touch
# ---------------------------------------------------------------------------

THIRD = 1.0 / 3.0
DRAWN = {
    "in two": _cut_at(z=(4.0,)),
    "in two, the seam a rounding step off its plane": _cut_at(z=(4.00001,)),
    "in two, the seam a thousandth of a voxel off its plane": _cut_at(z=(4.001,)),
    "in two, the seam a third of a voxel off its plane": _cut_at(z=(4.0 + THIRD,)),
    "in two, the seam half way between planes": _cut_at(z=(4.5,)),
    "in four": _cut_at(y=(2.0,), z=(4.0,)),
    "in eight": _cut_at(x=(6.0,), y=(2.0,), z=(4.0,)),
    "as a T": sdf_op(
        "union",
        [
            _box(LOW, (10.4, 3.6, 4.0)),
            _box((0.4, 0.4, 4.0), (10.4, 2.0, 7.5)),
            _box((0.4, 2.0, 4.0), HIGH),
        ],
    ),
    "as plates one voxel thick": _cut_at(z=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)),
}


@pytest.mark.parametrize("name", DRAWN, ids=lambda name: name.replace(" ", "-"))
def test_a_block_drawn_in_touching_pieces_meshes_as_the_block(name):
    whole, drawn = _block_mesh(_box(LOW, HIGH)), _block_mesh(DRAWN[name])
    assert _volume(drawn) == pytest.approx(_volume(whole), rel=VOLUME_TOL)
    assert n_bodies(drawn.faces) == 1
    assert euler_characteristic(drawn.faces) == 2
    assert edge_census(drawn.faces).is_closed_manifold


@pytest.mark.parametrize("seam", [4.0, 4.001, 4.0 + THIRD], ids=["on-a-plane", "off", "a-third"])
def test_a_thin_plate_on_a_thicker_one_meshes_as_one_plate(seam):
    """0.6 of a voxel on 1.6 of them. By the samples alone it lost a third of its volume."""
    low, high = (0.4, 0.4, seam - 1.6), (10.4, 3.6, seam + 0.6)
    whole, drawn = _block_mesh(_box(low, high)), _block_mesh(_cut_at(z=(seam,), low=low, high=high))
    assert _volume(drawn) == pytest.approx(_volume(whole), rel=VOLUME_TOL)
    assert n_bodies(drawn.faces) == 1


def test_a_step_drawn_as_a_box_on_a_wider_one_meshes_as_the_step():
    """Against the same step with its boxes overlapping, so that it has no seam."""
    base = _box((0.5, 0.5, 0.5), (10.5, 3.5, 4.0))
    touching, overlapping = (
        _block_mesh(sdf_op("union", [base, _box((0.5, 0.5, z), (6.0, 3.5, 7.5))]))
        for z in (4.0, 2.0)
    )
    assert _volume(touching) == pytest.approx(_volume(overlapping), rel=VOLUME_TOL)
    assert n_bodies(touching.faces) == 1


@pytest.mark.parametrize("away", [100.3, 1000.7])
def test_a_block_far_from_the_origin_meshes_as_one_near_it(away):
    """There a sample on a face reads several rounding steps off zero, on either side."""
    low = np.array([0.3, 0.4, 0.2]) + away
    high = low + [10.0, 3.2, 7.0]
    voxel = 0.4
    seam = float(low[2] + 9 * voxel)
    corner = low - 2 * voxel  # as the exporter lays it, so the lowest faces lie on planes
    found = [
        _volume(_mesh(_field(tree), corner, high + 2 * voxel, voxel))
        for tree in (_box(low, high), _cut_at(z=(seam,), low=low, high=high))
    ]
    assert found == pytest.approx([224.0, 224.0], rel=VOLUME_TOL)


def _stretched(tree, stretch, axis, away):
    s, t = [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]
    s[axis], t[axis] = stretch, away
    return sdf_transform("translate", sdf_transform("scale_axis", tree, s=s), t=t)


@pytest.mark.parametrize("voxel", [0.25, 1.0])
@pytest.mark.parametrize("away", [0.0, 100.0, 400.0])
@pytest.mark.parametrize("stretch", [1.0, 3.0, 20.0, 100.0])
def test_a_stretched_block_in_two_halves_meshes_as_one_body(stretch, away, voxel):
    """Across the shared face its field rises by one part in ``stretch``, on both sides."""
    width = 4.0 / stretch
    halves = [
        _box((-width, -3.0, -3.0), (0.0, 3.0, 3.0)),
        _box((0.0, -3.0, -3.0), (width, 3.0, 3.0)),
    ]
    tree = _stretched(sdf_op("union", halves), stretch, 0, away)
    mesh = _mesh(_field(tree), (away - 6.0, -5.0, -5.0), (away + 6.0, 5.0, 5.0), voxel)
    assert n_bodies(mesh.faces) == 1
    assert edge_census(mesh.faces).is_closed_manifold
    assert _volume(mesh) == pytest.approx(8.0 * 6.0 * 6.0, rel=2.0 * VOLUME_TOL)


# ---------------------------------------------------------------------------
# A hole drawn as cutters that touch, or that start flush with a face
# ---------------------------------------------------------------------------

BODY = (-1.6, -1.6, -1.5), (12.4, 5.6, 9.5)
WINDOW = (2.4, 0.4), (7.4, 3.6)


def _cut_from_body(cutters):
    return sdf_op("subtract", [_box(*BODY), *cutters])


def _hole_mesh(tree, voxel=VOXEL):
    low, high = np.floor(BODY[0]) - 1.0, np.ceil(BODY[1]) + 1.0
    return _mesh(_field(tree), low, high, voxel)


@pytest.mark.parametrize("name", DRAWN, ids=lambda name: name.replace(" ", "-"))
def test_a_hollow_drawn_in_touching_pieces_meshes_as_the_hollow(name):
    """One closed pocket. With every zero inside it had a film along each shared face."""
    whole = _hole_mesh(_cut_from_body([_box(LOW, HIGH)]))
    drawn = _hole_mesh(_cut_from_body(DRAWN[name]["children"]))
    assert _volume(drawn) == pytest.approx(_volume(whole), rel=VOLUME_TOL)
    assert n_bodies(drawn.faces) == 2  # the outer surface and the hollow's
    assert edge_census(drawn.faces).is_closed_manifold


@pytest.mark.parametrize("bottom", [-1.0, -1.5, -1.25], ids=["on-a-plane", "between", "a-quarter"])
@pytest.mark.parametrize("top", [9.0, 9.5], ids=["top-on-a-plane", "top-between"])
def test_a_window_cut_flush_with_both_faces_is_open(bottom, top):
    """A film over either end would leave a pocket, or no hole at all."""
    (x0, y0), (x1, y1) = WINDOW
    low, high = (*BODY[0][:2], bottom), (*BODY[1][:2], top)
    flush, through = (
        _hole_mesh(
            sdf_op("subtract", [_box(low, high), _box((x0, y0, bottom - e), (x1, y1, top + e))])
        )
        for e in (0.0, 5.0)
    )
    assert _volume(flush) == pytest.approx(_volume(through), rel=VOLUME_TOL)
    assert n_bodies(flush.faces) == 1
    assert euler_characteristic(flush.faces) == 0
    assert edge_census(flush.faces).is_closed_manifold


def test_a_round_hole_cut_flush_far_from_the_origin_is_open():
    away = np.array([100.3, -200.7, 60.0])
    plate = _box((0.0, 0.0, 0.0), (12.0, 12.0, 4.0))
    bore = sdf_transform("translate", sdf_primitive("capped_cylinder", r=3.0, h=2.0), t=[6, 6, 2])
    tree = sdf_transform("translate", sdf_op("subtract", [plate, bore]), t=away.tolist())
    mesh = _mesh(_field(tree), away - 2.0, away + [14.0, 14.0, 6.0], voxel=0.5)
    assert _volume(mesh) == pytest.approx(4.0 * (144.0 - 9.0 * math.pi), rel=2e-3)
    assert euler_characteristic(mesh.faces) == 0


@pytest.mark.parametrize("voxel", [0.25, 1.0])
@pytest.mark.parametrize("away", [0.0, 100.0, 400.0])
@pytest.mark.parametrize("stretch", [3.0, 20.0])
def test_a_window_cut_flush_through_a_stretched_plate_is_open(stretch, away, voxel):
    """The field over its mouths rises by one part in ``stretch`` to either side."""
    meshes = []
    for s in (1.0, stretch):
        plate = _box((-4.0, -4.0, -2.0 / s), (4.0, 4.0, 2.0 / s))
        cutter = _box((-2.0, -2.0, -2.0 / s), (2.0, 2.0, 2.0 / s))
        tree = _stretched(sdf_op("subtract", [plate, cutter]), s, 2, away)
        low, high = (-6.0, -6.0, away - 4.0), (6.0, 6.0, away + 4.0)
        meshes.append(_mesh(_field(tree), low, high, voxel))
    plain, stretched = meshes
    assert euler_characteristic(stretched.faces) == 0
    assert edge_census(stretched.faces).is_closed_manifold
    assert _volume(stretched) == pytest.approx(_volume(plain), rel=2.0 * VOLUME_TOL)


def test_two_rods_that_touch_along_a_line_keep_their_volume():
    """They hang together at the line, which has no volume."""
    rod = sdf_primitive("capped_cylinder", r=3.0, h=4.3)
    rods = [sdf_transform("translate", rod, t=[x, 0.0, 0.0]) for x in (-3.0, 3.0)]
    both, *each = (
        _volume(_mesh(_field(tree), (-8.0, -5.0, -6.0), (8.0, 5.0, 6.0)))
        for tree in (sdf_op("union", rods), *rods)
    )
    assert both == pytest.approx(sum(each), rel=VOLUME_TOL)


# ---------------------------------------------------------------------------
# Through the exporter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("voxel", [0.7, 1.0, 1.3])
def test_a_hole_whose_cutter_starts_at_the_lowest_face_is_open_in_the_file(voxel, tmp_path):
    """The exporter's grid starts at the part's lowest face, so its samples there read zero."""
    plate, bore = _box((0.0, 0.0, 0.0), (20.0, 16.0, 6.0)), _box((6.0, 5.0, 0.0), (13.0, 11.0, 9.0))
    path = export_part(
        _part(sdf_op("subtract", [plate, bore])), tmp_path, voxel_size=voxel, stamp=False
    )[0]
    mesh = trimesh.load(str(path))
    assert mesh.is_watertight
    assert mesh.euler_number == 0
    assert mesh.volume == pytest.approx(6.0 * (20.0 * 16.0 - 7.0 * 6.0), rel=0.02)


@pytest.mark.parametrize("middles", [(-5.0, 5.0), (95.0, 105.0)], ids=["at-home", "moved"])
def test_two_stretched_boxes_that_touch_export_as_one_body(middles, tmp_path):
    thin = sdf_transform("scale_axis", sdf_primitive("box", b=[0.25, 4.0, 4.0]), s=[20.0, 1.0, 1.0])
    boxes = [sdf_transform("translate", thin, t=[x, 0.0, 0.0]) for x in middles]
    path = export_part(_part(sdf_op("union", boxes)), tmp_path, voxel_size=VOXEL, stamp=False)[0]
    mesh = trimesh.load(str(path))
    assert len(mesh.split(only_watertight=False)) == 1
    assert mesh.is_watertight


def test_the_exported_file_holds_the_block_whole(tmp_path):
    """Its grid starts at the part's low corner, so the seam is put on a plane of that."""
    drawn = _cut_at(z=(LOW[2] + 4.0,))
    path = export_part(_part(drawn), tmp_path, voxel_size=VOXEL, stamp=False)[0]
    mesh = trimesh.load(str(path))
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(10.0 * 3.2 * 7.0, rel=0.03)  # its edges stay beveled


@pytest.mark.parametrize("thickness", [0.6, 0.95])
def test_a_plate_thinner_than_the_voxel_exports_at_its_thickness(thickness, tmp_path):
    """The grid starts at the part's lowest face, so the only samples in the plate
    lie on that face and read zero. By them alone it came out with no thickness.
    """
    plate = _box((0.0, 0.0, 0.0), (20.0, 20.0, thickness))
    path = export_part(_part(plate), tmp_path, voxel_size=VOXEL, stamp=False)[0]
    assert trimesh.load(str(path)).volume == pytest.approx(400.0 * thickness, rel=VOLUME_TOL)


def test_a_region_that_a_later_one_cuts_is_placed_on_the_later_one(tmp_path):
    """The field that places the vertices has the later region cut away, as the samples have."""
    part = _part(_box((-4.0,) * 3, (4.0,) * 3), sdf_primitive("sphere", r=2.7))
    path = export_part(part, tmp_path, voxel_size=0.5, stamp=False)[0]
    radii = np.linalg.norm(np.asarray(trimesh.load(str(path)).vertices), axis=1)
    hollow = radii[radii < 3.5]
    assert len(hollow) > 100
    assert hollow == pytest.approx(2.7, abs=1e-3)


def test_without_a_field_the_samples_place_the_vertices():
    """The plain call keeps its meaning: the straight line between two samples."""
    grid = np.full((4, 4, 4), 0.75, dtype=np.float32)
    grid[1:3, 1:3, 1:3] = -0.25
    vertices = extract_mesh(grid, (0.0,) * 3, 1.0).vertices
    fraction = np.abs(vertices - np.round(vertices)).max(axis=1)
    assert fraction == pytest.approx(0.25, abs=1e-6)
    assert math.isclose(vertices.max(), 2.25, abs_tol=1e-6)
