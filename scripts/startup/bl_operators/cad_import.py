# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
STEP/IGES import: CAD files are tessellated to meshes using gmsh (which contains OpenCASCADE).
gmsh is downloaded on first use into the user scripts "modules" folder.

In the UI the download and the import run in the background, with their progress shown in the
3D Viewport header: the CAD kernel runs in a thread (gmsh releases the GIL), and the meshes are
built on the main thread in small steps so Blender stays responsive.
"""

__all__ = (
    "draw_progress",
    "gmsh_module",
    "install_gmsh",
)

import math
import os
import sys
import threading
import time

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import (
    FileHandler,
    Operator,
    OperatorFileListElement,
)
from bpy.app.translations import pgettext_rpt as rpt_

GMSH_VERSION = "4.15.2"
CAD_EXTENSIONS = (".step", ".stp", ".iges", ".igs")

# Time spent building meshes per UI update.
_BUILD_STEP_SECONDS = 0.03


class _Cancelled(Exception):
    pass


# -----------------------------------------------------------------------------
# gmsh installation


def _modules_dir():
    return bpy.utils.user_resource('SCRIPTS', path="modules", create=True)


# Why an installed gmsh can't be loaded, e.g. a missing system library on Linux.
_load_error = None


def gmsh_module():
    """The gmsh module, or None when it isn't installed or can't be loaded (see ``_load_error``)."""
    global _load_error
    path = _modules_dir()
    if path not in sys.path:
        sys.path.append(path)
    try:
        import gmsh
    except ModuleNotFoundError as ex:
        _load_error = None if ex.name == "gmsh" else str(ex)
        return None
    except Exception as ex:
        _load_error = str(ex) or type(ex).__name__
        return None
    _load_error = None
    return gmsh


def _gmsh_load_error_message():
    return rpt_("gmsh could not be loaded: {:s}").format(_load_error)


def _urlopen(url, timeout):
    import ssl
    import urllib.request

    request = urllib.request.Request(url, headers={"User-Agent": "Blender"})
    try:
        return urllib.request.urlopen(request, timeout=timeout, context=ssl.create_default_context())
    except Exception as ex:
        if "CERTIFICATE_VERIFY_FAILED" not in str(ex):
            raise
    # The system has no usable certificates (common on macOS), use the bundled ones.
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.urlopen(request, timeout=timeout, context=context)


def _wheel_for_platform():
    """Return ``(url, size, sha256)`` of the gmsh wheel for this platform."""
    import json
    import platform

    with _urlopen("https://pypi.org/pypi/gmsh/{:s}/json".format(GMSH_VERSION), 30) as response:
        files = json.load(response)["urls"]
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    if sys.platform == "win32":
        def matches(name): return name.endswith("win_amd64.whl")
    elif sys.platform == "darwin":
        def matches(name): return "macosx" in name and machine in name
    else:
        def matches(name): return "manylinux" in name and machine in name
    for item in files:
        if item["packagetype"] == "bdist_wheel" and matches(item["filename"]):
            return item["url"], item["size"], item["digests"]["sha256"]
    raise RuntimeError("gmsh {:s} is not available for this platform".format(GMSH_VERSION))


def install_gmsh(progress=None, is_cancelled=None):
    """
    Download gmsh from PyPI and keep its module and library.

    :arg progress: Called with the downloaded and total size in bytes.
    :arg is_cancelled: Returns true to stop the download.
    """
    import hashlib
    import importlib
    import shutil
    import tempfile
    import zipfile

    url, size, sha256 = _wheel_for_platform()
    target = _modules_dir()
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = os.path.join(tmp, "gmsh.whl")
        checksum = hashlib.sha256()
        done = 0
        with _urlopen(url, 60) as response, open(wheel_path, "wb") as fh:
            total = int(response.headers.get("Content-Length") or size)
            while True:
                if is_cancelled and is_cancelled():
                    raise _Cancelled()
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
                checksum.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if checksum.hexdigest() != sha256:
            raise RuntimeError("the download is damaged (checksum mismatch)")

        with zipfile.ZipFile(wheel_path) as wheel:
            members = []
            for info in wheel.infolist():
                name = os.path.basename(info.filename)
                is_library = "/data/lib/" in info.filename and name.startswith(("gmsh-", "libgmsh")) and (
                    name.endswith((".dll", ".dylib")) or ".so" in name)
                if name == "gmsh.py" or is_library:
                    members.append(info)
            # The module last, so it can only be imported once the library is in place.
            members.sort(key=lambda info: os.path.basename(info.filename) == "gmsh.py")
            for info in members:
                name = os.path.basename(info.filename)
                partial = os.path.join(target, name + ".part")
                with wheel.open(info) as src, open(partial, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(partial, os.path.join(target, name))
    importlib.invalidate_caches()
    sys.modules.pop("gmsh", None)


class _Download:
    """gmsh download running in a thread."""

    def __init__(self):
        self.done = 0
        self.total = 0
        self.error = None
        self.cancel = False
        self.finished = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _progress(self, done, total):
        self.done = done
        self.total = total

    def _run(self):
        try:
            install_gmsh(progress=self._progress, is_cancelled=lambda: self.cancel)
        except _Cancelled:
            pass
        except Exception as ex:
            self.error = str(ex) or type(ex).__name__
        finally:
            self.finished = True

    def text(self):
        if not self.total:
            return rpt_("Downloading gmsh...")
        return rpt_("Downloading gmsh {:.1f} / {:.1f} MB").format(self.done / 1e6, self.total / 1e6)

    def factor(self):
        return self.done / self.total if self.total else 0.0


_download = None


def _download_start():
    global _download
    if _download is not None and not _download.finished:
        return _download
    _download = _Download()
    bpy.app.timers.register(_download_poll, first_interval=0.1)
    return _download


def _download_poll():
    _tag_redraw()
    if not _download.finished:
        return 0.1
    if _download.error and _job is None:
        _show_error(rpt_("Could not download gmsh: {:s}").format(_download.error))
    return None


# -----------------------------------------------------------------------------
# Tessellation (runs in a thread in the UI)


def _scale_mm_to_scene(scene):
    """Scale from millimeters to scene units."""
    unit = scene.unit_settings
    unit_scale = unit.scale_length if unit.system != 'NONE' and unit.scale_length > 0.0 else 1.0
    return 0.001 / unit_scale


def _tessellate(gmsh, filepath, deviation_mm, angle, scale):
    """
    Return a list of ``(name, vertices, triangles, is_solid)``, with one item per solid (plus one for the surfaces
    that don't belong to a solid). Vertices are in scene units.
    """
    import numpy as np

    gmsh.clear()
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    gmsh.option.setNumber("Mesh.StlLinearDeflection", deviation_mm)
    gmsh.option.setNumber("Mesh.StlLinearDeflectionRelative", 0)
    gmsh.option.setNumber("Mesh.StlAngularDeflection", angle)
    gmsh.model.occ.importShapes(filepath)
    gmsh.model.occ.synchronize()
    gmsh.model.mesh.importStl()
    # Faces are tessellated separately, merge their shared nodes so solids are closed.
    gmsh.model.mesh.removeDuplicateNodes()

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    node_tags = np.asarray(node_tags, dtype=np.int64)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    if len(node_tags) == 0:
        return []
    index_of = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    index_of[node_tags] = np.arange(len(node_tags))

    def part(name, surface_tags, is_solid):
        chunks = []
        for tag in surface_tags:
            types, _elements, nodes = gmsh.model.mesh.getElements(2, tag)
            for element_type, element_nodes in zip(types, nodes):
                if element_type == 2:  # 3-node triangle.
                    chunks.append(np.asarray(element_nodes, dtype=np.int64))
        if not chunks:
            return None
        used, triangles = np.unique(index_of[np.concatenate(chunks)], return_inverse=True)
        vertices = (coords[used] * scale).astype(np.float32)
        return name, vertices, triangles.reshape(-1, 3).astype(np.int32), is_solid

    base_name = os.path.splitext(os.path.basename(filepath))[0]
    parts = []
    used_surfaces = set()
    for _dim, tag in gmsh.model.getEntities(3):
        boundary = gmsh.model.getBoundary([(3, tag)], combined=False, oriented=False)
        surfaces = sorted({abs(t) for _d, t in boundary})
        used_surfaces.update(surfaces)
        name = gmsh.model.getEntityName(3, tag).split("/")[-1] or base_name
        parts.append(part(name, surfaces, True))
    loose_surfaces = [tag for _dim, tag in gmsh.model.getEntities(2) if tag not in used_surfaces]
    if loose_surfaces:
        parts.append(part(base_name, loose_surfaces, False))
    return [item for item in parts if item is not None]


def _tessellate_files(gmsh, paths, deviation_mm, angle, scale, job=None):
    """Return a list of ``(path, parts or exception)``."""
    results = []
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        for index, path in enumerate(paths):
            if job:
                if job.cancel:
                    break
                job.file_index = index
                job.file_start = time.perf_counter()
            try:
                results.append((path, _tessellate(gmsh, path, deviation_mm, angle, scale)))
            except Exception as ex:
                results.append((path, ex))
    finally:
        gmsh.finalize()
    return results


# -----------------------------------------------------------------------------
# Mesh building (main thread)


def _close_cracks(mesh, tolerance, fill_holes):
    """
    Faces of CAD models are tessellated separately, so the points along an edge shared by two faces
    often differ (T-junctions), leaving cracks. Split open edges at the points of the neighboring
    face that lie on them and weld, then make the normals point outward. For solids, holes left by
    faces that failed to tessellate are filled.
    """
    import bmesh
    from mathutils.kdtree import KDTree

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=tolerance * 0.01)

    for _iteration in range(3):
        open_edges = [e for e in bm.edges if len(e.link_faces) == 1]
        if not open_edges:
            break
        open_verts = list({v for e in open_edges for v in e.verts})
        kd = KDTree(len(open_verts))
        for i, v in enumerate(open_verts):
            kd.insert(v.co, i)
        kd.balance()

        splits = {}
        for e in open_edges:
            a, b = e.verts
            ab = b.co - a.co
            length_sq = ab.length_squared
            if length_sq <= tolerance * tolerance:
                continue
            middle = (a.co + b.co) * 0.5
            for co, index, _dist in kd.find_range(middle, math.sqrt(length_sq) * 0.5 + tolerance):
                v = open_verts[index]
                if v is a or v is b:
                    continue
                t = (co - a.co).dot(ab) / length_sq
                if t <= 1e-6 or t >= 1.0 - 1e-6:
                    continue
                if (a.co + ab * t - co).length > tolerance:
                    continue
                splits.setdefault(e, []).append((t, co.copy()))
        if not splits:
            break

        for e, points in splits.items():
            if not e.is_valid:
                continue
            start, end = e.verts
            current = e
            for _t, co in sorted(points, key=lambda item: item[0]):
                remaining = (end.co - start.co).length
                if remaining <= 0.0:
                    break
                _new_edge, new_vert = bmesh.utils.edge_split(current, start, (co - start.co).length / remaining)
                new_vert.co = co
                start = new_vert
                current = next((ed for ed in new_vert.link_edges if end in ed.verts), None)
                if current is None:
                    break
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=tolerance * 0.01)

    loose_edges = [e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context='EDGES')
    loose_verts = [v for v in bm.verts if not v.link_edges]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
    if fill_holes:
        open_edges = [e for e in bm.edges if len(e.link_faces) == 1]
        if open_edges:
            bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    open_edge_count = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    bm.to_mesh(mesh)
    bm.free()
    return open_edge_count


def _mesh_from_arrays(name, vertices, triangles):
    import numpy as np

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.ravel())
    mesh.loops.add(triangles.size)
    mesh.loops.foreach_set("vertex_index", triangles.ravel())
    mesh.polygons.add(len(triangles))
    mesh.polygons.foreach_set("loop_start", np.arange(0, triangles.size, 3, dtype=np.int32))
    mesh.update()
    mesh.validate()
    # Flat shading: CAD faces are tessellated with few triangles, smooth shading looks wrong.
    sharp_face = mesh.attributes.new("sharp_face", 'BOOLEAN', 'FACE')
    sharp_face.data.foreach_set("value", np.ones(len(mesh.polygons), dtype=bool))
    return mesh


def _mesh_arrays(mesh):
    import numpy as np

    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    triangles = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", triangles)
    return vertices.reshape(-1, 3), triangles.reshape(-1, 3)


class _Build:
    """Creates the objects from the tessellated parts, a few parts at a time."""

    def __init__(self, context, results, deviation_mm, separate_parts, close_cracks):
        self.collection = context.collection
        self.results = results
        self.separate_parts = separate_parts
        self.close_cracks = close_cracks
        self.tolerance = deviation_mm * 1.5 * _scale_mm_to_scene(context.scene)
        self.file_index = 0
        self.part_index = 0
        self.file_parts = []
        self.meshes = []
        self.objects = []
        self.open_edges = 0
        self.errors = []
        self.parts_total = sum(len(parts) for _path, parts in results if not isinstance(parts, Exception))
        self.parts_done = 0

    def step(self, deadline=None):
        """Process parts until the deadline, return true when done."""
        import numpy as np

        first = True
        while self.file_index < len(self.results):
            path, parts = self.results[self.file_index]
            if isinstance(parts, Exception):
                self.errors.append(rpt_("Could not import {:s}: {:s}").format(os.path.basename(path), str(parts)))
                self.file_index += 1
                continue
            while self.part_index < len(parts):
                if deadline is not None and not first and time.perf_counter() > deadline:
                    return False
                first = False
                name, vertices, triangles, is_solid = parts[self.part_index]
                if self.close_cracks:
                    # Points on the true curve are up to the deviation away from the other side's chord.
                    mesh = _mesh_from_arrays("_cad_import_temp", vertices, triangles)
                    self.open_edges += _close_cracks(mesh, self.tolerance, is_solid)
                    vertices, triangles = _mesh_arrays(mesh)
                    bpy.data.meshes.remove(mesh)
                self.file_parts.append((name, vertices, triangles))
                self.part_index += 1
                self.parts_done += 1

            # Each solid is closed on its own (touching solids aren't welded together), then they are joined.
            file_name = os.path.splitext(os.path.basename(path))[0]
            if self.separate_parts:
                self.meshes += [_mesh_from_arrays(*item) for item in self.file_parts]
            elif self.file_parts:
                offsets = np.cumsum([0] + [len(vertices) for _name, vertices, _triangles in self.file_parts])
                vertices = np.concatenate([item[1] for item in self.file_parts])
                triangles = np.concatenate(
                    [item[2] + offset for item, offset in zip(self.file_parts, offsets)])
                self.meshes.append(_mesh_from_arrays(file_name, vertices, triangles))
            self.file_parts = []
            self.file_index += 1
            self.part_index = 0
        return True

    def finish(self, context):
        """Add the objects and select them."""
        for ob in context.selected_objects:
            ob.select_set(False)
        collection = self.collection
        try:
            collection.name
        except ReferenceError:
            collection = context.scene.collection
        for mesh in self.meshes:
            ob = bpy.data.objects.new(mesh.name, mesh)
            try:
                collection.objects.link(ob)
            except RuntimeError:
                # The active collection can't be edited (linked or overridden).
                collection = context.scene.collection
                collection.objects.link(ob)
            ob.select_set(True)
            self.objects.append(ob)
        self.meshes = []
        if self.objects:
            context.view_layer.objects.active = self.objects[0]

    def discard(self):
        for mesh in self.meshes:
            try:
                bpy.data.meshes.remove(mesh)
            except ReferenceError:
                # Already removed, e.g. by undo.
                pass
        self.meshes = []

    def report(self, operator):
        for error in self.errors:
            operator.report({'ERROR'}, error)
        if not self.objects:
            return
        operator.triangle_count = sum(len(ob.data.polygons) for ob in self.objects)
        if self.open_edges:
            operator.report({'WARNING'}, rpt_("Imported {:,} triangles, {:,} open edges remain").format(
                operator.triangle_count, self.open_edges))
        else:
            operator.report({'INFO'}, rpt_("Imported {:,} triangles").format(operator.triangle_count))


# -----------------------------------------------------------------------------
# Background job and its progress in the 3D Viewport header


class _Job:
    def __init__(self, paths):
        self.paths = paths
        self.phase = 'DOWNLOAD'
        self.cancel = False
        self.thread = None
        self.results = None
        self.error = None
        self.file_index = 0
        self.file_start = time.perf_counter()
        self.build = None

    def text(self):
        if self.phase == 'DOWNLOAD':
            return _download.text() if _download else ""
        if self.phase == 'READ':
            name = os.path.basename(self.paths[min(self.file_index, len(self.paths) - 1)])
            if len(name) > 32:
                name = name[:31] + "…"
            seconds = int(time.perf_counter() - self.file_start)
            if len(self.paths) > 1:
                return rpt_("Reading {:s} ({:d}/{:d}) {:d} s").format(
                    name, self.file_index + 1, len(self.paths), seconds)
            return rpt_("Reading {:s} {:d} s").format(name, seconds)
        build = self.build
        return rpt_("Building meshes {:d}/{:d}").format(build.parts_done, build.parts_total)

    def factor(self):
        if self.phase == 'DOWNLOAD':
            return _download.factor() if _download else 0.0
        if self.phase == 'READ':
            return self.file_index / len(self.paths)
        build = self.build
        return build.parts_done / build.parts_total if build.parts_total else 1.0


_job = None
# The thread reading files with gmsh. It can still run after its import was cancelled (gmsh can't
# be interrupted), gmsh can only be used by one thread at a time.
_reader = None


def _reader_busy(operator):
    """Report and return true while a cancelled import is still reading."""
    if _reader is not None and _reader.is_alive():
        operator.report({'ERROR'}, rpt_("The previous STEP/IGES import is still stopping, try again in a moment"))
        return True
    return False


def draw_progress(layout):
    """Draw the download/import progress, used by the 3D Viewport header."""
    if _job is not None:
        text, factor = _job.text(), _job.factor()
    elif _download is not None and not _download.finished:
        text, factor = _download.text(), _download.factor()
    else:
        return
    row = layout.row(align=True)
    sub = row.row(align=True)
    sub.ui_units_x = 14
    sub.progress(factor=factor, type='BAR', text=text)
    row.operator("import_scene.step_iges_cancel", text="", icon='X')


def _tag_redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _show_error(message):
    wm = bpy.context.window_manager
    if not wm.windows:
        print(message)
        return

    def draw(menu, _context):
        menu.layout.label(text=message, translate=False)

    try:
        with bpy.context.temp_override(window=wm.windows[0]):
            wm.popup_menu(draw, title=rpt_("STEP/IGES Import"), icon='ERROR')
    except Exception:
        print(message)


def _view3d_override(context):
    """Context for running the import in the largest 3D Viewport (where its redo panel is shown)."""
    window = context.window
    areas = [area for area in window.screen.areas if area.type == 'VIEW_3D']
    if context.area in areas:
        area = context.area
    elif areas:
        area = max(areas, key=lambda area: area.width * area.height)
    else:
        return {"window": window}
    region = next((region for region in area.regions if region.type == 'WINDOW'), None)
    return {"window": window, "area": area, "region": region}


# -----------------------------------------------------------------------------
# Operators


class _ImportProperties:
    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: CollectionProperty(type=OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})

    deviation: FloatProperty(
        name="Deviation (mm)",
        description="Maximum distance between the mesh and the exact CAD surface, smaller values give finer "
        "meshes with more triangles",
        default=0.05,
        min=0.0001,
        max=100.0,
        soft_min=0.001,
        soft_max=1.0,
        step=1,
        precision=3,
    )
    angle: FloatProperty(
        name="Angle",
        description="Maximum angle between the normals of neighboring triangles on curved surfaces",
        subtype='ANGLE',
        default=math.radians(15.0),
        min=math.radians(0.5),
        max=math.radians(90.0),
    )
    separate_parts: BoolProperty(
        name="Separate Parts",
        description="Create an object for each solid, instead of one object per file",
        default=False,
    )
    close_cracks: BoolProperty(
        name="Close Cracks",
        description="Make the mesh watertight where neighboring CAD faces were tessellated differently, and "
        "make normals point outward (needed for booleans and 3D printing)",
        default=True,
    )
    triangle_count: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def draw(self, _context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "deviation")
        layout.prop(self, "angle")
        layout.prop(self, "separate_parts")
        layout.prop(self, "close_cracks")
        if self.triangle_count:
            row = layout.row()
            row.alignment = 'RIGHT'
            row.label(text=rpt_("Triangles: {:,}").format(self.triangle_count), translate=False)

    def _paths(self):
        if self.files and self.directory:
            paths = [os.path.join(self.directory, file.name) for file in self.files if file.name]
        else:
            paths = [self.filepath] if self.filepath else []
        return [path for path in paths if path.lower().endswith(CAD_EXTENSIONS)]

    def _settings(self):
        return {
            "directory": self.directory,
            "files": [{"name": file.name} for file in self.files],
            "filepath": self.filepath,
            "deviation": self.deviation,
            "angle": self.angle,
            "separate_parts": self.separate_parts,
            "close_cracks": self.close_cracks,
        }

    def _import_now(self, context):
        """Import without returning to the UI in between."""
        if _job is not None:
            self.report({'ERROR'}, rpt_("A STEP/IGES import is already running"))
            return {'CANCELLED'}
        if _reader_busy(self):
            return {'CANCELLED'}
        paths = self._paths()
        if not paths:
            self.report({'ERROR'}, rpt_("No STEP or IGES file selected"))
            return {'CANCELLED'}
        gmsh = gmsh_module()
        if gmsh is None and _load_error:
            self.report({'ERROR'}, _gmsh_load_error_message())
            return {'CANCELLED'}
        if gmsh is None:
            try:
                install_gmsh()
            except Exception as ex:
                self.report({'ERROR'}, rpt_("Could not download gmsh: {:s}").format(str(ex)))
                return {'CANCELLED'}
            gmsh = gmsh_module()
            if gmsh is None:
                self.report({'ERROR'}, _gmsh_load_error_message() if _load_error else
                            rpt_("gmsh was downloaded but could not be loaded"))
                return {'CANCELLED'}
        results = _tessellate_files(
            gmsh, paths, self.deviation, self.angle, _scale_mm_to_scene(context.scene))
        build = _Build(context, results, self.deviation, self.separate_parts, self.close_cracks)
        build.step()
        build.finish(context)
        build.report(self)
        return {'FINISHED'} if build.objects else {'CANCELLED'}


class IMPORT_SCENE_OT_step_iges(_ImportProperties, Operator):
    """Import STEP or IGES CAD files as meshes"""
    bl_idname = "import_scene.step_iges"
    bl_label = "Import STEP/IGES"
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}

    filter_glob: StringProperty(
        default="*.step;*.stp;*.iges;*.igs;*.STEP;*.STP;*.IGES;*.IGS",
        options={'HIDDEN'},
    )

    def invoke(self, context, event):
        if _job is not None:
            self.report({'WARNING'}, rpt_("A STEP/IGES import is already running"))
            return {'CANCELLED'}
        if _reader_busy(self):
            return {'CANCELLED'}
        if gmsh_module() is None and _load_error:
            # Downloading again wouldn't help.
            self.report({'ERROR'}, _gmsh_load_error_message())
            return {'CANCELLED'}
        if gmsh_module() is None and (_download is None or _download.finished):
            return context.window_manager.invoke_confirm(
                self, event,
                title=rpt_("Download CAD Importer"),
                message=rpt_("Importing STEP and IGES files needs gmsh (about 42 MB download). Download it now?"),
                confirm_text=rpt_("Download"),
            )
        if self._paths():
            # Dropped files.
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        if bpy.app.background or context.window is None:
            return self._import_now(context)
        if gmsh_module() is None:
            if _load_error:
                self.report({'ERROR'}, _gmsh_load_error_message())
                return {'CANCELLED'}
            # Confirmed downloading: download while the files are chosen (or dropped files are waiting).
            _download_start()
            if not self._paths():
                bpy.ops.import_scene.step_iges('INVOKE_DEFAULT')
                return {'CANCELLED'}
        if not self._paths():
            self.report({'ERROR'}, rpt_("No STEP or IGES file selected"))
            return {'CANCELLED'}
        # Import in the background, the job is the operator that can be redone.
        with context.temp_override(**_view3d_override(context)):
            bpy.ops.import_scene.step_iges_job('INVOKE_DEFAULT', **self._settings())
        return {'CANCELLED'}


class IMPORT_SCENE_OT_step_iges_job(_ImportProperties, Operator):
    """Import STEP or IGES CAD files as meshes, in the background"""
    bl_idname = "import_scene.step_iges_job"
    bl_label = "Import STEP/IGES"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    def execute(self, context):
        # Used for redo (changing the settings after importing) and scripts.
        return self._import_now(context)

    def invoke(self, context, _event):
        global _job
        if bpy.app.background or context.window is None:
            return self.execute(context)
        if _job is not None:
            self.report({'ERROR'}, rpt_("A STEP/IGES import is already running"))
            return {'CANCELLED'}
        if _reader_busy(self):
            return {'CANCELLED'}
        paths = self._paths()
        if not paths:
            self.report({'ERROR'}, rpt_("No STEP or IGES file selected"))
            return {'CANCELLED'}
        _job = _Job(paths)
        if gmsh_module() is None:
            _download_start()
        else:
            self._start_reading(context)
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        _tag_redraw()
        return {'RUNNING_MODAL'}

    def _start_reading(self, context):
        global _reader
        gmsh = gmsh_module()
        job = _job
        scale = _scale_mm_to_scene(context.scene)
        deviation, angle = self.deviation, self.angle

        def run():
            try:
                job.results = _tessellate_files(gmsh, job.paths, deviation, angle, scale, job)
            except Exception as ex:
                job.error = str(ex) or type(ex).__name__

        job.phase = 'READ'
        job.file_start = time.perf_counter()
        job.thread = threading.Thread(target=run, daemon=True)
        job.thread.start()
        _reader = job.thread

    def _end(self, context):
        global _job
        job, _job = _job, None
        context.window_manager.event_timer_remove(self._timer)
        if job is not None and job.build is not None:
            job.build.discard()
        _tag_redraw()

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        if _job is None:
            return {'CANCELLED'}
        try:
            return self._modal_step(context)
        except Exception as ex:
            # Never leave the job behind, it would block every later import.
            self._end(context)
            self.report({'ERROR'}, rpt_("Could not import: {:s}").format(str(ex) or type(ex).__name__))
            return {'CANCELLED'}

    def _modal_step(self, context):
        job = _job
        _tag_redraw()
        if job.cancel:
            if _download is not None:
                _download.cancel = True
            self._end(context)
            self.report({'INFO'}, rpt_("STEP/IGES import cancelled"))
            return {'CANCELLED'}

        if job.phase == 'DOWNLOAD':
            if not _download.finished:
                return {'PASS_THROUGH'}
            if _download.error or gmsh_module() is None:
                self._end(context)
                if not _download.error and _load_error:
                    self.report({'ERROR'}, _gmsh_load_error_message())
                else:
                    self.report({'ERROR'}, rpt_("Could not download gmsh: {:s}").format(
                        _download.error or rpt_("the module could not be loaded")))
                return {'CANCELLED'}
            self._start_reading(context)
            return {'PASS_THROUGH'}

        if job.phase == 'READ':
            if job.thread.is_alive():
                return {'PASS_THROUGH'}
            if job.error:
                self._end(context)
                self.report({'ERROR'}, rpt_("Could not import: {:s}").format(job.error))
                return {'CANCELLED'}
            job.build = _Build(context, job.results, self.deviation, self.separate_parts, self.close_cracks)
            job.phase = 'BUILD'
            return {'PASS_THROUGH'}

        build = job.build
        if not build.step(time.perf_counter() + _BUILD_STEP_SECONDS):
            return {'PASS_THROUGH'}
        build.finish(context)
        build.report(self)
        self._end(context)
        return {'FINISHED'} if build.objects else {'CANCELLED'}

    def cancel(self, context):
        # The operator is stopped from outside, e.g. when loading a file.
        if _job is not None:
            _job.cancel = True
            self._end(context)


class IMPORT_SCENE_OT_step_iges_cancel(Operator):
    """Cancel the STEP/IGES import or the download of the CAD importer"""
    bl_idname = "import_scene.step_iges_cancel"
    bl_label = "Cancel"
    bl_options = {'INTERNAL'}

    def execute(self, _context):
        if _job is not None:
            _job.cancel = True
        if _download is not None and not _download.finished:
            _download.cancel = True
        return {'FINISHED'}


class IO_FH_step_iges(FileHandler):
    bl_idname = "IO_FH_step_iges"
    bl_label = "STEP/IGES"
    bl_import_operator = "import_scene.step_iges"
    bl_file_extensions = ".step;.stp;.iges;.igs"

    @classmethod
    def poll_drop(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D'


classes = (
    IMPORT_SCENE_OT_step_iges,
    IMPORT_SCENE_OT_step_iges_cancel,
    IMPORT_SCENE_OT_step_iges_job,
    IO_FH_step_iges,
)
