# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
STL menu: STL files that are used often (e.g. as boolean cutters) and can be added from the
Add menu (Shift+A). The list of files is stored in the user configuration directory.
"""

__all__ = (
    "library_paths",
)

import json
import os

import bpy
from bpy.props import (
    CollectionProperty,
    StringProperty,
)
from bpy.types import (
    Menu,
    Operator,
    OperatorFileListElement,
)
from bpy.app.translations import pgettext_rpt as rpt_

_LIBRARY_FILENAME = "cut_files.json"

# Avoid reading the file on every redraw of the menu.
_cache = {"mtime": None, "paths": []}


def _library_filepath():
    return os.path.join(bpy.utils.user_resource('CONFIG'), _LIBRARY_FILENAME)


def library_paths():
    """The STL files in the library."""
    filepath = _library_filepath()
    try:
        mtime = os.path.getmtime(filepath)
    except OSError:
        return []
    if mtime != _cache["mtime"]:
        try:
            with open(filepath, encoding="utf-8") as fh:
                data = json.load(fh)
            paths = [path for path in data.get("files", []) if isinstance(path, str)]
        except (OSError, ValueError):
            paths = []
        _cache["mtime"] = mtime
        _cache["paths"] = paths
    return list(_cache["paths"])


def _library_save(paths):
    filepath = _library_filepath()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump({"files": paths}, fh, indent=2)
    _cache["mtime"] = None


def _display_name(filepath):
    return os.path.splitext(os.path.basename(filepath))[0]


def _sorted_paths(paths):
    return sorted(paths, key=lambda path: (_display_name(path).lower(), path))


class OBJECT_OT_cut_file_add(Operator):
    """Add the STL file at the 3D cursor"""
    bl_idname = "object.cut_file_add"
    bl_label = "Add STL Object"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(
        name="File Path",
        subtype='FILE_PATH',
        options={'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    @classmethod
    def description(cls, _context, properties):
        return properties.filepath

    def execute(self, context):
        if not os.path.isfile(self.filepath):
            self.report({'ERROR'}, rpt_("File not found: {:s}").format(self.filepath))
            return {'CANCELLED'}

        cursor = context.scene.cursor.location.copy()
        if 'FINISHED' not in bpy.ops.wm.stl_import(filepath=self.filepath):
            return {'CANCELLED'}
        for ob in context.selected_objects:
            ob.location = cursor
        return {'FINISHED'}


class OBJECT_OT_cut_file_library_add(Operator):
    """Add STL files to the STL menu in the Add menu"""
    bl_idname = "object.cut_file_library_add"
    bl_label = "Add STL"

    directory: StringProperty(
        subtype='DIR_PATH',
        options={'HIDDEN', 'SKIP_SAVE'},
    )
    files: CollectionProperty(
        type=OperatorFileListElement,
        options={'HIDDEN', 'SKIP_SAVE'},
    )
    filter_glob: StringProperty(
        default="*.stl",
        options={'HIDDEN'},
    )

    def invoke(self, context, _event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, _context):
        paths = library_paths()
        added = 0
        for file in self.files:
            if not file.name:
                continue
            path = os.path.normpath(os.path.join(self.directory, file.name))
            if path not in paths:
                paths.append(path)
                added += 1
        if added:
            _library_save(paths)
        self.report({'INFO'}, rpt_("Added {:d} STL file(s)").format(added))
        return {'FINISHED'}


class OBJECT_OT_cut_file_library_remove(Operator):
    """Remove the file from the STL menu in the Add menu (the file itself is kept)"""
    bl_idname = "object.cut_file_library_remove"
    bl_label = "Remove from STL Menu"

    filepath: StringProperty(
        name="File Path",
        subtype='FILE_PATH',
        options={'SKIP_SAVE'},
    )

    def execute(self, _context):
        paths = library_paths()
        if self.filepath in paths:
            paths.remove(self.filepath)
            _library_save(paths)
        return {'FINISHED'}


class VIEW3D_MT_cut_files(Menu):
    bl_label = "STL"

    def draw(self, _context):
        layout = self.layout
        paths = library_paths()
        for path in _sorted_paths(paths):
            row = layout.row()
            # Files that were moved or deleted.
            row.enabled = os.path.isfile(path)
            props = row.operator(
                "object.cut_file_add", text=_display_name(path), icon='MESH_DATA', translate=False)
            props.filepath = path

        if paths:
            layout.separator()
        layout.operator_context = 'INVOKE_DEFAULT'
        layout.operator("object.cut_file_library_add", text="Add STL", icon='ADD')
        if paths:
            layout.menu("VIEW3D_MT_cut_files_remove", icon='REMOVE')


class VIEW3D_MT_cut_files_remove(Menu):
    bl_label = "Remove"

    def draw(self, _context):
        layout = self.layout
        for path in _sorted_paths(library_paths()):
            props = layout.operator(
                "object.cut_file_library_remove", text=_display_name(path), icon='X', translate=False)
            props.filepath = path


class OBJECT_OT_replace_with_stl(Operator):
    """Replace the geometry of the active object with an STL file, keeping its transform, materials and modifiers"""
    bl_idname = "object.replace_with_stl"
    bl_label = "Replace with STL"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(
        name="File Path",
        subtype='FILE_PATH',
    )
    filter_glob: StringProperty(
        default="*.stl;*.STL",
        options={'HIDDEN'},
    )

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        if context.mode != 'OBJECT' or ob is None or ob.type != 'MESH':
            return False
        if not ob.data.is_editable:
            cls.poll_message_set("The mesh is linked from a library")
            return False
        return True

    def invoke(self, context, _event):
        # Suggest the file named after the object in the last used folder (export names objects after their file).
        directory = os.path.dirname(self.filepath)
        if directory:
            self.filepath = os.path.join(directory, context.active_object.name + ".stl")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        import bmesh

        ob = context.active_object
        if not self.filepath:
            self.report({'ERROR'}, rpt_("No STL file selected"))
            return {'CANCELLED'}
        if not os.path.isfile(self.filepath):
            self.report({'ERROR'}, rpt_("File not found: {:s}").format(self.filepath))
            return {'CANCELLED'}

        selected = list(context.selected_objects)
        objects_before = set(bpy.data.objects)
        if 'FINISHED' not in bpy.ops.wm.stl_import(filepath=self.filepath):
            return {'CANCELLED'}
        imported = [other for other in bpy.data.objects if other not in objects_before]
        imported_meshes = [other.data for other in imported if other.type == 'MESH']

        if imported_meshes:
            new_mesh = imported_meshes[0]
            # STL coordinates are global, keep the object where it is.
            new_mesh.transform(ob.matrix_world.inverted_safe())
            mesh = ob.data
            if mesh.shape_keys:
                ob.shape_key_clear()
            bm = bmesh.new()
            bm.from_mesh(new_mesh)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

        for other in imported:
            data = other.data
            bpy.data.objects.remove(other)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)
        for other in context.selected_objects:
            other.select_set(False)
        for other in selected:
            other.select_set(True)
        context.view_layer.objects.active = ob

        if not imported_meshes:
            self.report({'ERROR'}, rpt_("No mesh in {:s}").format(os.path.basename(self.filepath)))
            return {'CANCELLED'}
        if context.scene.boolean_update_mode == 'MANUAL':
            # Replacing the geometry is an explicit request for the up to date result.
            bpy.ops.object.booleans_recalculate()
        self.report({'INFO'}, rpt_("Replaced {:s} with {:,} triangles").format(ob.name, len(ob.data.polygons)))
        return {'FINISHED'}


classes = (
    OBJECT_OT_cut_file_add,
    OBJECT_OT_cut_file_library_add,
    OBJECT_OT_cut_file_library_remove,
    OBJECT_OT_replace_with_stl,
    VIEW3D_MT_cut_files,
    VIEW3D_MT_cut_files_remove,
)
