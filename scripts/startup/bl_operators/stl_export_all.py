# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Replace All STLs: find the STL files in a folder and its sub-folders, and replace every file that
has the name of an object (optionally only selected objects) with a new export of that object.
"""

import os

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    StringProperty,
)
from bpy.types import Operator
from bpy.app.translations import pgettext_rpt as rpt_

_AXIS_ITEMS = (
    ('X', "X", ""),
    ('Y', "Y", ""),
    ('Z', "Z", ""),
    ('NEGATIVE_X', "-X", ""),
    ('NEGATIVE_Y', "-Y", ""),
    ('NEGATIVE_Z', "-Z", ""),
)


def _stl_files(directory):
    for dirpath, _dirnames, filenames in os.walk(directory):
        for filename in filenames:
            if filename.lower().endswith(".stl"):
                yield os.path.join(dirpath, filename)


class WM_OT_stl_export_all(Operator):
    """Replace the STL files in a folder (and its sub-folders) that have the name of an object """ \
        """with a new export of that object"""
    bl_idname = "wm.stl_export_all"
    bl_label = "Replace All STLs"
    # Undo: one step for all exports, which can rename nothing but are undo operators themselves.
    bl_options = {'REGISTER', 'UNDO'}

    directory: StringProperty(
        subtype='DIR_PATH',
        options={'SKIP_SAVE'},
    )
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})
    filter_glob: StringProperty(default="*.stl", options={'HIDDEN'})

    export_selected_objects: BoolProperty(
        name="Selection Only",
        description="Only replace the files of selected objects",
        default=True,
    )
    apply_modifiers: BoolProperty(
        name="Apply Modifiers",
        description="Apply modifiers to exported meshes",
        default=True,
    )
    ignore_mirror: BoolProperty(
        name="Ignore Mirror",
        description="Don't apply the Mirror modifiers of exported objects, all other modifiers (e.g. booleans) "
        "are applied",
        default=False,
    )
    evaluation_mode: EnumProperty(
        name="Object Properties",
        items=(
            ('DAG_EVAL_VIEWPORT', "Viewport", "Export objects as they appear in the viewport"),
            ('DAG_EVAL_RENDER', "Render", "Export objects as they appear in render"),
        ),
        default='DAG_EVAL_VIEWPORT',
    )
    global_scale: FloatProperty(name="Scale", default=1.0, min=1e-6, max=1e6, soft_min=0.001, soft_max=1000.0)
    use_scene_unit: BoolProperty(
        name="Scene Unit",
        description="Apply current scene's unit (as defined by unit scale) to exported data",
        default=False,
    )
    forward_axis: EnumProperty(name="Forward Axis", items=_AXIS_ITEMS, default='Y')
    up_axis: EnumProperty(name="Up Axis", items=_AXIS_ITEMS, default='Z')
    ascii_format: BoolProperty(
        name="ASCII Format",
        description="Export files in ASCII format, export as binary otherwise",
        default=False,
    )

    def invoke(self, context, _event):
        if not self.directory and bpy.data.filepath:
            self.directory = os.path.dirname(bpy.data.filepath)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, _context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        col = layout.column()
        col.prop(self, "export_selected_objects")

        col = layout.column()
        col.prop(self, "ascii_format", text="ASCII")
        col.prop(self, "global_scale")
        col.prop(self, "use_scene_unit")
        col.prop(self, "forward_axis", text="Forward")
        col.prop(self, "up_axis", text="Up")

        col = layout.column()
        col.prop(self, "apply_modifiers")
        sub = col.column()
        sub.active = self.apply_modifiers
        sub.prop(self, "ignore_mirror")
        col.prop(self, "evaluation_mode", text="Properties")

    def execute(self, context):
        directory = bpy.path.abspath(self.directory)
        if not os.path.isdir(directory):
            self.report({'ERROR'}, rpt_("Folder not found: {:s}").format(directory))
            return {'CANCELLED'}

        view_layer = context.view_layer
        meshes = [ob for ob in bpy.data.objects if ob.type == 'MESH']
        by_name = {ob.name: ob for ob in meshes}
        by_lower_name = {}
        for ob in meshes:
            by_lower_name.setdefault(ob.name.lower(), []).append(ob)
        if self.export_selected_objects:
            selected = {ob for ob in meshes if ob.name in view_layer.objects and ob.select_get(view_layer=view_layer)}
            if not selected:
                self.report({'ERROR'}, rpt_("No selected mesh objects (turn off Selection Only to replace all files)"))
                return {'CANCELLED'}

        exported = 0
        skipped = []
        failed = []
        unmatched = 0
        for filepath in sorted(_stl_files(directory)):
            name = os.path.splitext(os.path.basename(filepath))[0]
            ob = by_name.get(name)
            if ob is None:
                # File names are often case insensitive, use a match that is unambiguous.
                candidates = by_lower_name.get(name.lower(), [])
                ob = candidates[0] if len(candidates) == 1 else None
            if ob is None:
                unmatched += 1
                continue
            if self.export_selected_objects and ob not in selected:
                continue
            if ob.name not in view_layer.objects or not ob.visible_get(view_layer=view_layer):
                # Hidden objects aren't evaluated, keep their file.
                skipped.append(ob.name)
                continue
            try:
                result = bpy.ops.wm.stl_export(
                    filepath=filepath,
                    object_name=ob.name,
                    rename_objects=False,
                    apply_modifiers=self.apply_modifiers,
                    ignore_mirror=self.ignore_mirror,
                    evaluation_mode=self.evaluation_mode,
                    global_scale=self.global_scale,
                    use_scene_unit=self.use_scene_unit,
                    forward_axis=self.forward_axis,
                    up_axis=self.up_axis,
                    ascii_format=self.ascii_format,
                )
            except RuntimeError:
                # The file can't be written (read-only, or open in another program), keep going.
                failed.append(os.path.basename(filepath))
                continue
            if 'FINISHED' in result:
                exported += 1
            else:
                # Not evaluated, e.g. hidden in renders when exporting with render settings.
                skipped.append(ob.name)

        message = rpt_("Replaced {:d} STL file(s)").format(exported)
        if skipped:
            message += rpt_(", skipped hidden objects: {:s}").format(", ".join(sorted(set(skipped))))
        if failed:
            message += rpt_(", could not write: {:s}").format(", ".join(failed))
        if unmatched:
            message += rpt_(", {:d} file(s) without a matching object").format(unmatched)
        self.report({'WARNING'} if skipped or failed else {'INFO'}, message)
        return {'FINISHED'}


classes = (
    WM_OT_stl_export_all,
)
