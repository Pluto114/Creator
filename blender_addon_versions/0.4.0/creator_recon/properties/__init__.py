"""Small host settings, with no model arrays or process handles."""

import bpy
from bpy.props import EnumProperty, StringProperty

from ..bridge import catalog

ADDON_MODULE = __package__.split(".")[0]


class CreatorPreferences(bpy.types.AddonPreferences):
    """Machine-local locations for the independent reconstruction core."""

    bl_idname = ADDON_MODULE

    core_python: StringProperty(
        name="Core Python",
        description="Absolute path to the external core environment's Python executable",
        subtype="FILE_PATH",
        default="",
    )
    project_root: StringProperty(
        name="Project root",
        description="Absolute path to the Creator project containing reconstruction/pyproject.toml",
        subtype="DIR_PATH",
        default="",
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "core_python")
        layout.prop(self, "project_root")
        layout.operator("creator.check_configuration", icon="CHECKMARK")
        layout.label(text="Prepared photo tasks require fixture calibration and target marks.")


class CreatorSceneProperties(bpy.types.PropertyGroup):
    """Display feedback and persisted review identity; no core RunStatus."""

    review_id: StringProperty(name="Saved review ID", default="")
    review_status: StringProperty(name="Saved review status", default="No saved review loaded.")
    prepared_job_folder: StringProperty(name="Prepared task folder", subtype="DIR_PATH", default="")
    photo_manifest_path: StringProperty(name="Photo manifest", subtype="FILE_PATH", default="")
    photo_fraction: EnumProperty(
        name="Readout scale",
        description="Choose the frozen scale before preparation; this is not an accuracy setting",
        items=(("0.005", "Coarse (0.005)", "Camera span times 0.005"),
               ("0.0025", "Fine (0.0025)", "Camera span times 0.0025")),
        default="0.005",
    )
    accepted_copy_status: StringProperty(name="Working copy", default="No candidate copy retained.")
    acceptance_sample: EnumProperty(
        name="Acceptance example",
        description="Choose a frozen synthetic comparison; these examples do not start a model",
        items=catalog.enum_items,
    )

    configuration_status: StringProperty(
        name="Configuration status",
        default="Configuration has not been checked.",
        options={"SKIP_SAVE"},
    )
