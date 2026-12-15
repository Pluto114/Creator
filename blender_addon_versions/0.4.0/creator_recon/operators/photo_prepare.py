"""Explicit, asynchronous manifest preparation; never launch inference here."""

import bpy

from ..bridge import job_runtime, photo_prepare_runtime
from ..bridge.configuration import validate_configuration
from ..properties import ADDON_MODULE


class CREATOR_OT_prepare_photo_manifest(bpy.types.Operator):
    bl_idname = "creator.prepare_photo_manifest"
    bl_label = "Prepare photo task"
    bl_description = "Validate the chosen manifest outside Blender and prepare a new task for this document"

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and ADDON_MODULE in context.preferences.addons
                and photo_prepare_runtime.controller.status not in ("running", "cancelling")
                and job_runtime.controller.status not in ("running", "cancelling"))

    def execute(self, context):
        try:
            preferences = context.preferences.addons[ADDON_MODULE].preferences
            issues = validate_configuration(bpy.path.abspath(preferences.core_python),
                                            bpy.path.abspath(preferences.project_root))
            if issues:
                raise ValueError(" | ".join(issues))
            value = context.scene.creator_recon.photo_manifest_path
            if not value.strip():
                raise ValueError("Choose an original-input photo manifest first")
            photo_prepare_runtime.start(context, bpy.path.abspath(value),
                                        float(context.scene.creator_recon.photo_fraction))
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, "Preparing inputs; save this blend to retain its task document ID")
        return {"FINISHED"}


class CREATOR_OT_cancel_photo_prepare(bpy.types.Operator):
    bl_idname = "creator.cancel_photo_prepare"
    bl_label = "Cancel preparation"
    bl_description = "Cancel only this document's owned input-preparation process"

    @classmethod
    def poll(cls, context):
        return photo_prepare_runtime.controller.status in ("running", "cancelling")

    def execute(self, context):
        try:
            photo_prepare_runtime.cancel()
        except (ValueError, OSError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}
