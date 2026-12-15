"""Explicit offline saved-result review, separate from reconstruction jobs."""

import uuid

import bpy
from bpy.props import EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..importing import review


class CREATOR_OT_initialize_offline_document(bpy.types.Operator):
    bl_idname = "creator.initialize_offline_document"
    bl_label = "Copy offline document ID"
    bl_description = "Bind external saved-input requests to this document; save the blend to retain this ID"

    def execute(self, context):
        scene = context.scene
        identity = scene.get("creator_document_id")
        if not identity or sum(s.get("creator_document_id") == identity for s in bpy.data.scenes) > 1:
            scene["creator_document_id"] = uuid.uuid4().hex
        context.window_manager.clipboard = scene["creator_document_id"]
        self.report({"INFO"}, "Document ID copied; save the blend before preparing an external job")
        return {"FINISHED"}


class CREATOR_OT_import_saved_review(bpy.types.Operator, ImportHelper):
    bl_idname = "creator.import_saved_review"
    bl_label = "Import saved research comparison"
    bl_description = "Read a review JSON exported from frozen results; performs no reconstruction"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.scene is not None and review.current_collection(context.scene) is None

    def execute(self, context):
        try:
            review.import_review(context.scene, self.filepath)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class CREATOR_OT_compare_saved_review(bpy.types.Operator):
    bl_idname = "creator.compare_saved_review"
    bl_label = "Show saved comparison"
    bl_options = {"UNDO"}
    mode: EnumProperty(items=[("BOTH", "Both", "Both saved outputs"),
                              ("CANDIDATE", "Candidate", "Saved candidate"),
                              ("CONTROL", "Control", "Declared cached control")])

    @classmethod
    def poll(cls, context):
        return context.scene is not None and review.current_collection(context.scene) is not None

    def execute(self, context):
        review.compare(context.scene, self.mode)
        return {"FINISHED"}


class CREATOR_OT_withdraw_saved_review(bpy.types.Operator):
    bl_idname = "creator.withdraw_saved_review"
    bl_label = "Withdraw saved comparison"
    bl_description = "Remove unchanged imported geometry; preserve user additions and edits"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and review.current_collection(context.scene) is not None

    def execute(self, context):
        review.withdraw(context.scene)
        return {"FINISHED"}
