"""Explicit prepared-task submission, recovery, cancellation and result import."""

import bpy

from ..bridge import job_runtime as runtime
from ..bridge import photo_prepare_runtime
from ..bridge.configuration import validate_configuration
from ..importing import review
from ..properties import ADDON_MODULE


class CREATOR_OT_submit_offline_job(bpy.types.Operator):
    bl_idname = "creator.submit_offline_job"
    bl_label = "Run prepared enhancement"
    bl_description = "Run a prepared photo or saved-input task in an owned external process"

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and ADDON_MODULE in context.preferences.addons
                and photo_prepare_runtime.controller.status not in ("running", "cancelling")
                and runtime.controller.status not in ("running", "cancelling"))

    def execute(self, context):
        preferences = context.preferences.addons[ADDON_MODULE].preferences
        try:
            issues = validate_configuration(preferences.core_python, preferences.project_root)
            if issues:
                raise ValueError(" | ".join(issues))
            runtime.controller.start(bpy.path.abspath(context.scene.creator_recon.prepared_job_folder),
                python=bpy.path.abspath(preferences.core_python),
                project_root=bpy.path.abspath(preferences.project_root),
                document_id=runtime.document_identity(context.scene),
                context_token=runtime.context_token(context))
            runtime.start_timer()
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class CREATOR_OT_cancel_offline_job(bpy.types.Operator):
    bl_idname = "creator.cancel_offline_job"
    bl_label = "Cancel enhancement"

    @classmethod
    def poll(cls, context):
        return runtime.controller.status in ("running", "cancelling")

    def execute(self, context):
        try:
            runtime.controller.cancel()
            runtime.start_timer()
        except OSError as exc:
            runtime.controller.shutdown()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class CREATOR_OT_import_job_result(bpy.types.Operator):
    bl_idname = "creator.import_job_result"
    bl_label = "Import completed enhancement"
    bl_description = "Explicitly import the completed task in its submitting document"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and runtime.controller.ready
                and review.current_collection(context.scene) is None)

    def execute(self, context):
        try:
            runtime.controller.poll(runtime.context_token(context))
            if not runtime.controller.ready:
                raise ValueError("No completed task belonging to this document session")
            if runtime.document_identity(context.scene) != runtime.controller.document_id:
                raise ValueError("Task document differs")
            runtime.controller.verify_import()
            review.import_review(context.scene, runtime.controller.folder / "review.json",
                expected_job=dict(job_id=runtime.controller.job_id,
                    document_id=runtime.controller.document_id, request_sha256=runtime.controller.request_sha256))
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class CREATOR_OT_restore_photo_job(bpy.types.Operator):
    bl_idname = "creator.restore_photo_job"
    bl_label = "Restore completed photo task"
    bl_description = "Verify a completed task for this document and current method/model; import stays explicit"

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and ADDON_MODULE in context.preferences.addons
                and photo_prepare_runtime.controller.status not in ("running", "cancelling")
                and runtime.controller.status not in ("running", "cancelling"))

    def execute(self, context):
        preferences = context.preferences.addons[ADDON_MODULE].preferences
        try:
            runtime.controller.restore(bpy.path.abspath(context.scene.creator_recon.prepared_job_folder),
                project_root=bpy.path.abspath(preferences.project_root),
                document_id=runtime.document_identity(context.scene),
                context_token=runtime.context_token(context))
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}
