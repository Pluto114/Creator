"""Manifest preparation and result decisions; no freehand ROI editor."""

import json
import textwrap

import bpy

from ..bridge import job_runtime, photo_prepare_runtime
from ..importing import review
from ..properties import ADDON_MODULE


class CREATOR_PT_reconstruction(bpy.types.Panel):
    """Expose the current scaffold's actual capabilities without mock results."""

    bl_label = "Creator Reconstruction"
    bl_idname = "CREATOR_PT_reconstruction"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Creator"

    def draw(self, context):
        layout = self.layout
        status = layout.box()
        status.label(text="Research comparisons", icon="INFO")
        status.label(text="Local rods with explicit target marks")
        if context.scene is not None:
            samples = status.box()
            samples.label(text="G2 synthetic acceptance examples")
            samples.prop(context.scene.creator_recon, "acceptance_sample", text="Example")
            samples.operator("creator.import_acceptance_sample", icon="IMPORT")
        status.operator("creator.import_saved_review", icon="IMPORT")
        status.operator("creator.initialize_offline_document", icon="COPYDOWN")
        row = status.row(align=True)
        for mode, title in (("BOTH", "Both"), ("CANDIDATE", "Candidate"), ("CONTROL", "Control")):
            row.operator("creator.compare_saved_review", text=title).mode = mode
        status.operator("creator.accept_candidate_copy", icon="DUPLICATE")
        status.operator("creator.withdraw_saved_review", icon="TRASH")
        if context.scene is not None:
            status.label(text=context.scene.creator_recon.review_status)
            for line in textwrap.wrap(context.scene.creator_recon.accepted_copy_status, width=42):
                status.label(text=line)
            collection = review.current_collection(context.scene)
            if collection is not None:
                try:
                    metadata = json.loads(collection.get("creator_review_metadata", "{}"))
                    if metadata.get("schema") == "creator-acceptance-review-1":
                        status.label(text="Scope: synthetic local rods, default 504")
                        if not metadata.get("scope_applies_to_configuration"):
                            status.label(text="756 sensitivity comparison", icon="INFO")
                        passed = metadata.get("gate_status") == "PASSED_FIXED_BATCH"
                        status.label(text="Frozen batch: " + ("passed" if passed else "failed"),
                                     icon="CHECKMARK" if passed else "ERROR")
                        status.label(text="Real photos remain unverified.")
                    else:
                        status.label(text="Historical research / unassessed task")
                        status.label(text="No G2 sign-off for this record.")
                except (TypeError, ValueError):
                    status.label(text="Saved source details unavailable.", icon="ERROR")

        addon = context.preferences.addons.get(ADDON_MODULE)
        if addon is None:
            layout.label(text="Enable the add-on in Preferences to configure it.")
            return

        layout.prop(addon.preferences, "core_python")
        layout.prop(addon.preferences, "project_root")
        prepare = layout.box()
        prepare.label(text="1. Prepare from photo manifest")
        prepare.label(text="5 images / public fixture / 6 marks")
        prepare.prop(context.scene.creator_recon, "photo_manifest_path")
        prepare.prop(context.scene.creator_recon, "photo_fraction")
        prepare.operator("creator.prepare_photo_manifest", icon="FILE_TICK")
        prepare.operator("creator.cancel_photo_prepare", icon="CANCEL")
        prepare.label(text="Preparation: " + photo_prepare_runtime.controller.status)
        if photo_prepare_runtime.controller.error:
            for line in textwrap.wrap(str(photo_prepare_runtime.controller.error), width=42):
                prepare.label(text=line)
        prepare.label(text="Preparing does not run reconstruction.")
        task = layout.box()
        task.label(text="2. Run prepared task")
        task.prop(context.scene.creator_recon, "prepared_job_folder")
        task.operator("creator.submit_offline_job", icon="PLAY")
        task.operator("creator.cancel_offline_job", icon="CANCEL")
        task.label(text="Task: " + job_runtime.controller.status)
        if job_runtime.controller.error:
            for line in textwrap.wrap(str(job_runtime.controller.error), width=42):
                task.label(text=line)
        task.label(text="3. Import or restore explicitly")
        task.operator("creator.import_job_result", icon="IMPORT")
        task.operator("creator.restore_photo_job", icon="RECOVER_LAST")
        layout.operator("creator.check_configuration", icon="CHECKMARK")
        layout.label(text="Checking paths does not start a process.")
        if context.scene is not None:
            layout.label(text=context.scene.creator_recon.configuration_status)
