"""Explicit import of a checksum-bound packaged research comparison."""

import bpy

from ..bridge import catalog
from ..importing import review


class CREATOR_OT_import_acceptance_sample(bpy.types.Operator):
    bl_idname = "creator.import_acceptance_sample"
    bl_label = "Import selected example"
    bl_description = "Open saved G2 outputs; runs no reconstruction and preserves the source record"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and review.current_collection(context.scene) is None
                and context.scene.creator_recon.acceptance_sample not in ("", "NO_SAMPLES"))

    def execute(self, context):
        try:
            path, checksum = catalog.sample_path(context.scene.creator_recon.acceptance_sample)
            review.import_review(context.scene, path, expected_file_sha=checksum)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}
