"""User decision to retain geometry, separate from research acceptance."""

import bpy

from ..importing import review, working_copy


class CREATOR_OT_accept_candidate_copy(bpy.types.Operator):
    bl_idname = "creator.accept_candidate_copy"
    bl_label = "Keep candidate copy"
    bl_description = "Keep an independent editable geometry copy; this does not approve reconstruction quality"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and context.mode == "OBJECT"
                and review.current_collection(context.scene) is not None)

    def execute(self, context):
        try:
            _collection, created = working_copy.accept(context.scene)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, "Candidate copy retained" if created else "Existing copy kept without changes")
        return {"FINISHED"}
