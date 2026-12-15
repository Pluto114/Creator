"""Blender host for frozen comparisons and saved-input research tasks.

This legacy add-on provides scoped synthetic examples and saved-result review.
The external core must never be imported into Blender's Python environment.
"""

import bpy
from bpy.props import PointerProperty

from .bridge import job_runtime, photo_prepare_runtime
from .operators import CREATOR_OT_check_configuration
from .operators.acceptance import CREATOR_OT_import_acceptance_sample
from .operators.acceptance_copy import CREATOR_OT_accept_candidate_copy
from .operators.jobs import (
    CREATOR_OT_cancel_offline_job,
    CREATOR_OT_import_job_result,
    CREATOR_OT_restore_photo_job,
    CREATOR_OT_submit_offline_job,
)
from .operators.photo_prepare import (
    CREATOR_OT_cancel_photo_prepare,
    CREATOR_OT_prepare_photo_manifest,
)
from .operators.review import (
    CREATOR_OT_compare_saved_review,
    CREATOR_OT_import_saved_review,
    CREATOR_OT_initialize_offline_document,
    CREATOR_OT_withdraw_saved_review,
)
from .properties import CreatorPreferences, CreatorSceneProperties
from .ui import CREATOR_PT_reconstruction

bl_info = {
    "name": "Creator: Thin Structure Reconstruction",
    "author": "Creator contributors",
    "version": (0, 4, 0),
    "blender": (5, 2, 0),
    "location": "3D Viewport > Sidebar > Creator",
    "description": "Prepare calibrated-photo tasks and retain candidate working copies",
    "category": "3D View",
}

_CLASSES = (
    CreatorPreferences,
    CreatorSceneProperties,
    CREATOR_OT_check_configuration,
    CREATOR_OT_import_saved_review,
    CREATOR_OT_import_acceptance_sample,
    CREATOR_OT_initialize_offline_document,
    CREATOR_OT_compare_saved_review,
    CREATOR_OT_withdraw_saved_review,
    CREATOR_PT_reconstruction,
    CREATOR_OT_submit_offline_job,
    CREATOR_OT_cancel_offline_job,
    CREATOR_OT_import_job_result,
    CREATOR_OT_restore_photo_job,
    CREATOR_OT_prepare_photo_manifest,
    CREATOR_OT_cancel_photo_prepare,
    CREATOR_OT_accept_candidate_copy,
)


def register():
    """Register host UI only; do not start processes or load model packages."""
    registered = []
    properties_added = runtime_attempted = False
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            registered.append(cls)
        bpy.types.Scene.creator_recon = PointerProperty(type=CreatorSceneProperties)
        properties_added = True
        runtime_attempted = True
        job_runtime.register()
        photo_prepare_runtime.register()
    except Exception:
        if runtime_attempted:
            photo_prepare_runtime.unregister()
            job_runtime.unregister()
        if properties_added:
            del bpy.types.Scene.creator_recon
        for cls in reversed(registered):
            bpy.utils.unregister_class(cls)
        raise


def unregister():
    """Release the properties and classes owned by this add-on."""
    photo_prepare_runtime.unregister()
    job_runtime.unregister()
    if hasattr(bpy.types.Scene, "creator_recon"):
        del bpy.types.Scene.creator_recon
    for cls in reversed(_CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
