"""Blender main-thread preparation lifecycle; no core imports or arrays."""

import atexit
import uuid

import bpy
from bpy.app.handlers import persistent

from ..properties import ADDON_MODULE
from . import job_runtime
from .photo_prepare import PrepareController

controller = PrepareController()
_published = None


def start(context, manifest, fraction=.005):
    global _published
    if job_runtime.controller.status in ("running", "cancelling"):
        raise ValueError("Wait for or cancel the running computation first")
    scene = context.scene
    if not scene.get("creator_document_id"):
        scene["creator_document_id"] = uuid.uuid4().hex
    document_id = job_runtime.document_identity(scene)
    preferences = context.preferences.addons[ADDON_MODULE].preferences
    controller.start(manifest, python=bpy.path.abspath(preferences.core_python),
        project_root=bpy.path.abspath(preferences.project_root), document_id=document_id,
        context_token=job_runtime.context_token(context), fraction=fraction)
    _published = None
    start_timer()


def tick():
    global _published
    try:
        controller.poll(job_runtime.context_token())
        if controller.ready and _published != controller.folder:
            bpy.context.scene.creator_recon.prepared_job_folder = str(controller.task_folder)
            _published = controller.folder
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        controller.shutdown()
        return None
    return .25 if controller.status == "running" else None


def start_timer():
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=.25)


def cancel():
    return controller.cancel()


def shutdown():
    before_load()


@persistent
def before_load(*_args):
    global _published
    controller.shutdown()
    _published = None
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)


def register():
    if before_load not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(before_load)
    atexit.register(controller.shutdown)


def unregister():
    before_load()
    if before_load in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(before_load)
    atexit.unregister(controller.shutdown)
