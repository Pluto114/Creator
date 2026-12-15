"""Blender main-thread lifecycle; the controller only reads small status files."""

import atexit
import uuid

import bpy
from bpy.app.handlers import persistent

from .job_controller import JobController

controller = JobController()
_session = uuid.uuid4().hex


def context_token(context=None):
    context = context or bpy.context
    scene = context.scene
    if scene is None:
        return (_session, bpy.data.filepath, None, None)
    return (_session, bpy.data.filepath, scene.as_pointer(), scene.get("creator_document_id"))


def document_identity(scene):
    identity = scene.get("creator_document_id")
    if not identity:
        raise ValueError("Copy the document ID and prepare a task for this document first")
    if sum(s.get("creator_document_id") == identity for s in bpy.data.scenes) != 1:
        raise ValueError("Copied scenes share this document ID; assign a new ID before submitting")
    return identity


def tick():
    try:
        controller.poll(context_token())
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        controller.shutdown()
        return None
    return .25 if controller.status in ("running", "cancelling") else None


def start_timer():
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=.25)


@persistent
def before_load(*_args):
    global _session
    controller.shutdown()
    _session = uuid.uuid4().hex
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
