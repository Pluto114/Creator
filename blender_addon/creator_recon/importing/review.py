"""Owned saved-result geometry, with source files left untouched."""

import json
import uuid

import bpy

from ..bridge.review_loader import load
from ..bridge.review_payload import digest

OWNER = "creator_review_id"


def geometry_digest(obj):
    if obj.type != "MESH":
        return None
    return digest(dict(vertices=[list(v.co) for v in obj.data.vertices],
                       edges=[list(e.vertices) for e in obj.data.edges],
                       faces=[list(p.vertices) for p in obj.data.polygons],
                       matrix=[list(row) for row in obj.matrix_world]))


def current_collection(scene):
    identity = scene.creator_recon.review_id
    return next((c for c in scene.collection.children if identity and c.get(OWNER) == identity), None)


def import_review(scene, path, expected_job=None, expected_file_sha=None):
    if current_collection(scene) is not None:
        raise ValueError("Withdraw the active saved review before importing another")
    payload, file_sha = load(path, document_id=scene.get("creator_document_id"), expected_job=expected_job)
    if expected_file_sha is not None and file_sha != expected_file_sha:
        raise ValueError("Example file differs from its packaged catalog")
    if payload["schema"] == "creator-live-review-1" and sum(
            s.get("creator_document_id") == payload["document_id"] for s in bpy.data.scenes) != 1:
        raise ValueError("Copied scenes share the live result document ID")
    identity = uuid.uuid4().hex
    collection = bpy.data.collections.new("Creator saved review " + payload["row_key"][:48])
    collection[OWNER] = identity
    collection["creator_review_metadata"] = json.dumps({k: payload[k] for k in (
        "schema", "run_id", "row_key", "control_label", "gate_status",
        "coordinate_space", "research_status")}, sort_keys=True)
    metadata = json.loads(collection["creator_review_metadata"])
    if payload["schema"] == "creator-acceptance-review-1":
        for field in ("source_normal_sha256", "source_decision_sha256", "source_evaluation_sha256",
                      "case_id", "process_res", "repeat", "fraction", "representation", "comparison",
                      "acceptance_scope", "scope_applies_to_configuration"):
            metadata[field] = payload[field]
        metadata["source_kind"] = "sealed_normal"
    else:
        provenance = "source_result_sha256" if "source_result_sha256" in payload else "source_evaluation_sha256"
        metadata[provenance] = payload[provenance]
    if "document_id" in payload:
        metadata["document_id"] = payload["document_id"]
    collection["creator_review_metadata"] = json.dumps(metadata, sort_keys=True)
    collection["creator_review_file_sha256"] = file_sha
    collection["creator_review_source"] = str(path)
    created = []
    meshes = []
    try:
        for role, color in (("control", (0.95, 0.35, 0.10, 1.)), ("candidate", (0.1, 0.65, 1., 1.))):
            item = payload[role]
            mesh = bpy.data.meshes.new("Creator " + role + " centerlines")
            meshes.append(mesh)
            vertices = [point for segment in item["segments"] for point in segment]
            edges = [(2*i, 2*i+1) for i in range(len(item["segments"]))]
            mesh.from_pydata(vertices, edges, [])
            obj = bpy.data.objects.new("Saved " + role + " | " + payload["row_key"][:40], mesh)
            created.append(obj)
            collection.objects.link(obj)
            obj[OWNER] = identity
            obj["creator_review_role"] = role
            obj["creator_review_source_geometry_sha256"] = item["geometry_sha256"]
            obj["creator_review_state"] = item["state"]
            obj["creator_review_initial_geometry_sha256"] = geometry_digest(obj)
            obj.color = color
            obj.show_in_front = True
            obj.display_type = "WIRE"
        # Link only once all objects and receipts are complete.
        scene.collection.children.link(collection)
    except Exception:
        for obj in created:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        bpy.data.collections.remove(collection)
        raise
    scene.creator_recon.review_id = identity
    if payload["schema"] == "creator-acceptance-review-1":
        scene.creator_recon.review_status = (
            f"{payload['case_id']} | {payload['process_res']} | {payload['representation']} | "
            f"{len(payload['candidate']['segments'])} candidate / {len(payload['control']['segments'])} control segments")
    else:
        scene.creator_recon.review_status = payload["gate_status"] + " | " + payload["run_id"]
    return collection


def compare(scene, mode):
    if mode not in ("BOTH", "CANDIDATE", "CONTROL"):
        raise ValueError("Unknown comparison mode")
    collection = current_collection(scene)
    if collection is None:
        raise ValueError("No active saved review")
    for obj in collection.objects:
        if obj.get(OWNER) == collection[OWNER]:
            hide = mode != "BOTH" and obj.get("creator_review_role", "").upper() != mode
            obj.hide_set(hide)
            obj.hide_render = hide


def withdraw(scene):
    collection = current_collection(scene)
    if collection is None:
        raise ValueError("No active saved review")
    removed, preserved = 0, 0
    shared_collection = collection.users > 1
    for obj in list(collection.objects):
        if obj.get(OWNER) != collection[OWNER]:
            continue
        # A working copy, edit, modifier or extra linkage must survive withdrawal.
        if (shared_collection or obj.type != "MESH" or obj.data is None
                or obj.users > 1 or len(obj.users_collection) != 1
                or obj.modifiers or obj.animation_data or obj.constraints or obj.parent or obj.children
                or obj.material_slots or obj.data.shape_keys or obj.data.animation_data
                or obj.data.users != 1
                or geometry_digest(obj) != obj.get("creator_review_initial_geometry_sha256")):
            obj.hide_set(False)
            obj.hide_render = False
            preserved += 1
            continue
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        removed += 1
    if not shared_collection and not collection.objects and not collection.children:
        bpy.data.collections.remove(collection)
    scene.creator_recon.review_id = ""
    scene.creator_recon.review_status = f"Withdrawn {removed}; preserved {preserved} edited/shared objects."
    return removed, preserved
