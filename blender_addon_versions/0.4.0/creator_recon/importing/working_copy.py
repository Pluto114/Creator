"""Retain a candidate as independent user geometry, never as quality approval."""

import json
import uuid

import bpy

from . import review

COPY_ID = "creator_working_copy_id"
REVIEW_ID = "creator_working_copy_source_review_id"


def candidate(scene):
    collection = review.current_collection(scene)
    if collection is None:
        raise ValueError("Import a comparison before retaining a candidate")
    objects = [obj for obj in collection.objects if obj.get(review.OWNER) == collection[review.OWNER]
               and obj.get("creator_review_role") == "candidate"]
    if len(objects) != 1 or objects[0].type != "MESH":
        raise ValueError("The current comparison has no unique mesh candidate")
    return collection, objects[0]


def accept(scene):
    """Create once per review. Existing edited working copies are never replaced."""
    source, obj = candidate(scene)
    original_id = source[review.OWNER]
    existing = next((c for c in scene.collection.children if c.get(REVIEW_ID) == original_id), None)
    if existing is not None:
        scene.creator_recon.accepted_copy_status = "Existing candidate copy retained; no geometry replaced."
        return existing, False
    if obj.mode != "OBJECT":
        raise ValueError("Return to Object Mode before retaining the candidate")
    # Evaluated geometry preserves visible mesh edits/modifiers without linking
    # the copy back to the comparison's mesh, modifiers, constraints or parents.
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = bpy.data.meshes.new_from_object(evaluated)
    if not mesh.vertices or not mesh.edges:
        bpy.data.meshes.remove(mesh)
        raise ValueError("This candidate has no geometry to retain")
    identity = uuid.uuid4().hex
    collection = bpy.data.collections.new("Creator candidate copy " + identity[:8])
    copy = None
    try:
        copy = bpy.data.objects.new("Candidate working copy " + identity[:8], mesh)
        collection.objects.link(copy)
        copy.matrix_world = evaluated.matrix_world.copy()
        copy.color = obj.color
        copy.show_in_front = True
        copy.display_type = "WIRE"
        copy[COPY_ID] = identity
        collection[COPY_ID] = identity
        collection[REVIEW_ID] = original_id
        metadata = dict(schema="creator-candidate-working-copy-1", working_copy_id=identity,
            source_review_id=original_id, source_review_file_sha256=source.get("creator_review_file_sha256"),
            source_review_metadata=json.loads(source["creator_review_metadata"]),
            source_geometry_sha256=obj.get("creator_review_source_geometry_sha256"),
            accepted_geometry_sha256=review.geometry_digest(copy),
            edited_from_import=review.geometry_digest(obj) != obj.get("creator_review_initial_geometry_sha256")
                or bool(obj.modifiers or obj.constraints or obj.parent or obj.animation_data),
            decision_kind="retain_user_geometry_copy", new_quality_assessment=False,
            geometry_mode="evaluated_mesh_snapshot", source_file_unchanged=True)
        collection["creator_working_copy_metadata"] = json.dumps(metadata, sort_keys=True)
        scene.collection.children.link(collection)
    except Exception:
        if copy is not None:
            bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.collections.remove(collection)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise
    # Neither collection nor object carries review.OWNER. The existing withdraw
    # operation can remove its comparison while this independent copy survives.
    scene.creator_recon.accepted_copy_status = "Candidate copy retained; research quality status unchanged."
    return collection, True
