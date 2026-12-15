"""Check pinned local release evidence; never commit, tag, upload or use a network."""

import argparse
import hashlib
import json
import re
import stat
import zipfile
from pathlib import Path

SCHEMA = "creator-release-gate-1"
EVIDENCE_SCHEMA = "creator-release-evidence-1"
PUBLIC_GATES = ("licenses", "human_ux", "second_machine", "target_ci", "authorization")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def load(path):
    def nonfinite(value):
        raise ValueError("Nonfinite JSON: " + value)
    with Path(path).open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, "Metadata exceeds 8 MiB")
    result = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=object_pairs,
                        parse_constant=nonfinite)
    require(isinstance(result, dict), "Metadata must be an object")
    return result


def safe_path(root, name):
    require(isinstance(name, str) and name and "\\" not in name and ":" not in name
            and not name.startswith("/") and all(p not in ("", ".", "..") for p in name.split("/")),
            "Unsafe relative path: " + repr(name))
    root = Path(root).resolve()
    path = root / name
    require(path.resolve().is_relative_to(root), "Path escapes material root: " + name)
    for part in (path, *path.parents):
        if part == root:
            break
        require(not part.is_symlink(), "Symlink is not release evidence: " + name)
    return path


def checked_ref(root, ref):
    require(isinstance(ref, dict), "Missing file reference")
    require(isinstance(ref.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]), "Invalid SHA256 reference")
    require(type(ref.get("bytes")) is int and ref["bytes"] >= 0, "Invalid byte count")
    path = safe_path(root, ref.get("path"))
    require(path.is_file(), "Missing material: " + ref["path"])
    require(path.stat().st_size == ref["bytes"] and digest(path) == ref["sha256"],
            "Material SHA/size differs: " + ref["path"])
    return path


def check_source(material_root, source_root, binding):
    require(isinstance(binding, dict), "Missing source binding")
    manifest_ref = binding.get("manifest")
    manifest_path = checked_ref(material_root, manifest_ref)
    manifest = load(manifest_path)
    require(manifest.get("schema") == "creator-source-review-bundle-1", "Unsupported source manifest")
    require(manifest.get("provisional") is False, "Provisional source cannot pass release gate")
    files = manifest.get("files")
    require(isinstance(files, dict) and files, "Empty source inventory")
    require(len(files) == len({p.casefold() for p in files}), "Case-colliding source paths")
    for name, item in files.items():
        require(isinstance(item, dict) and set(item) == {"sha256", "bytes"}, "Invalid source entry")
        checked_ref(source_root, dict(path=name, **item))
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    source_id = hashlib.sha256(canonical).hexdigest()
    require(source_id == manifest.get("source_id") == binding.get("source_id"), "Source ID differs")
    companions = {}
    for name in ("archive", "exclusions", "git_status"):
        path = checked_ref(manifest_path.parent, manifest.get(name))
        require(path.resolve().is_relative_to(Path(material_root).resolve()), "Source companion escapes material root")
        companions[name] = path
    archive = companions["archive"]
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(files) == manifest["archive"].get("member_count")
                and set(names) == set(files), "Source ZIP inventory differs")
        for entry in bundle.infolist():
            safe_path(source_root, entry.filename)
            require(not stat.S_ISLNK(entry.external_attr >> 16), "ZIP symlink rejected")
            expected = files[entry.filename]
            with bundle.open(entry) as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            require(sha == expected["sha256"] and entry.file_size == expected["bytes"],
                    "Source ZIP member differs: " + entry.filename)
    return source_id, manifest_ref["sha256"], files


def bound_evidence(root, reference, kind, source_id, manifest_sha, release_fingerprint):
    value = load(checked_ref(root, reference))
    require(value.get("schema") == EVIDENCE_SCHEMA and value.get("kind") == kind,
            "Evidence schema/kind differs: " + kind)
    require(value.get("passed") is True, "Evidence did not pass: " + kind)
    require(value.get("source_id") == source_id
            and value.get("source_manifest_sha256") == manifest_sha, "Evidence source differs: " + kind)
    require(value.get("release_fingerprint") == release_fingerprint, "Evidence release differs: " + kind)
    for key in ("recorded_at", "reviewer", "scope"):
        require(isinstance(value.get(key), str) and value[key].strip(), "Missing evidence " + key)
    return value


def check_gate(metadata, *, material_root, source_root, mode="public"):
    report = dict(schema="creator-release-gate-report-1", mode=mode, local_materials_valid=False,
                  public_release_ready=False, local_errors=[], public_blockers=[], release_actions_performed=[],
                  network_calls=0, limits="Checks pinned evidence consistency, not human identity or legal truth")
    try:
        require(mode in ("local", "public"), "Unsupported mode")
        value = load(metadata)
        report["metadata_sha256"] = digest(metadata)
        require(value.get("schema") == SCHEMA and value.get("version") == "0.4.0", "Unsupported release metadata")
        source_id, manifest_sha, files = check_source(material_root, source_root, value.get("source"))
        artifacts = value.get("artifacts")
        require(isinstance(artifacts, list) and artifacts and all(isinstance(i, dict) for i in artifacts),
                "Missing or invalid artifacts")
        require({item.get("role") for item in artifacts if isinstance(item, dict)} == {"addon", "reproduction"}
                and len(artifacts) == 2, "Require exactly addon and reproduction artifacts")
        for item in artifacts:
            checked_ref(material_root, item.get("file"))
        documents = value.get("documents")
        require(isinstance(documents, dict) and set(documents) == {"release_notes", "known_limitations"},
                "Require release notes and known limitations")
        for name, ref in documents.items():
            path = checked_ref(material_root, ref)
            require(path.stat().st_size > 0, "Empty release document: " + name)
            require(any(item == dict(sha256=ref["sha256"], bytes=ref["bytes"]) for item in files.values()),
                    "Release document not in source snapshot: " + name)
        fingerprint = hashlib.sha256(json.dumps(dict(version=value["version"], source_id=source_id,
            source_manifest_sha256=manifest_sha, artifacts=artifacts, documents=documents),
            sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        report.update(source_id=source_id, source_manifest_sha256=manifest_sha, release_fingerprint=fingerprint)
        ci_path = checked_ref(material_root, value.get("local_ci"))
        ci = load(ci_path)
        require(ci.get("schema") == "creator-release-ci-1" and ci.get("passed") is True
                and ci.get("source_id") == source_id and ci.get("source_manifest_sha256") == manifest_sha,
                "Local CI source/schema/result differs")
        require(ci.get("suite_completed") is True and ci.get("offline") is True
                and ci.get("remaining_stage_ids") == []
                and isinstance(ci.get("stages"), list) and ci["stages"], "Incomplete local CI evidence")
        require(all(isinstance(item, dict) and item.get("passed") is True
                    and isinstance(item.get("id"), str) and item["id"]
                    and type(item.get("exit_code")) is int and item["exit_code"] == 0 for item in ci["stages"]),
                "Local CI contains unsuccessful checks")
        require(isinstance(ci.get("machine_id"), str) and ci["machine_id"], "Local CI machine ID missing")
        for item in ci["stages"]:
            log = safe_path(ci_path.parent, item.get("log"))
            require(log.is_file() and digest(log) == item.get("log_sha256"), "CI stage log differs")
        rebuilt = ci.get("artifacts")
        require(isinstance(rebuilt, list) and rebuilt, "Missing rebuilt CI artifact")
        addon = next(i["file"] for i in artifacts if i["role"] == "addon")
        require(any(isinstance(i, dict) and i.get("sha256") == addon["sha256"]
                    and i.get("bytes") == addon["bytes"] for i in rebuilt), "CI build differs from addon artifact")
        for item in rebuilt:
            checked_ref(ci_path.parent, item)
        report["local_materials_valid"] = True
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        report["local_errors"].append(str(error))
        return report

    publication = value.get("publication", {})
    if not isinstance(publication, dict):
        publication = {}
    target = publication.get("target", {})
    if not isinstance(target, dict):
        target = {}
    target_valid = (isinstance(target.get("repository"), str) and target["repository"].startswith("https://")
                    and isinstance(target.get("commit"), str) and re.fullmatch(r"[0-9a-f]{40}", target["commit"])
                    and target.get("tag") == "v0.4.0")
    if publication.get("status") != "requested" or not target_valid:
        report["public_blockers"].append("Publication deliberately deferred or target commit/tag missing")
    for kind in PUBLIC_GATES:
        try:
            gate = publication.get(kind)
            require(isinstance(gate, dict) and gate.get("status") == "approved", "Pending: " + kind)
            proof = bound_evidence(material_root, gate.get("evidence"), kind, source_id, manifest_sha, fingerprint)
            if kind == "licenses":
                for field in ("own_code", "blender_host", "materials", "model_usage", "third_party_notices"):
                    require(proof.get(field) == "resolved", "Unresolved license scope: " + field)
                require(proof.get("decision") == "authorize_distribution", "Owner has not authorized licensing")
                require(isinstance(proof.get("license_files"), list) and proof["license_files"], "No license materials")
                for item in proof["license_files"]:
                    checked_ref(material_root, item)
            elif kind == "human_ux":
                require(proof.get("human_performed") is True and proof.get("full_checklist_passed") is True,
                        "Automation does not prove human UX")
            elif kind == "second_machine":
                require(proof.get("independent_device") is True and proof.get("full_flow_passed") is True
                        and isinstance(proof.get("machine_id"), str) and proof["machine_id"]
                        and proof["machine_id"] != ci["machine_id"], "Same-machine copy is not second-device evidence")
            elif kind == "target_ci":
                require(target_valid and proof.get("target") == target and proof.get("target_tree_matches_source") is True
                        and isinstance(proof.get("run_url"), str) and proof["run_url"].startswith("https://"),
                        "Target CI is not bound to the final commit and source")
            elif kind == "authorization":
                require(target_valid and proof.get("target") == target
                        and proof.get("explicit_owner_authorization") is True
                        and proof.get("action") == "commit_tag_upload", "No explicit release authorization")
        except (OSError, ValueError, KeyError, TypeError) as error:
            report["public_blockers"].append(str(error))
    report["public_release_ready"] = not report["public_blockers"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--material-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("public", "local"), default="public")
    parser.add_argument("--report", type=Path, help="Optional new report; never overwrite an existing record")
    args = parser.parse_args()
    report = check_gate(args.metadata, material_root=args.material_root, source_root=args.source_root, mode=args.mode)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    print(rendered, end="")
    if not report["local_materials_valid"]:
        return 2
    return 0 if args.mode == "local" or report["public_release_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
