"""Use the frozen add-on builders with canonical ZIP creator-system metadata."""

import argparse
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = {
    "0.3.0": dict(script="scripts/build_g3_photo_addon.py",
        source_sha256="8274befa50246e57767fa6dcc9c6b58ebad97373d2e101d16c96443863c46093",
        archive_sha256="ffeeea8669bf3b10a5b7919371d03949d12a5f9b498821b2d5e2a2c121c1e656"),
    "0.4.0": dict(script="scripts/build_g3_workbench_addon.py",
        source_sha256="098e54fc290cda83e5139df86ff467da3c31a7bb774dfa9184e810da1a38cd3f",
        archive_sha256="8a2fdd7cd9773c171461c9b4bd4fa38a5d9a08fbcba2f513d73b4f2664682b0b"),
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(*, version, examples, output):
    if version not in BUILDERS:
        raise ValueError("Only the frozen 0.3.0 and 0.4.0 hosts are supported")
    declaration = BUILDERS[version]
    source = ROOT / declaration["script"]
    output = Path(output).resolve()
    receipt = output.with_suffix(".canonical.json")
    if output.suffix.lower() != ".zip":
        raise ValueError("A new .zip destination is required")
    if output.exists() or output.with_suffix(".build.json").exists() or receipt.exists():
        raise ValueError("Use a new immutable delivery destination")
    if sha(source) != declaration["source_sha256"]:
        raise ValueError("Frozen builder source differs; no builder was executed")
    spec = importlib.util.spec_from_file_location("frozen_addon_builder_" + version.replace(".", "_"), source)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    original = zipfile.ZipInfo

    class CanonicalZipInfo(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.create_system = 0

    # This is a single-process build boundary. Restore the module even on failure;
    # the original builder's files, compression and request semantics are unchanged.
    with patch.object(zipfile, "ZipInfo", CanonicalZipInfo):
        result = builder.build(examples, output)
    actual = sha(output)
    if actual != declaration["archive_sha256"]:
        raise ValueError("Canonical ZIP differs from the frozen archive SHA; retain this failed output")
    if sha(source) != declaration["source_sha256"]:
        raise ValueError("Frozen builder changed during execution")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or any(item.create_system != 0 for item in archive.infolist()):
            raise ValueError("Canonical ZIP creator metadata or CRC differs")
    record = dict(schema="creator-addon-canonical-build-1", passed=True, version=version,
        zip_creator_system=0, expected_sha256=declaration["archive_sha256"], archive=result,
        wrapper_sha256=sha(Path(__file__)), builder=dict(path=declaration["script"], sha256=sha(source)),
        original_build_receipt_sha256=sha(output.with_suffix(".build.json")),
        boundary="Outer build wrapper only; original frozen builders and ZIP payloads are unchanged",
        scope="Exact archive bytes validated on this Python/zlib runtime; remote CI outcome remains separate")
    with receipt.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return dict(**result, canonical_receipt=str(receipt), canonical_receipt_sha256=sha(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=tuple(BUILDERS), required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
