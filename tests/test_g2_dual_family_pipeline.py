"""Integration boundaries: camera/evidence identity and saved patch rollback."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g2_dual_family_pipeline as p  # noqa: E402


def views():
    frames, cameras = [], []
    for i in range(5):
        pool, observations = dict(candidates=[dict(token=k) for k in range(10)]), dict(rows=[])
        frames.append(dict(view_id=str(i), rgb_sha256="a"*64, size_wh=[640, 480], guide_xyxy=[[0, 20], [0, 459]],
            pool=pool, observations=observations, pool_sha256=p.canonical_hash(pool), observation_sha256=p.canonical_hash(observations)))
        cameras.append(dict(view_id=str(i), state="validated", K_index=[[500, 0, 319.5], [0, 500, 239.5], [0, 0, 1]],
            world_to_camera_cv=[[1, 0, 0, i], [0, 1, 0, 0], [0, 0, 1, 0]]))
    return frames, cameras


class Contracts(unittest.TestCase):
    def test_actual_camera_gate_order_and_cap(self):
        frames, cameras = views()
        before = copy.deepcopy(frames)
        actual = p.native_views(frames, cameras, dict(candidate_cap=8))
        self.assertEqual(frames, before)
        self.assertEqual(actual[0]["candidates"], frames[0]["pool"]["candidates"][:8])
        with self.assertRaises(ValueError):
            p.native_views(frames, list(reversed(cameras)), dict(candidate_cap=8))
        cameras[0]["state"] = "withheld"
        with self.assertRaises(ValueError):
            p.native_views(frames, cameras, dict(candidate_cap=8))

    def test_mutated_candidate_or_observation_is_rejected(self):
        for key in ("pool", "observations"):
            frames, cameras = views()
            frames[0][key]["changed"] = True
            with self.assertRaises(ValueError):
                p.native_views(frames, cameras, dict(candidate_cap=8))

    def test_real_empty_and_nonempty_patch_roundtrip(self):
        parent = p.ROOT / ".local/tmp"
        with tempfile.TemporaryDirectory(dir=parent, prefix="g2-pipeline-contract-") as tmp:
            folder = Path(tmp)
            self.assertTrue(folder.resolve().is_relative_to(parent.resolve()))
            bundle = folder / "bundle"
            frames = [dict(frame_id="view_00", image_sha256="a"*64, prediction_size_wh=[3, 3])]
            points = np.array([[0., 0., 1.], [0., 1., 1.]])
            ids = np.array([[0, 0, 0], [0, 1, 0]], dtype=np.uint32)
            p.point.write_snapshot(bundle / "base", points, ids, frames=frames, world_frame_id="test", length_unit="meter",
                source_prediction_sha256="b"*64, point_policy="contract")
            base = p.point.compose(bundle / "base")
            source = folder / "source.json"
            p.write(source, dict(gt_read=False))
            for name, segments in (("empty", []), ("line", [[[0, 0, 1], [0, 1, 1]]])):
                result = p.persist(bundle, base, frames, name, dict(state="accepted" if segments else "rejected", segments=segments), source, "c"*64)
                self.assertTrue(result["withdrawn_bytes_equal"] and result["saved_views_reopened"])
                manifest = p.rgb.read(bundle / ("patch-"+name) / "manifest.json")
                self.assertEqual(manifest["metadata"]["method"]["version"], p.VERSION)


if __name__ == "__main__":
    unittest.main()
