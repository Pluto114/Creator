"""Known-coordinate checks for G2 readout interventions, with no experiment data."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import g2_readout_interventions as intervention  # noqa: E402


def fixture():
    context = dict(sha256="same-context", association=dict(anchor_point_count=6, anchors_sha256="marks"))
    adapter = SimpleNamespace(points=np.array([[9., 8., 7.], [6., 5., 4.]]),
                              input_point_count=10, context=context)
    segments = np.array([[[0., 0., 0.], [1., 0., 0.]]])
    policy = dict(voxel_size=.8, origin=np.array([.1, .2, .3]))
    return adapter, segments, policy


class ReadoutInterventionContracts(unittest.TestCase):
    def test_native_only_forwards_filtered_curve_samples_without_base_points(self):
        adapter, segments, policy = fixture()
        expected_samples = np.array([[0., 0., 0.], [1 / 3, 0., 0.],
                                     [2 / 3, 0., 0.], [1., 0., 0.]])
        keep = np.array([True, False, True, True])
        with patch.object(intervention, "chain_support_mask", return_value=keep) as support, \
                patch.object(intervention.reader, "readout", return_value={}) as readout:
            intervention.read_intervention(adapter, segments, policy, "native_only")
        np.testing.assert_allclose(support.call_args.args[0], expected_samples, rtol=0, atol=1e-15)
        self.assertIs(support.call_args.args[1], adapter.context)
        np.testing.assert_allclose(readout.call_args.args[0], expected_samples[keep], rtol=0, atol=1e-15)
        self.assertEqual(readout.call_args.args[1], .8)
        np.testing.assert_array_equal(readout.call_args.args[2], policy["origin"])
        self.assertIs(readout.call_args.args[3], adapter.context)

    def test_fine_sampling_retains_base_and_does_not_shrink_reader_voxels(self):
        adapter, segments, policy = fixture()
        expected_samples = np.array([[0., 0., 0.], [.2, 0., 0.], [.4, 0., 0.],
                                     [.6, 0., 0.], [.8, 0., 0.], [1., 0., 0.]])
        keep = np.array([True, True, False, True, True, True])
        with patch.object(intervention, "chain_support_mask", return_value=keep) as support, \
                patch.object(intervention.reader, "readout", return_value={}) as readout:
            intervention.read_intervention(adapter, segments, policy, "matched_base_fixed_fine_sampling")
        np.testing.assert_allclose(support.call_args.args[0], expected_samples, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(readout.call_args.args[0][:2], adapter.points)
        np.testing.assert_allclose(readout.call_args.args[0][2:], expected_samples[keep], rtol=0, atol=1e-15)
        self.assertEqual(readout.call_args.args[1], .8)
        self.assertIs(support.call_args.args[1], adapter.context)
        self.assertIs(readout.call_args.args[3], adapter.context)

    def test_composed_readout_array_does_not_alias_readonly_source_geometry(self):
        adapter, segments, policy = fixture()
        before = (adapter.points.copy(), segments.copy(), policy["origin"].copy())
        for source in (adapter.points, segments, policy["origin"]):
            source.setflags(write=False)

        def alter_combined_array(values, unused_size, unused_origin, unused_context):
            values[:] = -999
            return {}

        for mode in intervention.INTERVENTIONS:
            with self.subTest(mode=mode), \
                    patch.object(intervention, "chain_support_mask",
                                 side_effect=lambda samples, context: np.ones(len(samples), bool)), \
                    patch.object(intervention.reader, "readout", side_effect=alter_combined_array):
                intervention.read_intervention(adapter, segments, policy, mode)
            for source, original in zip((adapter.points, segments, policy["origin"]), before):
                np.testing.assert_array_equal(source, original)
                self.assertFalse(source.flags.writeable)

    def test_invalid_geometry_and_call_policy_stop_before_support_or_reader(self):
        adapter, segments, policy = fixture()
        invalid = [
            (segments, policy, "unfrozen-mode"),
            (segments, {**policy, "custom_threshold": 0}, "native_only"),
            (np.array([1., 2., 3.]), policy, "native_only"),
            (np.array([[[0., 0., 0.], [np.nan, 0., 0.]]]), policy, "native_only"),
            (np.zeros((1, 2, 3)), policy, "native_only"),
        ]
        invalid += [(segments, {**policy, "voxel_size": size}, "native_only")
                    for size in (True, 0., -1., np.inf, np.nan)]
        invalid += [(segments, {**policy, "origin": origin}, "native_only")
                    for origin in ([0., 0.], [0., np.nan, 0.])]
        for geometry, changed_policy, mode in invalid:
            with self.subTest(mode=mode, policy=changed_policy), \
                    patch.object(intervention, "chain_support_mask") as support, \
                    patch.object(intervention.reader, "readout") as readout, \
                    self.assertRaises(ValueError):
                intervention.read_intervention(adapter, geometry, changed_policy, mode)
            support.assert_not_called()
            readout.assert_not_called()


if __name__ == "__main__":
    unittest.main()
