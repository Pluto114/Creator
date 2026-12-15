"""Normal ranking must not force a new axis or alter the chosen geometry."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval import seed_anchored_bracketed_axis as bracketed  # noqa: E402
from creator_eval import seed_axis_candidate_selection as method  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def candidate(excess=(0., 0.), extent=2., rmse=.01):
    segments = np.array([[[0., 0., 0.], [0., extent, 0.]]])
    readout = dict(graph=dict(model=dict(perpendicular_rmse=rmse)),
                   rgb_cell_clip=dict(segments=segments.copy()))
    bands = [dict(view_id=f"v{i}", row=10., left=0., right=1., excess_px=x, state="supported",
                  quantization_half_width_px=.5, quantization_source={}) for i, x in enumerate(excess)]
    return dict(state="complete", segments=segments, selected_readout=readout,
        axis_admission=dict(policy=admission.POLICY, accepted=True, status="admitted",
            parent_segments_sha256=canonical_hash(segments), parent_selected_actual_readout=copy.deepcopy(readout),
            band_audit=bands))


def pair(old=None, new=None):
    old = candidate() if old is None else old
    new = candidate() if new is None else new
    new["seed_axis"] = dict(parent_graph_sha256=canonical_hash(old), seed_axis_fit_calls=1, status="refit_admitted")
    new["seed_axis_bracketed"] = dict(policy=bracketed.POLICY)
    return old, new


class SeedAxisSelectionContracts(unittest.TestCase):
    def test_image_consistency_outranks_more_length_and_smaller_fit_residual(self):
        old, new = pair(candidate(excess=(.2, .1), extent=10., rmse=.001), candidate(extent=1., rmse=.1))
        chosen = method.select_graph(old, new)
        self.assertEqual(chosen["seed_axis_selection"]["selected_candidate"], "seed")
        np.testing.assert_array_equal(chosen["segments"], new["segments"])

    def test_tied_worst_mark_uses_all_mark_excess_then_supported_length(self):
        old, new = pair(candidate(excess=(.2, .2), extent=10.), candidate(excess=(.2, 0.), extent=1.))
        self.assertEqual(method.select_graph(old, new)["seed_axis_selection"]["selected_candidate"], "seed")
        old, new = pair(candidate(extent=2.), candidate(extent=1., rmse=0.))
        self.assertEqual(method.select_graph(old, new)["seed_axis_selection"]["selected_candidate"], "original")

    def test_prebridge_support_controls_ranking_not_postbridge_length_or_metrics(self):
        original = candidate(extent=2.)
        new = candidate(extent=1.)
        new["segments"] = np.array([[[0., 0., 0.], [0., 100., 0.]]])
        new["axis_admission"]["parent_segments_sha256"] = canonical_hash(new["segments"])
        new["physical"] = dict(recovery_fraction=1., precision_fraction=1.)
        old, new = pair(original, new)
        selected = method.select_graph(old, new)
        self.assertEqual(selected["seed_axis_selection"]["selected_candidate"], "original")

    def test_exact_tie_preserves_original_and_does_not_mutate_either_candidate(self):
        old, new = pair()
        before = canonical_hash([old, new])
        result = method.select_graph(old, new)
        self.assertEqual(result["seed_axis_selection"]["selected_candidate"], "original")
        self.assertEqual(canonical_hash([old, new]), before)
        result.pop("seed_axis_selection")
        self.assertEqual(canonical_hash(result), canonical_hash(old))

    def test_unavailable_seed_and_noneligible_rows_keep_original_exactly(self):
        for status, count in (("empty_refit", 1), ("refit_abstained", 1), ("full_stroke_passthrough", 0)):
            old, new = pair()
            new["seed_axis"].update(status=status, seed_axis_fit_calls=count)
            new["segments"] = []
            result = method.select_graph(old, new)
            result.pop("seed_axis_selection")
            self.assertEqual(canonical_hash(result), canonical_hash(old))

    def test_mixed_parent_bands_and_unbound_outputs_are_rejected(self):
        for problem in ("source", "bands", "geometry", "readout"):
            old, new = pair()
            if problem == "source":
                new["seed_axis"]["parent_graph_sha256"] = "wrong"
            elif problem == "bands":
                new["axis_admission"]["band_audit"][0]["row"] = 11.
            elif problem == "geometry":
                new["segments"][0, 1, 1] = 3.
            else:
                new["selected_readout"]["graph"]["model"]["perpendicular_rmse"] = .5
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                method.select_graph(old, new)


if __name__ == "__main__":
    unittest.main()
