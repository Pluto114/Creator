"""Six finite-geometry mechanisms; no evaluation data, models or GT."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/src'))
from creator_eval import quantized_finite_support as q  # noqa: E402


def context(nviews=5, chains=1):
    views, members = [], []
    for i in range(nviews):
        views.append(dict(view_id=f'view_{i}', K_index=np.eye(3),
            world_to_camera_cv=np.c_[np.eye(3), np.zeros(3)],
            left=np.full((6, chains), np.nan), right=np.full((6, chains), np.nan), size_wh=[20, 6]))
        values=np.zeros((6, chains, chains), bool)
        for c in range(chains):
            values[:, c, c] = True
        members.append(values)
    return dict(views=views,row_members=members,
        association=dict(fallback_to_raw_union=False,assignments=[[[c] for _ in range(nviews)] for c in range(chains)]))


def band(ctx, view, row, *, left=8., right=10., chain=0):
    ctx['views'][view]['left'][row,chain]=left
    ctx['views'][view]['right'][row,chain]=right


def parent():
    return np.asarray([[[5.,1.,1.],[5.,3.,1.]]])


class QuantizedFiniteSupportTests(unittest.TestCase):
    def test_unknown_rows_and_outer_quantized_cells_preserve_original_endpoints(self):
        ctx=context()
        original=parent()
        for i in range(5):
            band(ctx,i,2,left=4.,right=6.)
        result=q.contradicted_segments(original,ctx)
        np.testing.assert_array_equal(result['segments'],original)
        self.assertEqual(result['segment_audit'][0]['kept_intervals'],[[0.,1.]])

    def test_three_conflicting_views_remove_half_pixel_cell_but_two_cannot(self):
        ctx=context()
        for i in range(2):
            band(ctx,i,2)
        np.testing.assert_array_equal(q.contradicted_segments(parent(),ctx)['segments'],parent())
        band(ctx,2,2)
        result=q.contradicted_segments(parent(),ctx)
        self.assertEqual(len(result['segments']),2)
        np.testing.assert_array_equal(result['segments'][0,0],parent()[0,0])
        np.testing.assert_array_equal(result['segments'][-1,-1],parent()[0,-1])
        self.assertAlmostEqual(result['segments'][0,1,1],1.5)
        self.assertAlmostEqual(result['segments'][1,0,1],2.5)
        proofs=result['segment_audit'][0]['rejection_evidence']
        self.assertTrue(all(len(chain['contradicting_view_ids'])==3 for proof in proofs for chain in proof))

    def test_universal_assignment_requirement_prevents_mixed_chain_rejection(self):
        ctx=context(chains=2)
        for i in range(5):
            band(ctx,i,2,chain=0)
            band(ctx,i,2,chain=1,left=4.,right=6.)
        np.testing.assert_array_equal(q.contradicted_segments(parent(),ctx)['segments'],parent())
        for i in range(3):
            band(ctx,i,2,chain=1)
        self.assertEqual(len(q.contradicted_segments(parent(),ctx)['segments']),2)

    def test_derived_threshold_and_field_of_view_unknown(self):
        ctx=context(nviews=4)
        for i in range(2):
            band(ctx,i,2)
        self.assertEqual(len(q.contradicted_segments(parent(),ctx)['segments']),2)
        for view in ctx['views']:
            view['size_wh']=[4,6]  # x=5 is out of image, not a contradiction.
        np.testing.assert_array_equal(q.contradicted_segments(parent(),ctx)['segments'],parent())

    def test_parent_gaps_and_existing_unknown_bridge_are_never_reconstructed(self):
        ctx=context()
        original=np.asarray([[[5.,0.,1.],[5.,1.,1.]],[[5.,3.,1.],[5.,4.,1.]]])
        result=q.contradicted_segments(original,ctx)
        np.testing.assert_array_equal(result['segments'],original)
        self.assertEqual([r['parent_segment_index'] for r in result['segment_audit']],[0,1])
        # The middle of a saved single parent can lack measurements without being deleted.
        for i in range(5):
            band(ctx,i,1,left=4.,right=6.)
            band(ctx,i,3,left=4.,right=6.)
        np.testing.assert_array_equal(q.contradicted_segments(parent(),ctx)['segments'],parent())

    def test_bad_binding_invalid_context_and_empty_assignment_raise(self):
        ctx=context()
        graph=dict(state='complete',segments=parent(),metadata={'original_bridge_policy':'bound_only'})
        binding=q.input_binding(graph,ctx,[])
        result=q.refine_graph(graph,binding=binding,context=ctx,native_segments=[])
        np.testing.assert_array_equal(result['segments'],parent())
        changed=copy.deepcopy(graph)
        changed['metadata']['original_bridge_policy']='changed'
        with self.assertRaises(ValueError):
            q.refine_graph(changed,binding=binding,context=ctx,native_segments=[])
        changed=copy.deepcopy(ctx)
        changed['association']['assignments']=[]
        with self.assertRaises(ValueError):
            q.contradicted_segments(parent(),changed)
        changed=copy.deepcopy(ctx)
        changed['views'][0]['left'][0,0]=float('inf')
        with self.assertRaises(ValueError):
            q.contradicted_segments(parent(),changed)
        changed=copy.deepcopy(ctx)
        del changed['views'][0]['size_wh']
        with self.assertRaises(ValueError):
            q.contradicted_segments(parent(),changed)


if __name__=='__main__':
    unittest.main()
