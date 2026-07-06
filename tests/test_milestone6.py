"""Milestone 6: cross-entropy collapsed - dlogits_fast."""
import unittest

import torch

from backprop import dlogits_fast
from network import forward_verbose, init_params
from tests.support import state


class TestDlogitsFast(unittest.TestCase):

    def test_matches_autograd(self):
        st = state()
        d = dlogits_fast(st["inter"]["logits"].detach().clone(), st["Yb"])
        expected = st["inter"]["logits"].grad
        maxdiff = (d - expected).abs().max().item()
        self.assertTrue(torch.allclose(d, expected),
                        f"dlogits_fast doesn't match autograd (maxdiff "
                        f"{maxdiff:.3e}) - the answer is softmax minus a "
                        "one-hot at the label, all divided by n")

    def test_rows_sum_to_zero(self):
        st = state()
        d = dlogits_fast(st["inter"]["logits"].detach().clone(), st["Yb"])
        self.assertTrue(torch.allclose(d.sum(1), torch.zeros(d.shape[0]),
                                       atol=1e-6),
                        "every row of dlogits sums to zero: the pull-up at "
                        "the label exactly balances the push-down everywhere "
                        "else")

    def test_label_entries_negative(self):
        st = state()
        n = st["Xb"].shape[0]
        d = dlogits_fast(st["inter"]["logits"].detach().clone(), st["Yb"])
        self.assertTrue((d[range(n), st["Yb"]] < 0).all(),
                        "the entry at each correct label must be negative - "
                        "the gradient pulls the right answer UP")

    def test_works_for_other_batch_sizes(self):
        params = init_params(generator=torch.Generator().manual_seed(3))
        gd = torch.Generator().manual_seed(4)
        Xb = torch.randint(0, 27, (16, 3), generator=gd)
        Yb = torch.randint(0, 27, (16,), generator=gd)
        loss, inter = forward_verbose(Xb, Yb, params)
        loss.backward()
        d = dlogits_fast(inter["logits"].detach().clone(), Yb)
        self.assertTrue(torch.allclose(d, inter["logits"].grad),
                        "n must come from the tensors, not a hard-coded 32")


if __name__ == "__main__":
    unittest.main()
