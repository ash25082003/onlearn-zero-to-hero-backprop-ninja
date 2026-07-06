"""Milestone 7: BatchNorm collapsed - dhprebn_fast."""
import unittest

import torch

from backprop import dhprebn_fast
from network import forward_verbose, init_params
from tests.support import state


class TestDhprebnFast(unittest.TestCase):

    def test_matches_autograd(self):
        st = state()
        d = dhprebn_fast(st["inter"]["hpreact"].grad,
                         st["params"][5].detach(),
                         st["inter"]["bnvar_inv"].detach(),
                         st["inter"]["bnraw"].detach())
        expected = st["inter"]["hprebn"].grad
        maxdiff = (d - expected).abs().max().item()
        self.assertTrue(torch.allclose(d, expected),
                        f"dhprebn_fast doesn't match autograd (maxdiff "
                        f"{maxdiff:.3e}) - re-derive on paper; watch the "
                        "Bessel n/(n-1) on the variance path")

    def test_columns_sum_to_zero(self):
        st = state()
        d = dhprebn_fast(st["inter"]["hpreact"].grad,
                         st["params"][5].detach(),
                         st["inter"]["bnvar_inv"].detach(),
                         st["inter"]["bnraw"].detach())
        self.assertTrue(torch.allclose(d.sum(0), torch.zeros(d.shape[1]),
                                       atol=1e-6),
                        "each column of dhprebn sums to ~zero: shifting a "
                        "whole column of hprebn doesn't change a normalized "
                        "batch, so the loss can't care")

    def test_works_for_other_batch_sizes(self):
        params = init_params(generator=torch.Generator().manual_seed(5))
        gd = torch.Generator().manual_seed(6)
        Xb = torch.randint(0, 27, (16, 3), generator=gd)
        Yb = torch.randint(0, 27, (16,), generator=gd)
        loss, inter = forward_verbose(Xb, Yb, params)
        loss.backward()
        d = dhprebn_fast(inter["hpreact"].grad, params[5].detach(),
                         inter["bnvar_inv"].detach(), inter["bnraw"].detach())
        self.assertTrue(torch.allclose(d, inter["hprebn"].grad),
                        "n must come from dhpreact.shape[0], not a "
                        "hard-coded 32")


if __name__ == "__main__":
    unittest.main()
