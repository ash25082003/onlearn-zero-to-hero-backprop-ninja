"""Milestone 1: through the log and the pluck - dlogprobs, dprobs."""
import unittest

import torch

from tests.support import check_grad, state


class TestLossBackward(unittest.TestCase):

    def test_dlogprobs(self):
        check_grad(self, "dlogprobs")

    def test_dlogprobs_structure(self):
        st = state()
        self.assertIn("dlogprobs", st["grads"],
                      "manual_backward hasn't stored grads['dlogprobs'] yet")
        d = st["grads"]["dlogprobs"]
        n = st["Xb"].shape[0]
        picked = d[range(n), st["Yb"]]
        self.assertTrue(torch.allclose(picked, torch.full((n,), -1.0 / n)),
                        "each plucked position contributes -1/n (the mean "
                        "spreads the -1 across n examples)")
        self.assertAlmostEqual(
            (d != 0).float().sum().item(), float(n), places=1,
            msg="only the n plucked entries touch the loss - everything "
                "else in dlogprobs stays zero")

    def test_dprobs(self):
        check_grad(self, "dprobs")


if __name__ == "__main__":
    unittest.main()
