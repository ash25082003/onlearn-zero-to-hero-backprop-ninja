"""Milestone 2: the softmax underbelly - from probs back to logits."""
import unittest

import torch

from tests.support import check_grad, state


class TestSoftmaxBackward(unittest.TestCase):

    def test_dcounts_sum_inv(self):
        check_grad(self, "dcounts_sum_inv")

    def test_dcounts_sum(self):
        check_grad(self, "dcounts_sum")

    def test_dcounts(self):
        check_grad(self, "dcounts")

    def test_dnorm_logits(self):
        check_grad(self, "dnorm_logits")

    def test_dlogit_maxes(self):
        check_grad(self, "dlogit_maxes")

    def test_dlogit_maxes_is_tiny(self):
        st = state()
        self.assertIn("dlogit_maxes", st["grads"],
                      "manual_backward hasn't stored grads['dlogit_maxes'] yet")
        self.assertLess(st["grads"]["dlogit_maxes"].abs().max().item(), 1e-6,
                        "dlogit_maxes should be ~zero: subtracting the max "
                        "doesn't change the softmax, so the loss can't care "
                        "about it")

    def test_dlogits(self):
        check_grad(self, "dlogits")


if __name__ == "__main__":
    unittest.main()
