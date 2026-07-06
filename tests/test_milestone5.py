"""Milestone 5: layer 1 + the embedding scatter - dembcat, dW1, db1, demb, dC."""
import unittest

from tests.support import check_grad, state


class TestLayer1Backward(unittest.TestCase):

    def test_dembcat(self):
        check_grad(self, "dembcat")

    def test_dW1(self):
        check_grad(self, "dW1")

    def test_db1(self):
        check_grad(self, "db1")

    def test_db1_is_tiny(self):
        st = state()
        self.assertIn("db1", st["grads"],
                      "manual_backward hasn't stored grads['db1'] yet")
        self.assertLess(st["grads"]["db1"].abs().max().item(), 1e-6,
                        "db1 should be ~zero - Module 4's lesson in gradient "
                        "form: BatchNorm's centering erases any bias that "
                        "feeds it")

    def test_demb(self):
        check_grad(self, "demb")

    def test_dC(self):
        check_grad(self, "dC")


if __name__ == "__main__":
    unittest.main()
