"""Milestone 3: linear layer 2 + tanh - dh, dW2, db2, dhpreact."""
import unittest

from tests.support import check_grad


class TestLayer2Backward(unittest.TestCase):

    def test_dh(self):
        check_grad(self, "dh")

    def test_dW2(self):
        check_grad(self, "dW2")

    def test_db2(self):
        check_grad(self, "db2")

    def test_dhpreact(self):
        check_grad(self, "dhpreact")


if __name__ == "__main__":
    unittest.main()
