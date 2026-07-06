"""Milestone 4: BatchNorm, gradient by gradient - nine tensors."""
import unittest

from tests.support import check_grad


class TestBatchNormBackward(unittest.TestCase):

    def test_dbngain(self):
        check_grad(self, "dbngain")

    def test_dbnbias(self):
        check_grad(self, "dbnbias")

    def test_dbnraw(self):
        check_grad(self, "dbnraw")

    def test_dbnvar_inv(self):
        check_grad(self, "dbnvar_inv")

    def test_dbnvar(self):
        check_grad(self, "dbnvar")

    def test_dbndiff2(self):
        check_grad(self, "dbndiff2")

    def test_dbndiff(self):
        check_grad(self, "dbndiff")

    def test_dbnmeani(self):
        check_grad(self, "dbnmeani")

    def test_dhprebn(self):
        check_grad(self, "dhprebn")


if __name__ == "__main__":
    unittest.main()
