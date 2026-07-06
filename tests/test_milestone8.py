"""Milestone 8: train with your own gradients - train_manual."""
import unittest

import torch

from data import build_dataset, build_vocab, load_words, split_dataset
from network import init_params
from train import train_manual

Xtr = Ytr = None


def setUpModule():
    global Xtr, Ytr
    words = load_words()
    stoi, itos = build_vocab(words)
    g = torch.Generator().manual_seed(42)
    tr_words, dev_words, te_words = split_dataset(words, generator=g)
    Xtr, Ytr = build_dataset(tr_words, stoi)


class TestTrainManual(unittest.TestCase):

    def test_loss_falls_without_autograd(self):
        params = init_params(n_hidden=200,
                             generator=torch.Generator().manual_seed(2147483647))
        C_before = params[0].detach().clone()
        # autograd is OFF for this whole call: your loop must not need it
        with torch.no_grad():
            losses = train_manual(Xtr, Ytr, params, steps=300, lr=0.1,
                                  generator=torch.Generator().manual_seed(2147483647))
        self.assertEqual(len(losses), 300, "one loss per step")
        self.assertIsInstance(losses[0], float)
        first = sum(losses[:20]) / 20
        last = sum(losses[-20:]) / 20
        self.assertLess(last, first * 0.85,
                        f"loss went {first:.3f} -> {last:.3f} over 300 "
                        "steps; trained on your gradients it should fall "
                        "fast - check the update signs and the zip order "
                        "[dC, dW1, db1, dW2, db2, dbngain, dbnbias]")
        self.assertLess(last, 2.9,
                        f"after 300 steps the batch loss should be under "
                        f"2.9 (got {last:.3f})")
        self.assertFalse(torch.equal(params[0], C_before),
                         "C must move - is dC in your update?")

    def test_arguments_are_respected(self):
        params = init_params(generator=torch.Generator().manual_seed(9))
        with torch.no_grad():
            losses = train_manual(Xtr, Ytr, params, steps=3, batch_size=4,
                                  generator=torch.Generator().manual_seed(9))
        self.assertEqual(len(losses), 3,
                         "steps must control the loop - no hard-coded counts")


if __name__ == "__main__":
    unittest.main()
