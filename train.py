"""
train.py - training without loss.backward(), and the payoff.

You write `train_manual` (Milestone 8): the same training loop you've built
twice before, except the gradients come from YOU. The block at the bottom is
the reward: it first proves your gradients against PyTorch's autograd, then
trains the network using yours alone. Run it with:  python train.py
"""
import torch
import torch.nn.functional as F

from data import load_words, build_vocab, build_dataset, split_dataset
from network import init_params, forward_verbose, cmp, calibrate_bn, evaluate_full, sample_name
from backprop import manual_backward, dlogits_fast, dhprebn_fast


def train_manual(X, Y, params, steps=200, lr=0.1, batch_size=32, generator=None):
    # TODO (Milestone 8): the Module 3/4 training loop with the autograd
    # engine unplugged. Wrap the WHOLE loop in `with torch.no_grad():` -
    # you are the graph now, and building one would only waste time.
    # Each step:
    #   1. minibatch: ix = torch.randint(0, X.shape[0], (batch_size,),
    #      generator=generator); Xb, Yb = X[ix], Y[ix]
    #   2. forward, compactly (this is your Module 4 code):
    #      emb -> embcat -> hprebn = embcat @ W1 + b1
    #      bnmean = hprebn.mean(0, keepdim=True)
    #      bnvar = hprebn.var(0, keepdim=True, unbiased=True)
    #      bnvar_inv = (bnvar + 1e-5)**-0.5
    #      bnraw = (hprebn - bnmean) * bnvar_inv
    #      hpreact = bngain * bnraw + bnbias
    #      h = tanh -> logits = h @ W2 + b2 -> loss = F.cross_entropy
    #   3. backward, by hand: dlogits_fast for the loss, your Milestone 3
    #      matmul/tanh rules for layer 2, dhprebn_fast for the batchnorm
    #      (dbngain and dbnbias are one-liners from Milestone 4), your
    #      Milestone 5 rules for layer 1 and the embedding scatter.
    #   4. update: for p, g in zip(params, [dC, dW1, db1, dW2, db2,
    #      dbngain, dbnbias]): p.data += -lr * g
    #   5. record loss.item()
    # Return the list of losses.
    raise NotImplementedError("Milestone 8: train_manual")


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # The payoff. Finish all 8 milestones, then run:  python train.py
    # Takes a few minutes on a laptop CPU.
    # ------------------------------------------------------------------
    words = load_words()
    stoi, itos = build_vocab(words)

    g = torch.Generator().manual_seed(42)
    train_words, dev_words, test_words = split_dataset(words, generator=g)
    Xtr, Ytr = build_dataset(train_words, stoi)
    Xdv, Ydv = build_dataset(dev_words, stoi)

    # Act 1: prove your gradients against autograd, one last time.
    params = init_params(n_hidden=200, generator=torch.Generator().manual_seed(2147483647))
    n_params = sum(p.nelement() for p in params)
    print(f"the exam ({n_params:,} parameters): your gradients vs loss.backward()")
    gb = torch.Generator().manual_seed(2147483647)
    ix = torch.randint(0, Xtr.shape[0], (32,), generator=gb)
    loss, inter = forward_verbose(Xtr[ix], Ytr[ix], params)
    for p in params:
        p.grad = None
    loss.backward()
    grads = manual_backward(inter, params, Xtr[ix], Ytr[ix])
    for name, dt, t in [("C", grads["dC"], params[0]), ("W1", grads["dW1"], params[1]),
                        ("b1", grads["db1"], params[2]), ("W2", grads["dW2"], params[3]),
                        ("b2", grads["db2"], params[4]), ("bngain", grads["dbngain"], params[5]),
                        ("bnbias", grads["dbnbias"], params[6])]:
        cmp(name, dt, t)

    # Act 2: unplug autograd and train on your gradients alone.
    print()
    print("now training 16,000 steps with loss.backward() unplugged...")
    params = init_params(n_hidden=200, generator=torch.Generator().manual_seed(2147483647))
    g = torch.Generator().manual_seed(2147483647)
    losses1 = train_manual(Xtr, Ytr, params, steps=12000, lr=0.1, generator=g)
    print(f"  after 12,000 steps (lr 0.1):  batch loss ~{sum(losses1[-200:]) / 200:.4f}")
    losses2 = train_manual(Xtr, Ytr, params, steps=4000, lr=0.01, generator=g)
    print(f"  after  4,000 more (lr 0.01):  batch loss ~{sum(losses2[-200:]) / 200:.4f}")

    bnmean, bnvar = calibrate_bn(Xtr, params)
    train_loss = evaluate_full(Xtr, Ytr, params, bnmean, bnvar)
    val_loss = evaluate_full(Xdv, Ydv, params, bnmean, bnvar)
    print()
    print(f"  train loss: {train_loss:.4f}")
    print(f"  val loss:   {val_loss:.4f}")
    print("  every gradient in that run was computed by you, not PyTorch.")

    print()
    print("20 names from a network that trained on your gradients:")
    gs = torch.Generator().manual_seed(2147483647 + 10)
    for _ in range(20):
        print("  " + sample_name(params, itos, bnmean, bnvar, generator=gs))
