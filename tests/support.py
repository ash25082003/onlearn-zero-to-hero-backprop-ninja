"""Shared test machinery: one forward pass, one autograd backward, one call
to the learner's manual_backward - then every milestone checks its own keys
against PyTorch's answers."""
import torch

from backprop import manual_backward
from network import forward_verbose, init_params

_cache = None

PARAM_NAMES = ["C", "W1", "b1", "W2", "b2", "bngain", "bnbias"]


def state():
    global _cache
    if _cache is None:
        g = torch.Generator().manual_seed(2147483647)
        params = init_params(generator=g)
        gd = torch.Generator().manual_seed(7)
        Xb = torch.randint(0, 27, (32, 3), generator=gd)
        Yb = torch.randint(0, 27, (32,), generator=gd)
        loss, inter = forward_verbose(Xb, Yb, params)
        for p in params:
            p.grad = None
        loss.backward()
        grads = manual_backward(inter, params, Xb, Yb)
        if not isinstance(grads, dict):
            raise AssertionError(
                "manual_backward must return the dict of gradients (grads)")
        _cache = {"params": params, "Xb": Xb, "Yb": Yb,
                  "inter": inter, "grads": grads}
    return _cache


def target_for(key):
    """The tensor whose .grad holds PyTorch's answer for grads[key]."""
    st = state()
    name = key[1:]  # 'dlogprobs' -> 'logprobs'
    if name in PARAM_NAMES:
        return st["params"][PARAM_NAMES.index(name)]
    return st["inter"][name]


def check_grad(tc, key):
    """Assert the learner's grads[key] matches autograd, lecture-style."""
    st = state()
    tc.assertIn(key, st["grads"],
                f"manual_backward hasn't stored grads['{key}'] yet - "
                "compute it and add it to the dict")
    dt = st["grads"][key]
    t = target_for(key)
    tc.assertEqual(
        tuple(dt.shape), tuple(t.grad.shape),
        f"grads['{key}'] has shape {tuple(dt.shape)}, but the tensor it "
        f"belongs to has shape {tuple(t.grad.shape)} - a gradient always "
        "matches the shape of its tensor")
    maxdiff = (dt - t.grad).abs().max().item()
    tc.assertTrue(
        torch.allclose(dt, t.grad),
        f"grads['{key}'] doesn't match PyTorch's gradient "
        f"(maxdiff {maxdiff:.3e}) - compare your line against the forward "
        f"step that produced '{key[1:]}'")
