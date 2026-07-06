#!/usr/bin/env python3
"""
check.py - your progress scoreboard for becoming a backprop ninja.

Run it any time from the project root:

    python check.py

It runs your milestones in order and stops at the first one that isn't finished,
so you only ever see what you're working on now - not a wall of red for
milestones you haven't reached yet. Completed milestones stay green; everything
ahead shows as locked until you get there.

The only dependency is PyTorch (see SETUP.md); the tests themselves run on
Python's built-in test tools.
"""
import sys
import unittest
import warnings

# torch prints a harmless warning if numpy isn't installed - not our problem here
warnings.filterwarnings("ignore", message=".*NumPy.*")

try:
    import torch  # noqa: F401
except ImportError:
    print()
    print("  PyTorch isn't installed (or your virtual environment isn't active).")
    print("  This project needs it - it's the one thing to install:")
    print()
    print("      pip install torch")
    print()
    print("  See SETUP.md for the full setup, then run `python check.py` again.")
    print()
    sys.exit(1)

# Ordered milestones: number, title, test module, and a warm hint shown only
# when this is the milestone you're currently on.
MILESTONES = [
    (1, "Through the log and the pluck", "tests.test_milestone1",
     "Only the n plucked entries touch the loss: dlogprobs = zeros_like, "
     "then [range(n), Yb] = -1/n. Then d(log x) = 1/x: dprobs = "
     "(1.0 / probs) * dlogprobs. Store both in the grads dict."),
    (2, "The softmax underbelly", "tests.test_milestone2",
     "Two rules do everything: BROADCAST forward = SUM backward (keepdim!), "
     "and a tensor used TWICE gets += . counts feeds both probs and "
     "counts_sum; d(x**-1) = -x**-2; exp's derivative is itself; the max "
     "routes its gradient through F.one_hot(logits.max(1).indices, 27)."),
    (3, "Linear layer 2 + tanh", "tests.test_milestone3",
     "Shape-match the matmuls - only one arrangement works: dh = dlogits @ "
     "W2.T, dW2 = h.T @ dlogits, db2 = dlogits.sum(0). Then tanh: "
     "dhpreact = (1.0 - h**2) * dh."),
    (4, "BatchNorm, gradient by gradient", "tests.test_milestone4",
     "Nine one-liners, same two rules. bnraw = bndiff * bnvar_inv is a "
     "product; the eps rides inside (bnvar + 1e-5)**-0.5; bndiff and "
     "hprebn each appear TWICE forward, so dbndiff and dhprebn both "
     "accumulate with += ."),
    (5, "Layer 1 + the embedding scatter", "tests.test_milestone5",
     "dembcat = dhprebn @ W1.T, dW1 = embcat.T @ dhprebn, db1 = "
     "dhprebn.sum(0). demb = dembcat.view(emb.shape). dC: start from "
     "zeros_like(C) and for every (k, j): dC[Xb[k, j]] += demb[k, j]."),
    (6, "Cross-entropy, collapsed", "tests.test_milestone6",
     "Differentiate the loss w.r.t. one logit on paper and simplify: "
     "softmax minus a one-hot at the label, all over n. In code: "
     "F.softmax(logits, 1), subtract 1 at [range(n), Yb], divide by n."),
    (7, "BatchNorm, collapsed", "tests.test_milestone7",
     "Derive on paper like the lecture. The answer is bngain*bnvar_inv/n "
     "times three grouped terms: n*dhpreact, minus dhpreact.sum(0), minus "
     "n/(n-1) * bnraw * (dhpreact*bnraw).sum(0)."),
    (8, "Train with your own gradients", "tests.test_milestone8",
     "The Module 3/4 loop with autograd unplugged: compact forward, your "
     "fast backward pieces, then zip(params, grads) for the update - all "
     "inside `with torch.no_grad():`. No loss.backward() anywhere."),
]

GLYPH = {"done": "✅", "current": "▶ ", "locked": "\U0001f512"}  # ✅ ▶ 🔒


def run_module(module_name):
    """Run one milestone's tests. Returns (passed, total, first_problem_detail)."""
    loader = unittest.TestLoader()
    try:
        suite = loader.loadTestsFromName(module_name)
    except Exception as exc:  # tests couldn't even import (e.g. broken mlp.py)
        return 0, 1, f"could not load tests ({exc})"
    result = unittest.TestResult()
    suite.run(result)
    total = result.testsRun
    problems = result.failures + result.errors
    passed = total - len(problems)
    detail = None
    if problems:
        lines = problems[0][1].strip().splitlines()
        detail = lines[-1] if lines else "a check failed"
    return passed, total, detail


def main():
    statuses = []  # each: (num, title, state, passed, total, hint, detail)
    blocked = False
    for num, title, module, hint in MILESTONES:
        if blocked:
            statuses.append((num, title, "locked", 0, 0, hint, None))
            continue
        passed, total, detail = run_module(module)
        if total > 0 and passed == total:
            statuses.append((num, title, "done", passed, total, hint, None))
        else:
            statuses.append((num, title, "current", passed, total, hint, detail))
            blocked = True

    done_count = sum(1 for s in statuses if s[2] == "done")
    total_count = len(statuses)

    print()
    print("=" * 62)
    print("  Becoming a backprop ninja - your progress")
    print("=" * 62)
    for num, title, state, passed, total, hint, detail in statuses:
        line = f"  {GLYPH[state]}  Milestone {num}  {title}"
        if state == "current":
            extra = f"{passed} of {total} checks passing" if total else "in progress"
            line += f"   <- you are here ({extra})"
        print(line)
    print("-" * 62)

    if not blocked:
        print(f"  \U0001f389  All {total_count} milestones complete. You are a backprop ninja.")
        print("      Run `python train.py` for the payoff: the network trains")
        print("      on YOUR gradients alone - then open explore.ipynb.")
        print("=" * 62)
        print()
        return 0

    current = next(s for s in statuses if s[2] == "current")
    print(f"  {done_count} of {total_count} milestones complete.")
    print()
    print(f"  ▶  Milestone {current[0]} - {current[1]}: what to do next")
    print(f"     {current[5]}")
    if current[6]:
        print(f"     Failing check: {current[6]}")
    print("=" * 62)
    print()
    return 1


if __name__ == "__main__":
    sys.exit(main())
