# Module 0 — Prerequisites (taught inline)

Before the gradients start flowing, the learner needs a few things checked. Run a quick
**diagnostic** at the very first session, then teach only the warm-ups they actually need.
A confident learner can skip straight to Milestone 1.

## Step 0 — Is PyTorch installed?

Run `python check.py`. If it complains about torch, walk them through `SETUP.md`
(`pip install torch`, CPU is fine) before anything else. This is the only required install.
(`explore.ipynb` also wants `jupyter` and `matplotlib` — optional, best from Milestone 6 on.)

## The diagnostic (ask conversationally, don't make it feel like a test)

Find out, in a friendly back-and-forth:

1. **Did they do Modules 3 and 4?** This module backprops through THAT network — the MLP
   with BatchNorm. `network.py` is their own forward pass handed back to them. If they
   haven't done those, strongly suggest starting there; without them, every variable here
   is a stranger.
2. **Chain-rule recall** — Module 1 (micrograd) built backprop node by node. Can they say
   what a node does in the backward pass? (Local derivative times the upstream gradient,
   and a node used twice ADDS its two contributions — micrograd's `+=`. Both facts return
   here at tensor scale.)
3. **Shape fluency** — given A (32, 64) @ B (64, 27) = C (32, 27) and an upstream dC of
   shape (32, 27), what SHAPE must dA have? (Same as A. No formula needed yet — just the
   conviction that gradients match their tensors' shapes.)
4. **Broadcast awareness** — when b (27,) was added to every row forward, what must
   happen to its gradient backward? (Summed over the rows. This is the single most
   common bug in the module.)

Based on their answers, route them:
- Solid on all → go straight to Milestone 1.
- Shaky on one → do just that warm-up, then continue.
- New to this → warm-ups first, and set expectations warmly (the milestones are many
  small wins — twenty-six gradients, each one line, each checked the moment it's written).

## Warm-up A — The network in three minutes (only if needed)
Goal: reattach names to the pipeline. Three characters -> embedding lookup (C) -> flatten
-> linear (W1, b1) -> BatchNorm (spelled out: mean, diff, var with Bessel's n-1, rsqrt,
scale-and-shift) -> tanh -> linear (W2, b2) -> softmax written by hand -> mean NLL. That's
`network.py`'s forward_verbose, one tiny step per line — have them read it top to bottom
and narrate the shapes. Whiteboard-style; every line is code they've written before.

## Warm-up B — Micrograd, one size up (only if needed)
Goal: transplant Module 1's mental model to tensors. In micrograd every Value had
`out.grad -> local derivative -> parent.grad +=`. Tensors change nothing conceptually;
they only add two bookkeeping rules: what was BROADCAST forward is SUMMED backward, and
`.view` backward is just `.view` back. One worked example on paper: c = a * b with a
(3, 1) broadcast against b (3, 4) — write dc, then da (a sum!) and db.

## Warm-up C — Shape-matching a matmul (only if needed)
Goal: derive, don't memorize, the three matmul gradients. C = A @ B, upstream dC. dA must
have A's shape — the only product that builds (n, in) from dC (n, out) and B (in, out) is
dC @ B.T. Same move for dB = A.T @ dC. Bias: summed over the batch. Do it once on paper
with tiny shapes; this move repeats four times in the module.

When the needed warm-ups are done (or skipped), continue into the main CURRICULUM.md.
