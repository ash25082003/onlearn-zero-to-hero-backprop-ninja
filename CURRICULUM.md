# Curriculum — Becoming a backprop ninja

Goal: the student backpropagates through the entire Module 3/4 network — cross-entropy,
linear layers, tanh, BatchNorm, the embedding lookup — **by hand**, without touching
`loss.backward()`. First atomized: twenty-six gradients, one tiny tensor at a time, each
checked against PyTorch's autograd. Then collapsed: cross-entropy and BatchNorm each
reduced on paper to a single expression. The finale: `python train.py` first proves their
gradients against autograd parameter-by-parameter, then trains the network on their
gradients alone — autograd unplugged — to a val loss of about 2.2, with names to show
for it.

The forward pass is provided (`network.py`) — they built it across Modules 3 and 4; this
module is purely about the backward direction. `backprop.py`'s `manual_backward` grows
across Milestones 1-5; every gradient it returns is compared against `.grad`.

Reveal these milestones **one at a time**. Do not show the whole list to the student.

## Milestone 1 — Through the log and the pluck
`loss = -logprobs[range(n), Yb].mean()`: only n entries of logprobs touch the loss, each
contributing -1/n — so dlogprobs is a sparse scatter into zeros. Then `logprobs =
probs.log()`, and d(log x)/dx = 1/x gives dprobs.
*Concept:* a gradient has the shape of its tensor; the chain rule is local × upstream —
the two facts the next twenty-four gradients repeat.

## Milestone 2 — The softmax underbelly
From probs back to logits, through the hand-rolled softmax: the reciprocal, the row-sum,
the exp, the max-subtraction. Two rules do everything: a tensor **broadcast** forward is
**summed** backward (keepdim!), and a tensor **used twice** forward gets `+=` backward
(counts feeds both probs and counts_sum). The max routes gradient only through the argmax
winners — and dlogit_maxes comes out ~zero, because shifting logits doesn't change a
softmax.
*Concept:* broadcasting and re-use ARE the hard parts of backprop; everything else is
one-line calculus.

## Milestone 3 — Linear layer 2 + tanh
`logits = h @ W2 + b2`, backwards. No memorizing: shape-match. dh must be (n, 64) and the
only way to build it from dlogits (n, 27) is `dlogits @ W2.T`; dW2 likewise `h.T @
dlogits`; db2 sums over the batch. Then tanh's beautiful local derivative: 1 - h².
*Concept:* the matmul backward rules — the same three lines power every linear layer in
every network they'll ever train.

## Milestone 4 — BatchNorm, gradient by gradient
Nine one-liners walking the spelled-out BatchNorm backwards: gain and bias, the raw
normalize, the rsqrt with its eps, Bessel's 1/(n-1), the squared deviations, and the two
accumulations (bndiff and hprebn each appear twice forward). db-anything that was summed
over the batch forward gets spread back over the batch backward.
*Concept:* even the scariest layer is just the same two rules applied nine times — and
the batch coupling from Module 4 is now visible *in the gradient itself*.

## Milestone 5 — Layer 1 + the embedding scatter
The layer-1 matmul (same shape-matching), the view whose backward is just the view back,
and the embedding lookup whose backward is a **scatter-add**: every (k, j) pulled row
Xb[k, j] out of C, so its gradient flows back into that row — one row hit many times.
Bonus sighting: db1 is ~zero, Module 4's "BatchNorm eats the bias" as a gradient fact.
*Concept:* indexing backward = routing. The same scatter is how every embedding table in
every language model learns.

## Milestone 6 — Cross-entropy, collapsed
Milestones 1-2 took seven tensors to reach dlogits. Differentiate the loss on paper and
it collapses: softmax(logits), minus one at the correct label, divided by n. Implement
`dlogits_fast` and match autograd to ~1e-9.
*Concept:* the pull-up/push-down structure of classification — every row of dlogits sums
to zero, the label entry is negative, and the whole thing is one line. This is why fused
cross-entropy layers exist.

## Milestone 7 — BatchNorm, collapsed
Same game, harder algebra: derive dhprebn from dhpreact on paper (the lecture walks the
derivation) and implement `dhprebn_fast` — one expression, three grouped terms scaled by
bngain·bnvar_inv/n, Bessel's n/(n-1) and all.
*Concept:* the columns of dhprebn sum to zero — the gradient literally cannot ask a
normalized batch to shift — and doing calculus on paper *before* writing code is how the
efficient kernels inside PyTorch got written.

## Milestone 8 — Train with your own gradients
The Module 3/4 training loop with autograd unplugged: compact forward, their fast
backward pieces, `zip(params, grads)` for the update, the whole loop inside
`torch.no_grad()`. No `loss.backward()` anywhere in the file.
*Concept:* there is no magic left. The thing that trains GPTs is the thing they just did
by hand.

Each milestone has tests in `tests/`. A milestone is **done when its tests pass** — every
gradient checked against PyTorch's own, exactly like the lecture's `cmp` table.

When all tests pass, run `python train.py` for the payoff: an exam table proving all
seven parameter gradients against autograd, then 16,000 training steps on their gradients
alone — val loss about 2.2, names sampled at the end. Then `explore.ipynb`: the dlogits
"pull up / push down" picture, the zero-sum structure in the BatchNorm gradient, db1
flatlining, and an atomized-vs-collapsed speed race. Next lecture: makemore Part 5,
building a WaveNet.
