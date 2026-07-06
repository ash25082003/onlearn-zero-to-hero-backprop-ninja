"""
backprop.py - you are the autograd now.

This is YOUR file. `network.py` runs the forward pass and hands you every
intermediate tensor by name; your job is to walk the chain BACKWARDS and
produce every gradient yourself - exactly what loss.backward() does behind
the curtain, and the last time it gets to be a black box.

`manual_backward` grows across Milestones 1-5, one chunk of the chain at a
time. The two functions at the bottom (Milestones 6-7) collapse whole chunks
into single expressions. Every gradient you produce is checked bit-for-bit
against PyTorch's own answer.

Check your progress any time with:  python check.py
"""
import torch
import torch.nn.functional as F


def manual_backward(inter, params, Xb, Yb):
    """Backprop through the whole network by hand.

    `inter` is the dict of intermediates from network.forward_verbose;
    `params` is [C, W1, b1, W2, b2, bngain, bnbias]. Return a dict mapping
    'd<name>' -> gradient tensor for every variable you've reached. Each
    milestone appends its chunk; the tests check exactly the keys that
    milestone owns, so partial progress is fine.

    Two rules do almost all the work here:
      * a tensor that was BROADCAST forward gets SUMMED backward (keepdim!),
      * a tensor USED TWICE forward gets its gradients ADDED (+=) backward.
    When in doubt, shape-match: a gradient always has the shape of the
    tensor it belongs to.
    """
    n = Xb.shape[0]
    C, W1, b1, W2, b2, bngain, bnbias = params
    emb = inter["emb"]; embcat = inter["embcat"]; hprebn = inter["hprebn"]
    bnmeani = inter["bnmeani"]; bndiff = inter["bndiff"]; bndiff2 = inter["bndiff2"]
    bnvar = inter["bnvar"]; bnvar_inv = inter["bnvar_inv"]; bnraw = inter["bnraw"]
    hpreact = inter["hpreact"]; h = inter["h"]; logits = inter["logits"]
    logit_maxes = inter["logit_maxes"]; norm_logits = inter["norm_logits"]
    counts = inter["counts"]; counts_sum = inter["counts_sum"]
    counts_sum_inv = inter["counts_sum_inv"]; probs = inter["probs"]
    logprobs = inter["logprobs"]

    grads = {}

    # TODO (Milestone 1): start at the very end.
    #   loss = -logprobs[range(n), Yb].mean()
    # Only the n plucked entries touch the loss, and each contributes -1/n:
    # build dlogprobs with torch.zeros_like, then set those positions.
    #   logprobs = probs.log()
    # d(log x)/dx = 1/x, times the upstream gradient - that's dprobs.
    # Store them: grads["dlogprobs"] = ..., grads["dprobs"] = ...

    # TODO (Milestone 2): the softmax underbelly, from probs back to logits.
    #   probs = counts * counts_sum_inv   <- counts_sum_inv was BROADCAST
    #                                        across 27 columns (rule 1!)
    #   counts_sum_inv = counts_sum**-1   <- power rule: d(x**-1) = -x**-2
    #   counts_sum = counts.sum(1, keepdims=True)
    #   counts = norm_logits.exp()        <- counts is used TWICE above
    #                                        (rule 2: two contributions, +=),
    #                                        and exp's derivative is itself
    #   norm_logits = logits - logit_maxes  <- broadcast again
    #   logit_maxes = logits.max(1).values  <- gradient flows only through
    #                the argmax winners: F.one_hot(logits.max(1).indices, ...)
    # Keys: dcounts_sum_inv, dcounts_sum, dcounts, dnorm_logits,
    #       dlogit_maxes, dlogits. (Sanity: dlogit_maxes should be ~zero.
    #       Can you say why?)

    # TODO (Milestone 3): the output layer and the tanh.
    #   logits = h @ W2 + b2
    # Shape-match the matmul gradients - there is only one way the shapes
    # can work out: dh is (n, 64), dW2 is (64, 27), db2 is (27,).
    #   h = torch.tanh(hpreact)  ->  d(tanh) = 1 - h**2, times upstream.
    # Keys: dh, dW2, db2, dhpreact.

    # TODO (Milestone 4): BatchNorm, gradient by gradient - nine one-liners.
    #   hpreact = bngain * bnraw + bnbias      -> dbngain, dbnbias, dbnraw
    #   bnraw = bndiff * bnvar_inv             -> dbndiff (1st contribution),
    #                                             dbnvar_inv
    #   bnvar_inv = (bnvar + 1e-5)**-0.5       -> power rule, eps rides along
    #   bnvar = 1/(n-1) * bndiff2.sum(0, ...)  -> spread 1/(n-1) evenly
    #   bndiff2 = bndiff**2                    -> dbndiff += ... (rule 2!)
    #   bndiff = hprebn - bnmeani              -> dhprebn (1st), dbnmeani
    #   bnmeani = 1/n * hprebn.sum(0, ...)     -> dhprebn += ... (rule 2!)
    # Keys: dbngain, dbnbias, dbnraw, dbnvar_inv, dbnvar, dbndiff2, dbndiff,
    #       dbnmeani, dhprebn. Remember: anything that was summed over the
    #       batch forward gets spread back over the batch backward.

    # TODO (Milestone 5): the first layer and the embedding.
    #   hprebn = embcat @ W1 + b1   -> same shape-matching as Milestone 3
    #   embcat = emb.view(n, -1)    -> a view's backward is just the view
    #                                  back: demb = dembcat.view(emb.shape)
    #   emb = C[Xb]                 -> indexing's backward is SCATTER-ADD:
    #     every (k, j) pulled row Xb[k, j] out of C, so its gradient flows
    #     back into that same row: loop over k and j and
    #     dC[Xb[k, j]] += demb[k, j]. One row of C can be hit many times.
    #     (Vectorized bonus: dC.index_add_(0, Xb.view(-1), demb.view(-1, 10)))
    # Keys: dembcat, dW1, db1, demb, dC. (Look at db1 when you're done -
    #       it's ~zero. Module 4 told you why: BatchNorm eats the bias.)

    return grads


def dlogits_fast(logits, Yb):
    # TODO (Milestone 6): backprop through cross-entropy in ONE go.
    # Milestones 1-2 took seven tensors to get dlogits; the algebra collapses
    # to almost nothing. Take the loss expression, differentiate w.r.t. one
    # logit on paper, and simplify - the answer involves softmax(logits),
    # a -1 for each correct class, and the 1/n from the mean.
    # (Sanity checks: every row of dlogits sums to ~0, and at the correct
    # label the entry is negative.)
    raise NotImplementedError("Milestone 6: dlogits_fast")


def dhprebn_fast(dhpreact, bngain, bnvar_inv, bnraw):
    # TODO (Milestone 7): backprop through BatchNorm in ONE expression.
    # Milestone 4 took nine lines from dhpreact back to dhprebn; on paper the
    # whole thing collapses into a single formula. Derive it like the lecture
    # does. The result groups into three terms scaled by bngain*bnvar_inv/n:
    # one carrying dhpreact itself, one its column sums, and one a bnraw-
    # weighted column sum (that's the variance path, Bessel's n/(n-1) and
    # all). n is dhpreact.shape[0].
    raise NotImplementedError("Milestone 7: dhprebn_fast")
