"""
network.py - the network you built in Modules 3 and 4, laid out for surgery.

This file is PROVIDED and complete. You built every piece of this network in
the last two modules; this module is about the backward pass, so the forward
pass comes for free - "chunkated" into small steps that each backward one at
a time, exactly as the lecture lays it out. You don't edit this file.
"""
import torch


def init_params(vocab_size=27, block_size=3, n_embd=10, n_hidden=64, generator=None):
    """The Part 4 init - deliberately non-standard scales (b1 * 0.1, W2 * 0.1,
    bngain near 1 but not exactly 1...) so that a WRONG backward pass can't
    hide behind convenient zeros."""
    C = torch.randn((vocab_size, n_embd), generator=generator)
    W1 = torch.randn((n_embd * block_size, n_hidden), generator=generator) \
        * (5 / 3) / ((n_embd * block_size) ** 0.5)
    b1 = torch.randn(n_hidden, generator=generator) * 0.1
    W2 = torch.randn((n_hidden, vocab_size), generator=generator) * 0.1
    b2 = torch.randn(vocab_size, generator=generator) * 0.1
    bngain = torch.randn((1, n_hidden), generator=generator) * 0.1 + 1.0
    bnbias = torch.randn((1, n_hidden), generator=generator) * 0.1
    params = [C, W1, b1, W2, b2, bngain, bnbias]
    for p in params:
        p.requires_grad = True
    return params


def forward_verbose(Xb, Yb, params):
    """The full forward pass, one tiny step per line, returning every
    intermediate tensor by name. Returns (loss, inter) where inter is a dict
    of all 19 intermediates - the map your backward pass walks in reverse.
    Every intermediate has retain_grad() called, so after loss.backward()
    each one carries PyTorch's answer in .grad for you to check against."""
    C, W1, b1, W2, b2, bngain, bnbias = params
    n = Xb.shape[0]

    emb = C[Xb]                                     # embed the characters
    embcat = emb.view(emb.shape[0], -1)             # concatenate the vectors
    # Linear layer 1
    hprebn = embcat @ W1 + b1                       # hidden layer pre-activation
    # BatchNorm layer, spelled out
    bnmeani = 1 / n * hprebn.sum(0, keepdim=True)
    bndiff = hprebn - bnmeani
    bndiff2 = bndiff ** 2
    bnvar = 1 / (n - 1) * bndiff2.sum(0, keepdim=True)  # Bessel's correction (n-1)
    bnvar_inv = (bnvar + 1e-5) ** -0.5
    bnraw = bndiff * bnvar_inv
    hpreact = bngain * bnraw + bnbias
    # Non-linearity
    h = torch.tanh(hpreact)
    # Linear layer 2
    logits = h @ W2 + b2
    # cross entropy loss, spelled out (same as F.cross_entropy(logits, Yb))
    logit_maxes = logits.max(1, keepdim=True).values
    norm_logits = logits - logit_maxes              # subtract max for stability
    counts = norm_logits.exp()
    counts_sum = counts.sum(1, keepdims=True)
    counts_sum_inv = counts_sum ** -1               # (1.0/counts_sum breaks bit-exactness)
    probs = counts * counts_sum_inv
    logprobs = probs.log()
    loss = -logprobs[range(n), Yb].mean()

    inter = {
        "emb": emb, "embcat": embcat, "hprebn": hprebn, "bnmeani": bnmeani,
        "bndiff": bndiff, "bndiff2": bndiff2, "bnvar": bnvar,
        "bnvar_inv": bnvar_inv, "bnraw": bnraw, "hpreact": hpreact, "h": h,
        "logits": logits, "logit_maxes": logit_maxes,
        "norm_logits": norm_logits, "counts": counts, "counts_sum": counts_sum,
        "counts_sum_inv": counts_sum_inv, "probs": probs, "logprobs": logprobs,
    }
    for t in inter.values():
        t.retain_grad()
    return loss, inter


def cmp(s, dt, t):
    """The lecture's comparison utility: your gradient vs PyTorch's."""
    ex = torch.all(dt == t.grad).item()
    app = torch.allclose(dt, t.grad)
    maxdiff = (dt - t.grad).abs().max().item()
    print(f"{s:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff}")
    return app


@torch.no_grad()
def calibrate_bn(X, params):
    """Measure BatchNorm mean/var over a whole split (you built this idea in
    Module 4 - here it's plumbing). Returns (bnmean, bnvar)."""
    C, W1, b1, W2, b2, bngain, bnbias = params
    emb = C[X]
    embcat = emb.view(emb.shape[0], -1)
    hprebn = embcat @ W1 + b1
    return (hprebn.mean(0, keepdim=True),
            hprebn.var(0, keepdim=True, unbiased=True))


@torch.no_grad()
def evaluate_full(X, Y, params, bnmean, bnvar):
    """Full-split loss using calibrated BatchNorm statistics."""
    import torch.nn.functional as F
    C, W1, b1, W2, b2, bngain, bnbias = params
    emb = C[X]
    embcat = emb.view(emb.shape[0], -1)
    hprebn = embcat @ W1 + b1
    hpreact = bngain * (hprebn - bnmean) * (bnvar + 1e-5) ** -0.5 + bnbias
    h = torch.tanh(hpreact)
    logits = h @ W2 + b2
    return F.cross_entropy(logits, Y).item()


@torch.no_grad()
def sample_name(params, itos, bnmean, bnvar, block_size=3, generator=None):
    """Sample one name from the trained network (your Module 3 loop)."""
    import torch.nn.functional as F
    C, W1, b1, W2, b2, bngain, bnbias = params
    out = []
    context = [0] * block_size
    while True:
        emb = C[torch.tensor([context])]
        embcat = emb.view(emb.shape[0], -1)
        hprebn = embcat @ W1 + b1
        hpreact = bngain * (hprebn - bnmean) * (bnvar + 1e-5) ** -0.5 + bnbias
        h = torch.tanh(hpreact)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=generator).item()
        if ix == 0:
            break
        out.append(itos[ix])
        context = context[1:] + [ix]
    return "".join(out)
