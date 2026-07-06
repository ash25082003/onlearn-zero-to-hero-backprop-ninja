# Become a backprop ninja

**Neural Networks: Zero to Hero - Module 5**
Companion lecture: [Building makemore Part 4: Becoming a Backprop Ninja](https://youtu.be/q8SA3rM6ckI) by Andrej Karpathy.

You've trusted `loss.backward()` for four modules. This is where the trust ends. You
take the MLP-with-BatchNorm you built in Modules 3-4 and backpropagate through the
**entire thing by hand** - cross-entropy, the linear layers, tanh, BatchNorm's whole
spelled-out anatomy, the embedding lookup - twenty-six gradients, each one line, each
checked against PyTorch's autograd the moment you write it. Then you do it the ninja
way: collapse cross-entropy's backward to one expression on paper, collapse BatchNorm's
to another, and finally **train the network with autograd unplugged** - a training loop
with no `loss.backward()` anywhere, just your own gradients, reaching the same val loss
the framework would.

You'll derive every piece yourself, with an AI tutor guiding you one step at a time.

## What you need
- Python 3.9+ and **PyTorch** - the one required install: `pip install torch` (CPU is
  plenty). Progress checks run on Python's built-in `unittest` via `python check.py`.
- Any coding agent or AI assistant that can read the project files and run shell commands
  (Claude, Codex, Cursor, or another tool)
- **Modules 3 and 4** under your belt - this module backprops through that exact network
  (`network.py` is your own forward pass, handed back to you), and Module 1's chain rule
  is the mental model throughout.

## How to start
1. Download or clone this project and `cd` into it.
2. Open it with your preferred coding agent.
3. Just say hi. Your tutor takes it from there.

For tool-specific setup notes, see [SETUP.md](./SETUP.md). It covers Claude Code, Codex,
Cursor, and generic coding assistants.

Your code goes in `backprop.py` (the gradients) and `train.py` (the autograd-free
training loop). The forward pass in `network.py` and the dataset machinery in `data.py`
are provided - you wrote both in earlier modules. Ask for a hint when stuck, ask the
tutor to check your work to run the tests, and ask to move on when ready for the next
milestone. Plan on roughly two sittings; eight milestones in all.

The tests decide when you're done - not the tutor. Every check is the lecture's `cmp`
table in test form: your gradient against PyTorch's, most matching bit-for-bit. When they
all pass, run `python train.py`: first an exam table proving all seven parameter
gradients against autograd, then a few minutes of training on your gradients alone,
ending around the same val loss the framework's own backward would reach - because your
backward *is* the framework's backward now.

**The pictures:** `explore.ipynb` (`pip install jupyter matplotlib`) turns your gradients
into images - the famous dlogits "pull up the answer, push down the rest" picture, the
zero-sum structure BatchNorm forces on its gradient, the bias gradient that flatlines at
zero exactly as Module 4 predicted, and an atomized-vs-collapsed speed race.

Next up: **[Module 6 - Build a WaveNet](https://onlearn.app/projects/nn-zero-to-hero/wavenet)**,
where the network you can now backprop blindfolded gets deeper and hierarchical - eight
characters of context, fused two at a time - and a bug hiding in your own BatchNorm is
waiting to be caught.

---

## More from Onlearn

This is **Module 5** of **[Neural Networks: Zero to Hero](https://onlearn.app/projects/nn-zero-to-hero)**
on Onlearn — guided, build-it-yourself projects with an AI tutor that checks your work against
the tests.

**[→ Explore more courses](https://onlearn.app/projects)**
