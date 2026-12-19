"""Run one sequence through TaH and print what happens at each step.

    python examples/walkthrough.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tah_mini import TaHConfig, TaHMini, duo_causal_mask, oracle_depths  # noqa: E402

torch.manual_seed(1)
words = ["So", "5%", "is", "4", ".", "But"]
model = TaHMini(TaHConfig(vocab=len(words), soft_topk=len(words)))
tokens = torch.arange(len(words) - 1)
targets = tokens + 1

logits, _, _ = model(tokens, torch.ones_like(tokens))
print("1. One pass for every token. Output shape (tokens, vocabulary):", tuple(logits.shape))

# The oracle needs a trained reference model. This one is untrained, so we write
# the reference's answers by hand: right everywhere except after "So" and ".".
reference = torch.nn.functional.one_hot(targets, len(words)).float()
reference[0] = reference[0].roll(1)
reference[4] = reference[4].roll(1)
depths = oracle_depths(reference, targets)
print("\n2. Oracle depths (1 = stop, 2 = loop):", depths.tolist())

print("\n3. Duo-causal mask. Columns are keys, rows are queries, written token.pass")
keys = [(i, d) for d in (1, 2) for i in range(len(tokens)) if depths[i] >= d]
pos, dep = map(torch.tensor, zip(*keys))
mask = duo_causal_mask(pos, dep, pos, dep)
print("        " + " ".join(f"{i}.{d}" for i, d in keys))
for (i, d), row in zip(keys, mask):
    print(f"   {i}.{d}  " + " ".join(" # " if v else " . " for v in row.tolist()))

after, taken, _ = model(tokens, depths)
same = [bool(torch.allclose(a, b, atol=1e-5)) for a, b in zip(after, logits)]
print("\n4. Passes taken:             ", taken.tolist())
print("   Output same as step 1?    ", same)
print("   Only the looped tokens changed. The rest were left exactly alone.")
