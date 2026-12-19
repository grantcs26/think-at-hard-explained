"""Think-at-Hard (TaH) in one readable file.

This is a small teaching version of the method in Fu et al., "Think-at-Hard:
Dynamic Looped Transformers for Improved Reasoning" (ICML 2026). It is written
from the paper's equations and checked against the authors' released code
(github.com/thu-nics/TaH). It is randomly initialised and is not a trained
language model.

To keep tensor shapes easy to follow it handles ONE sequence at a time (no
batch dimension). Shape letters used in comments:

    T  tokens in the sequence          N  tokens active at the current depth
    S  key/value slots stored so far   H  hidden size       V  vocabulary size

Read it top to bottom:
    1. duo_causal_mask   who may attend to whom                    (Eq. 6)
    2. soft_embedding    how pass d+1 gets its input               (Eq. 4)
    3. DepthLoRALinear   shared weights, plus LoRA after pass 1    (Eq. 7)
    4. Attention, Block  an ordinary transformer layer + KV store
    5. IterationDecider  "stop, or loop again?"
    6. TaHMini.forward   the loop that ties them together
    7. oracle_depths and the two training losses                   (Eq. 5, Sec. 5.3)
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TaHConfig:
    vocab: int = 64
    hidden: int = 32
    heads: int = 4
    layers: int = 3
    max_depth: int = 2         # d_max: the most passes any token may take
    lora_rank: int = 4
    soft_topk: int = 16        # the paper uses the top 100 logits
    threshold: float = 0.9     # c_threshold: loop only when this confident


# 1. Duo-causal attention mask ------------------------------------------------
def duo_causal_mask(q_pos, q_depth, k_pos, k_depth):
    """True where a query may attend to a key.

    A normal transformer has one rule: key position <= query position.
    TaH adds a second: key depth <= query depth. Together:

        visible(i, d) = { x_j^(k) : j <= i and k <= d }            (Eq. 6)

    If every token takes one pass, the depth rule is always satisfied and this
    is exactly the usual causal mask.
    """
    position_ok = k_pos[None, :] <= q_pos[:, None]
    depth_ok = k_depth[None, :] <= q_depth[:, None]
    return position_ok & depth_ok


# 2. Input to the next pass ---------------------------------------------------
def soft_embedding(logits, embedding_weight, topk):
    """Turn a prediction back into an input: x^(d+1) = sum_v p_v * E[v] (Eq. 4).

    Rather than committing to one token, average the embeddings of the likely
    tokens, weighted by probability. The uncertainty survives into pass d+1.
    """
    values, ids = logits.topk(min(topk, logits.size(-1)), dim=-1)   # (N, k)
    probs = values.softmax(dim=-1)
    return (probs[..., None] * embedding_weight[ids]).sum(dim=-2)   # (N, H)


# 3. Depth-aware LoRA ---------------------------------------------------------
class DepthLoRALinear(nn.Module):
    """W at depth 1, W + BA at depth > 1 (theta and theta + Delta in Eq. 7)."""

    def __init__(self, d_in, d_out, rank):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=False)
        self.A = nn.Linear(d_in, rank, bias=False)
        self.B = nn.Linear(rank, d_out, bias=False)
        nn.init.zeros_(self.B.weight)       # the adapter starts as a no-op

    def forward(self, x, depth):
        y = self.base(x)
        return y if depth == 1 else y + self.B(self.A(x))


# 4. A standard transformer layer ---------------------------------------------
def rotary(x, pos):
    """Rotary position encoding. `pos` is the ORIGINAL token index, so a token
    keeps the same position however many passes it takes."""
    half = x.size(-1) // 2
    freq = 10000 ** (-torch.arange(half, dtype=x.dtype) / half)
    angle = pos[:, None].to(x.dtype) * freq                         # (N, half)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * angle.cos() - b * angle.sin(),
                      a * angle.sin() + b * angle.cos()], dim=-1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.dim = c.heads, c.hidden // c.heads
        self.q, self.k, self.v, self.o = (
            DepthLoRALinear(c.hidden, c.hidden, c.lora_rank) for _ in range(4))

    def forward(self, x, pos, depth, store, mask):
        split = lambda t: t.view(len(x), self.heads, self.dim).transpose(0, 1)
        q = rotary(split(self.q(x, depth)), pos)
        k = rotary(split(self.k(x, depth)), pos)
        v = split(self.v(x, depth))
        if store:                           # append after the shallower passes
            k = torch.cat([store["k"], k], dim=1)                   # (heads, S, dim)
            v = torch.cat([store["v"], v], dim=1)
        store["k"], store["v"] = k, v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(0, 1).reshape(len(x), -1), depth)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.hidden), nn.LayerNorm(c.hidden)
        self.attn = Attention(c)
        self.up = DepthLoRALinear(c.hidden, 4 * c.hidden, c.lora_rank)
        self.down = DepthLoRALinear(4 * c.hidden, c.hidden, c.lora_rank)

    def forward(self, x, pos, depth, store, mask):
        x = x + self.attn(self.n1(x), pos, depth, store, mask)
        return x + self.down(F.gelu(self.up(self.n2(x), depth)), depth)


# 5. The iteration decider ----------------------------------------------------
class IterationDecider(nn.Module):
    """A small MLP that outputs P(loop again) for each token.

    The paper describes its input as shallow, middle and final hidden states.
    The released code also feeds it the top logits, so this version does too.
    """

    def __init__(self, c):
        super().__init__()
        self.topk = c.soft_topk
        width = 3 * c.hidden + min(c.soft_topk, c.vocab)
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, c.hidden),
                                 nn.GELU(), nn.Linear(c.hidden, 1))

    def forward(self, hidden_by_layer, logits):
        n = len(hidden_by_layer)
        picked = [hidden_by_layer[0], hidden_by_layer[n // 2], hidden_by_layer[-1]]
        top = logits.topk(min(self.topk, logits.size(-1)), dim=-1).values
        score = self.net(torch.cat(picked + [top], dim=-1))
        return score.squeeze(-1).sigmoid()                          # (N,)


# 6. The looped model ---------------------------------------------------------
class TaHMini(nn.Module):
    def __init__(self, c: TaHConfig):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.hidden)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.hidden)
        self.decider = IterationDecider(c)

    def forward(self, tokens, depths=None):
        """tokens: (T,) token ids.

        depths: (T,) number of passes for each token.
            Given -> follow it (stage 1 training with the oracle policy).
            None  -> ask the decider after every pass (inference).
        """
        T = len(tokens)
        active = torch.arange(T)                # every token takes pass 1
        x = self.embed(tokens)                  # x^(1)
        total = torch.zeros(T, self.c.vocab)    # running sum of logits
        taken = torch.zeros(T, dtype=torch.long)
        stores = [{} for _ in self.blocks]      # keys and values, per layer
        k_pos = k_depth = torch.empty(0, dtype=torch.long)
        continue_probs = []                     # one (active, prob) per pass

        for d in range(1, self.c.max_depth + 1):
            # Who can see whom. Deeper passes are appended after shallower ones,
            # so the (token, depth) grid becomes one flat key sequence.
            q_depth = torch.full_like(active, d)
            k_pos = torch.cat([k_pos, active])
            k_depth = torch.cat([k_depth, q_depth])
            mask = duo_causal_mask(active, q_depth, k_pos, k_depth)

            # One pass through the shared backbone. LoRA is on only when d > 1.
            h, hidden = x, []
            for block, store in zip(self.blocks, stores):
                h = block(h, active, d, store, mask)
                hidden.append(h)
            logits = self.norm(h) @ self.embed.weight.T

            # Residual across passes: pass d adds a correction to the earlier
            # logits instead of replacing them.
            total = total.index_add(0, active, logits)
            taken[active] = d
            if d == self.c.max_depth:
                break                           # out of passes: must output

            # Stop, or loop again?
            prob = self.decider([t.detach() for t in hidden],
                                total[active].detach())
            continue_probs.append((active, prob))
            go = prob > self.c.threshold if depths is None else depths[active] > d
            if not go.any():
                break

            # Only the hard tokens move on. Everything else is finished.
            active = active[go]
            x = soft_embedding(total[active], self.embed.weight, self.c.soft_topk)

        return total, taken, continue_probs


# 7. Training -----------------------------------------------------------------
def oracle_depths(reference_logits, targets, max_depth=2):
    """The oracle policy (Eq. 5): loop a token only if a plain reference model
    gets it wrong on its single pass. Needs the true next token, so it exists
    only during training."""
    wrong = reference_logits.argmax(-1) != targets
    return torch.where(wrong, max_depth, 1)


def stage1_loss(model, tokens, targets, depths):
    """Stage 1: train backbone + LoRA. Each token is scored once, at the depth
    the oracle gave it. Intermediate passes get no loss of their own."""
    logits, _, _ = model(tokens, depths)
    return F.cross_entropy(logits, targets)


def stage2_loss(model, tokens, depths):
    """Stage 2: freeze the backbone, train the decider to copy the oracle.

    `continue` labels are rare, so they are up-weighted by stop/continue.
    (The decider's inputs are detached in forward(), which is the freeze.)"""
    _, _, continue_probs = model(tokens, depths)
    loss = 0.0
    for d, (active, prob) in enumerate(continue_probs, start=1):
        label = (depths[active] > d).float()
        n_go = label.sum()
        weight = (len(label) - n_go) / n_go if n_go > 0 else torch.tensor(1.0)
        loss = loss - (weight * label * prob.clamp_min(1e-6).log()
                       + (1 - label) * (1 - prob).clamp_min(1e-6).log()).mean()
    return loss
