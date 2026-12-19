# Think-at-Hard, explained

**Some words are harder to predict than others. Think-at-Hard (TaH) is a language model that spends extra computation only on the hard ones.**

This repository teaches one paper: Fu et al., [*Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning*](https://proceedings.mlr.press/v306/fu26t.html), ICML 2026. Read this page top to bottom, or jump in:

- **Try it:** [Be the decider](https://grantcs26.github.io/think-at-hard-explained/docs/), a five-minute interactive demo
- **Watch it:** [Video Presentation](https://youtu.be/YMOBOdcTXJo)
- **Read the code:** [`tah_mini/core.py`](tah_mini/core.py), the whole method in one documented file

By Grant Spivey, DS 6340, Vanderbilt University.

## 1. The problem

A standard language model does the same amount of work for every token. Predicting "." after a finished sentence costs as much as deciding whether the next word should be "But" or "So", even though that second choice can redirect a whole chain of reasoning. Small models get many of these turning points wrong, and one wrong turn can ruin the answer.

**Earlier fix: loop everything.** A *looped transformer* feeds its output back through the same layers for another pass before choosing a word. It gets deeper without gaining parameters. [Ouro](https://arxiv.org/abs/2510.25741) is a recent example.

**What goes wrong.** Most tokens are already right after the first pass, and another pass can talk the model out of a correct answer. The authors call this **latent overthinking**. In their Ouro-style model, the second pass fixed 8.7% of tokens but broke 2.1% (Figure 8).

**What this paper adds.** Loop only the tokens that need it. With a perfect "oracle" choosing which tokens to loop, the same Ouro-style model gained up to 7.3 points on a benchmark over always looping (Table 1). TaH is an architecture and training recipe built around that idea.

**How it differs from similar work.** TaH isn't the first model to vary its depth. Ouro has its own early-exit mechanism, and [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) also gives tokens different numbers of passes. The authors argue that those models get worse when they stop early and need full retraining. TaH starts from an existing model, fine-tunes it, and treats skipping loops as a way to gain accuracy, not just save time.

| | Passes per token | Who decides |
|---|---|---|
| Standard transformer | 1 | nobody |
| Looped transformer, as run in this comparison | always 2 | nobody |
| **TaH** | **1 or 2, about 1.07 on average** | **a small learned network** |

## 2. How it works

```mermaid
flowchart LR
    T[Token] --> P1["Pass 1<br/>shared weights"]
    P1 --> D{"Decider:<br/>over 90% sure<br/>it needs a loop?"}
    D -- "no, about 93% of tokens" --> O[Output the word]
    D -- "yes, about 7%" --> S["Soft embedding<br/>of the current guess"]
    S --> P2["Pass 2<br/>shared weights + LoRA"]
    P2 --> R["Add to pass 1 logits"]
    R --> O
```

TaH starts from an ordinary decoder-only transformer (Qwen3) and adds five pieces. Symbols: $i$ is the token's position, $d$ is the pass number, $x$ is an input, $y$ is the last hidden state, $p$ is the predicted distribution and $E$ is the embedding table.

### 2.1 Duo-causal attention: who can see whom

In a normal transformer, a token attends to itself and earlier positions. Once tokens take different numbers of passes, that rule isn't enough. If a looped token could read only pass-2 states, every word that stopped after pass 1 would disappear from its context.

TaH adds a second causal rule. A token can read **earlier positions, at its own depth or shallower**:

```math
X_{\le i}^{(\le d)} = \{\, x_j^{(k)} \mid j \le i,\; k \le d \,\}
```

```python
position_ok = key_position <= query_position     # the usual causal mask
depth_ok    = key_depth    <= query_depth        # new in TaH
mask        = position_ok & depth_ok
```

<img src="figures/duo_causal_mask.png" width="430" alt="Grid showing which token and pass each query can attend to. Every block is lower triangular, and no pass can see a deeper pass.">

*Four tokens taking 3, 1, 2 and 3 passes, drawn by this repo's code. The gold row is token 3 on pass 2: it reads tokens 1 to 3 from pass 1, and tokens 1 and 3 from pass 2. Token 2 never took pass 2, so there is nothing there to read.*

Two things follow:

- **Training stays parallel.** No pass depends on a deeper one, so all positions at a given depth are computed together.
- **No special kernels.** Keys and values from each pass are joined into one long sequence, so this is standard attention with a different mask. Position encodings use the original token index on every pass.

### 2.2 The input to the next pass

The model doesn't commit to a word and feed it back. It feeds back a probability-weighted average of word embeddings:

```math
x_i^{(d+1)} = \sum_v p_{i,v}^{(d)}\, E_v
```

A guess that is 60% "So" and 40% "But" becomes a blend of both, which tells pass 2 what the model was unsure about. In practice only the top 100 logits are used.

### 2.3 LoRA after the first pass

Pass 1 predicts the next word. Pass 2 does a different job: repairing a guess that is probably wrong. TaH keeps one set of weights $\theta$ and switches on a small LoRA adapter $\Delta$ for later passes only:

```math
\theta_1 = \theta, \qquad \theta_d = \theta + \Delta \;\text{ for } d > 1
```

### 2.4 A residual across passes

Pass 2 adds to pass 1's result instead of replacing it. The paper says "residual connections across iterations" without spelling out where. The [released code](https://github.com/thu-nics/TaH) shows the sum is taken over **logits**, and this repo does the same.

### 2.5 The decider

A small MLP reads the model's internal states after each pass and outputs a probability that the token needs another one. The token loops if that probability is above 0.9 and it hasn't reached the maximum depth. The paper lists shallow, middle and final hidden states as inputs. The released code also passes in the top logits.

### 2.6 The core step

```text
active ← all tokens;  x ← embeddings;  total ← 0
for d = 1 … d_max:
    mask   ← (key position ≤ query position) AND (key depth ≤ query depth)
    logits ← Transformer(x, mask, weights = θ if d = 1 else θ + Δ)
    total[active] ← total[active] + logits
    if d = d_max: stop
    active ← tokens in active where Decider(hidden states, total) > 0.9
    if active is empty: stop
    x ← Σ_v softmax(total[active])_v · E[v]
output softmax(total)
```

The runnable version is `TaHMini.forward` in [`tah_mini/core.py`](tah_mini/core.py).

### 2.7 Training in two stages

There is a circular problem. The right number of passes depends on how good the model is, and the model's quality depends on which tokens were looped. TaH breaks the circle with a **fixed oracle**: before training, run a plain model once and mark every token it gets wrong as "loop".

1. **Train the backbone and LoRA,** following the oracle's labels. Each token is scored once, at its final pass.
2. **Freeze them and train the decider** to copy the oracle. "Loop" labels are rare, so they get extra weight in the loss.

The oracle needs the true next word, so it can't be used at inference. The decider is its stand-in.

## 3. Results

All models were fine-tuned from Qwen3 base models on the same data. TaH drops one layer so its parameter count matches the baseline. **TaH+** keeps that layer and has under 3% more parameters.

| Average accuracy over 9 benchmarks (Table 2) | 0.6B | 1.7B | 4B |
|---|---|---|---|
| Standard (one pass) | 29.9 | 47.5 | 64.6 |
| Ouro (always loops) | 29.1 | 46.9 | 65.4 |
| AlwaysThink (like TaH, but always loops and lacks duo-causal attention) | 25.7 | 39.9 | out of memory |
| **TaH** | **32.9** | **51.3** | **66.3** |
| **TaH+** | **35.2** | **53.7** | **66.8** |

**Always looping didn't help at 0.6B or 1.7B.** Both always-loop models scored below the plain one. The gain comes from being selective.

**Each piece matters.** On the 0.6B model and three math benchmarks, TaH averages 35.9 (Table 4):

| Change | Average | Drop |
|---|---|---|
| Loop every token | 19.5 | 16.4 |
| Attend to the current pass only | 27.4 | 8.5 |
| Attend to the first pass only | 30.5 | 5.4 |
| Remove LoRA and the residual | 31.0 | 4.9 |
| Remove LoRA only | 34.6 | 1.3 |
| Recompute the oracle during training | 5.5 | 30.4 |

**The second pass is a specialist.** Run on every token, TaH's second pass would fix 10.6% and break 41.7% (Figure 8). Next-token accuracy would fall from 78.7% to 47.6%. With a perfect decider it would rise to 89.3%. Everything depends on choosing the right tokens.

## 4. Critique

### 4.1 Much of the gain isn't from looping

<img src="figures/gain_breakdown.png" width="640" alt="Bar chart. Standard 47.5, TaH with looping off 49.6, TaH with looping on 51.3.">

Turn looping off at inference and TaH-1.7B still keeps 2.1 of its 3.8-point gain (Table 7). The authors read this as TaH training also improving the first pass. That's plausible, and useful, but it means the headline number mixes two effects: a better way to train and a better way to run.

### 4.2 The decider leaves most of the benefit on the table

<img src="figures/oracle_gap.png" width="600" alt="Bar chart. Standard 52, TaH with learned decider 54, TaH with oracle decider 80.">

On 100 MATH problems with the 0.6B model, the learned decider gained 2 points and the oracle gained 28 (Table 12). Treat the 28 with care: in that test the oracle used a **32B model's** predictions to know which tokens were wrong, so some of the gain may be the larger model's knowledge leaking in through the choice of where to loop.

### 4.3 "4–5% overhead" is a calculation, not a stopwatch

The overhead figure counts arithmetic and memory access. In the one timed comparison, TaH took 301 seconds and the standard model 211, which is **43% slower** (Table 3). That test was one AIME problem at batch size 1, and the authors say their code isn't optimised. Anyone deploying TaH should measure it.

### 4.4 No error bars

The tables report single numbers without confidence intervals or repeated training runs. On AIME25 that matters. With 30 problems and 8 samples each, TaH-1.7B's rise from 10.8 to 13.8 is about 33 correct answers against 26. The average over nine benchmarks is stronger evidence than any one row. Some rows also go the other way: on GPQA, TaH-0.6B scores 29.0 against 31.1.

### 4.5 A slip in the abstract

The abstract gives TaH+'s gains as 5.3–6.2% over always-loop models and 6.1–6.8% over Qwen3. Table 2 gives the reverse: 5.3 and 6.2 over Qwen3, 6.1 and 6.8 over Ouro.

### 4.6 What changed next: TaH2

In September 2026 an overlapping group of authors released [TaH2](https://arxiv.org/abs/2609.35748). It revises several choices in this paper:

| | TaH | TaH2 |
|---|---|---|
| Training | backbone, then decider | both together |
| "Loop" label means | the first guess was wrong | another pass would lower the loss |
| When labels are made | once, before training | again for every batch |
| Input to the next pass | blend of the top 100 embeddings | a learned network |

The label change is the interesting one. TaH asks "is this wrong?", but the useful question is "would looping help?" A token can be wrong and beyond repair. TaH also found that recomputing its labels during training was disastrous (5.5 against 35.9). TaH2 recomputes labels every batch and trains successfully, which suggests the trouble was with *those* labels and that setup, not with online labels in general.

### 4.7 Where it fits

- **Good fit:** small models with a tight memory budget, such as on-device reasoning, where extra time on a few tokens is acceptable.
- **Poor fit:** latency-critical serving without engineering work, or cases where a larger model fits. Plain Qwen3-4B (64.6) beats TaH+-1.7B (53.7).
- **Limits of the evidence:** one model family, up to 4B parameters, supervised fine-tuning only, and mostly math, science and code benchmarks. The paper doesn't show results for larger models, other architectures or open-ended writing.

### 4.8 My verdict

I wouldn't use TaH yet, although I think its central idea is right. The point that matters most to me is how little the looping itself adds. With looping turned off, TaH-1.7B still scores 49.6, against 47.5 for the standard model. Turning it on raises that to 51.3. So looping buys 1.7 points, and in the paper's only timed test, TaH ran 43% slower than the standard model. For most uses, I would take the better training and skip the loop.

The exception is a small model on a device with no room for a larger one, where a wrong answer costs more than a slow one.

Two results would change my mind: a learned decider that closes much of the gap to the oracle (54 against 80 on MATH100), and optimized timings showing a much smaller slowdown. TaH is right that models should choose when to think. It hasn't yet shown that they can choose well.

## 5. A question for you

**No decider is perfect. If yours has to make mistakes, should it loop too often, or too rarely?** Decide before opening the answer.

<details>
<summary>Show the answer</summary>

**Too rarely.** The authors injected mistakes into the oracle and fitted a line to the results (Appendix A.3.3). Each percentage point of needless loops cost 2.73 points of accuracy. Each point of missed loops cost 1.41.

- *"Loop too often, because extra thinking only costs time."* This is the natural guess. But the second pass was trained on tokens the first pass got wrong, so it tends to change things that weren't broken.
- *"It depends."* It may. A second pass trained to leave correct tokens alone could shift the balance. The fit also comes from six settings on 100 problems, so trust the direction more than the exact numbers.

</details>

## 6. Run it yourself

You need Python 3.9 or newer. No GPU is required.

```bash
pip install -r requirements.txt
python examples/walkthrough.py      # follow one sequence through the model
python -m pytest                    # 8 tests, a few seconds
python figures/make_figures.py      # redraw the figures
```

To open the demo locally, open `docs/index.html` in a browser.

The tests check the claims made above. For example, looping some tokens never changes the output of the others, and computing the whole sequence at once gives the same answer as going token by token.

`tah_mini` is a teaching version. It is randomly initialised, handles one sequence at a time, and doesn't reproduce the paper's scores. For trained models, use the authors' [code](https://github.com/thu-nics/TaH) and [TaH-plus-1.7B checkpoint](https://huggingface.co/nics-efc/TaH-plus-1.7B).

**Things to try:**
1. Change `depth_ok` to `key_depth == query_depth` and see which tests fail.
2. In the walkthrough, set `max_depth=3`, send one token to pass 3, and print the mask.
3. Replace `oracle_depths` with a TaH2-style rule: loop only if pass 2 lowers the loss.

## 7. What's in the repository

| Path | Contents |
|---|---|
| `docs/index.html` | The interactive demo, served by GitHub Pages |
| `tah_mini/core.py` | The method: mask, LoRA, decider, loop, training losses |
| `examples/walkthrough.py` | Prints each step for a short sequence |
| `tests/test_core.py` | Tests for the claims in section 2 |
| `figures/` | Figures and the script that draws them |

## 8. References

- **The paper.** Fu, T., You, Y., Chen, Z., Dai, G., Yang, H., & Wang, Y. (2026). Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning. *Proceedings of the 43rd International Conference on Machine Learning*, PMLR 306:32129–32154. [Link](https://proceedings.mlr.press/v306/fu26t.html)
- **The follow-up.** You, Y., Fu, T., Feng, A., Lv, X., Ning, X., Ding, N., & Wang, Y. (2026). Improving Test-Time Scaling with Adaptive Looped Transformers. [arXiv:2609.35748](https://arxiv.org/abs/2609.35748). *Shows which of TaH's choices its own authors later changed.*
- **The approach TaH argues against.** Zhu, R.-J., et al. (2025). Scaling Latent Reasoning via Looped Language Models. [arXiv:2510.25741](https://arxiv.org/abs/2510.25741). *Explains looped models when the loop is built into pre-training.*
- **If attention is new to you.** Sanderson, G. (2024). [Attention in transformers, step-by-step](https://www.3blue1brown.com/lessons/attention). 3Blue1Brown. *A visual introduction to queries, keys, values and the causal mask that section 2.1 extends.*

## 9. Contributions and licences

This is a solo project by Grant Spivey.

The code here is under the MIT licence ([LICENSE](LICENSE)). The authors' code is under Apache 2.0; it was consulted but not copied. The demo uses the Atkinson Hyperlegible font under its own licence ([docs/fonts/LICENSE](docs/fonts/LICENSE)).
