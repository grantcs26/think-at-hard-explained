"""Each test checks one claim the README makes about the method."""
import torch
import torch.nn.functional as F

from tah_mini import (TaHConfig, TaHMini, duo_causal_mask, oracle_depths,
                      soft_embedding, stage1_loss, stage2_loss)

T = 10


def setup(max_depth=3):
    torch.manual_seed(0)
    model = TaHMini(TaHConfig(max_depth=max_depth))
    for name, p in model.named_parameters():    # wake LoRA up so it matters
        if name.endswith("B.weight"):
            torch.nn.init.normal_(p, std=0.2)
    return model, torch.randint(0, 64, (T,))


def test_mask_matches_paper_figure_3():
    # Tokens 1..4 take 3, 1, 2, 3 passes. Query (token 3, pass 2) should see
    # tokens 1-3 from pass 1 and tokens 1, 3 from pass 2, and nothing else.
    keys = [(1, 1), (2, 1), (3, 1), (4, 1), (1, 2), (3, 2), (4, 2), (1, 3), (4, 3)]
    k_pos, k_depth = map(torch.tensor, zip(*keys))
    row = duo_causal_mask(torch.tensor([3]), torch.tensor([2]), k_pos, k_depth)[0]
    seen = {k for k, ok in zip(keys, row.tolist()) if ok}
    assert seen == {(1, 1), (2, 1), (3, 1), (1, 2), (3, 2)}


def test_one_pass_is_ordinary_causal_attention():
    p, d = torch.arange(T), torch.ones(T, dtype=torch.long)
    assert duo_causal_mask(p, d, p, d).equal(torch.ones(T, T).tril().bool())


def test_looping_some_tokens_never_changes_first_pass_outputs():
    model, tokens = setup()
    plain, _, _ = model(tokens, torch.ones(T, dtype=torch.long))
    depths = torch.tensor([1, 3, 1, 2, 1, 1, 3, 1, 2, 1])
    mixed, taken, _ = model(tokens, depths)
    assert taken.equal(depths)
    assert torch.allclose(mixed[depths == 1], plain[depths == 1], atol=1e-5)
    assert not torch.allclose(mixed[depths > 1], plain[depths > 1], atol=1e-3)


def test_parallel_training_equals_token_by_token_decoding():
    # If every prefix gives the same answer as the full sequence, then training
    # on all positions at once matches generating one token at a time.
    model, tokens = setup()
    depths = torch.tensor([1, 3, 1, 2, 1, 1, 3, 1, 2, 1])
    full, _, _ = model(tokens, depths)
    for n in range(1, T + 1):
        prefix, _, _ = model(tokens[:n], depths[:n])
        assert torch.allclose(prefix[-1], full[n - 1], atol=1e-5)


def test_soft_embedding_of_a_certain_prediction_is_that_tokens_embedding():
    E = torch.randn(64, 32)
    logits = torch.full((1, 64), -50.0)
    logits[0, 7] = 50.0
    assert torch.allclose(soft_embedding(logits, E, 16)[0], E[7], atol=1e-5)


def test_oracle_loops_only_the_mistakes():
    targets = torch.tensor([3, 5, 1])
    logits = F.one_hot(torch.tensor([3, 2, 1]), 8).float()
    assert oracle_depths(logits, targets).tolist() == [1, 2, 1]


def test_threshold_controls_looping():
    model, tokens = setup(max_depth=2)
    model.c.threshold = 1.0
    assert model(tokens)[1].tolist() == [1] * T
    model.c.threshold = 0.0
    assert model(tokens)[1].tolist() == [2] * T


def test_both_training_stages_learn_and_stage_2_leaves_the_backbone_alone():
    model, tokens = setup(max_depth=2)
    targets = torch.randint(0, 64, (T,))
    depths = torch.tensor([1, 2, 1, 1, 2, 1, 1, 1, 1, 1])

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    before = stage1_loss(model, tokens, targets, depths).item()
    for _ in range(60):
        opt.zero_grad(); stage1_loss(model, tokens, targets, depths).backward(); opt.step()
    assert stage1_loss(model, tokens, targets, depths).item() < before / 4

    model.zero_grad()
    stage2_loss(model, tokens, depths).backward()
    touched = {n for n, p in model.named_parameters()
               if p.grad is not None and p.grad.abs().sum() > 0}
    assert touched and all(n.startswith("decider") for n in touched)

    opt = torch.optim.Adam(model.decider.parameters(), lr=3e-3)
    for _ in range(300):
        opt.zero_grad(); stage2_loss(model, tokens, depths).backward(); opt.step()
    model.c.threshold = 0.5
    assert model(tokens)[1].equal(depths)       # decider now copies the oracle
