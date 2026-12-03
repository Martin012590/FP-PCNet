import torch
import pytest

from fppcnet.model import FPPCNet, ModelConfig, self_distillation_loss


def small_config(**kwargs):
    config = dict(channels=(8, 16, 24, 32), blocks=(1, 1, 1, 1), growth=4,
                  stem_channels=4, stem_kernel=3, embedding=16, depth=1,
                  heads=2, ffn=32, grid=2, hint_dim=8, dropout=0.0)
    config.update(kwargs)
    return ModelConfig(**config)


@pytest.mark.parametrize("tokenization,shared", [("spatial", False), ("channel", False),
                                                 ("spatial", True), ("channel", True)])
def test_forward_backward_freeze_and_fusion(tokenization, shared):
    torch.set_num_threads(2)
    cfg = small_config(tokenization=tokenization, shared_transformer=shared)
    model = FPPCNet(cfg)
    x, y = torch.randn(2, 1, 18, 18, 18), torch.tensor([0, 2])
    local = model(x, "lim")
    loss = self_distillation_loss(local, y)
    loss.backward()
    assert torch.isfinite(loss)
    # Teacher and student classifiers both have direct supervised gradients.
    assert model.lim.heads[-1].classifier.weight.grad.abs().sum() > 0
    assert model.lim.heads[0].classifier.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.freeze_lim()
    model.train()
    assert not model.lim.training
    before = {k: v.clone() for k, v in model.lim.state_dict().items()}
    out = model(x, "gim")
    torch.stack([q.square().mean() for q in out["gim_logits"]]).sum().backward()
    assert all(p.grad is None for p in model.lim.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.lim.state_dict().items())
    assert out["fusion_branches"] == (5 if shared else 8)
    expected = torch.stack([q.float().softmax(-1) for q in out["lim_logits"] + out["gim_logits"]]).mean(0)
    assert torch.allclose(out["probabilities"], expected)
    assert torch.allclose(out["probabilities"].sum(1), torch.ones(2))
    tokens = [8] * 4 if tokenization == "spatial" else list(cfg.channels)
    assert [s[1] for s in out["token_shapes"]] == tokens


def test_paper_stage_channels_and_shapes_on_meta():
    cfg = ModelConfig()
    with torch.device("meta"):
        model = FPPCNet(cfg)
        result = model.lim(torch.empty(1, 1, 70, 70, 70))
    assert [tuple(x.shape) for x in result["features"]] == [
        (1, 256, 64, 64, 64), (1, 512, 32, 32, 32),
        (1, 1024, 16, 16, 16), (1, 1024, 8, 8, 8)]
