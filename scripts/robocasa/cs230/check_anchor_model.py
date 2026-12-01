"""Static checks for AnchorEditVAE (shapes, forward/backward, gradient routing, and that the target openness has no
path to the decoder other than z[:, 0]).

    python scripts/robocasa/cs230/check_anchor_model.py
"""
import inspect
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit import model_anchor  # noqa: E402
from quantification_mit.model_anchor import AnchorEditVAE  # noqa: E402
from quantification_mit.trainer_anchor import PairData, step_losses  # noqa: E402


def main():
    torch.manual_seed(0)
    B, T, D = 6, 50, 7
    ok = []
    for arm in ("T", "TV"):
        vis = 512 if arm == "TV" else 0
        m = AnchorEditVAE(vis_dim=vis)
        x = torch.randn(B, T, D)
        V = torch.randn(B, T, 512) if vis else None
        v0 = torch.randn(B, 512) if vis else None
        mu, lv = m.encode(x, V)
        c = m.context(v0)
        xr = m.decode(m.reparameterize(mu, lv), c)
        assert mu.shape == (B, 32) and lv.shape == (B, 32) and xr.shape == (B, T, D)
        assert (c is None) == (arm == "T") and (c is None or c.shape == (B, 16))
        # edit swaps ONLY z0
        z = torch.randn(B, 32)
        ze = m.edit(z, torch.full((B,), 3.0))
        assert torch.all(ze[:, 0] == 3.0) and torch.equal(ze[:, 1:], z[:, 1:])
        # decoder signature: latent + context only
        params = list(inspect.signature(m.decode).parameters)
        assert params == ["z", "c"], params
        # backward: every parameter receives a gradient through the training loss
        rows = 8
        X = torch.randn(rows, T, D)
        door = ["a"] * 4 + ["b"] * 4
        data = PairData(X, torch.rand(rows), door, list(range(rows)),
                        torch.randn(rows, T, 512) if vis else None, torch.randn(rows, 512) if vis else None)
        hp = dict(free_bits=0.05, alpha=1.0, beta=4.0, lambda_rank=1.0, lambda_pair=1.0)
        q = torch.arange(rows).numpy()
        import numpy as np
        a = data.anchors_for(q, np.random.default_rng(0), 0.5)
        loss, _ = step_losses(m, data, q, a, hp)
        loss.backward()
        no_grad = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
        assert not no_grad, no_grad
        # arm T refuses visual inputs
        if arm == "T":
            try:
                m.encode(x, torch.randn(B, T, 512))
                raise AssertionError("arm T accepted visual features")
            except AssertionError as e:
                assert "must not" in str(e)
        # decoder output does not depend on anything but (z, c): same z, c -> same output; change z0 -> changes
        m.eval()
        with torch.no_grad():
            z = torch.randn(1, 32)
            c1 = m.context(v0[:1]) if vis else None
            o1, o2 = m.decode(z, c1), m.decode(z.clone(), c1)
            o3 = m.decode(m.edit(z, z[:, 0] + 1.0), c1)
        assert torch.equal(o1, o2) and not torch.equal(o1, o3)
        ok.append(arm)
        print(f"arm {arm}: shapes OK, edit swaps only z0, decode(z, c) signature OK, all "
              f"{sum(1 for _ in m.parameters())} parameter tensors receive gradient, decoder deterministic in (z, c)")
    # v2 symmetric context: pre-pull trajectory context must ignore post-pull samples (no anchor-scale leakage)
    for vis in (0, 512):
        m = AnchorEditVAE(vis_dim=vis, traj_ctx_dim=16).eval()
        x = torch.randn(3, 50, 7)
        mask = torch.zeros(3, 50, dtype=torch.bool)
        mask[:, :22] = True
        v0 = torch.randn(3, 512) if vis else None
        x2 = x.clone()
        x2[:, 22:] += 5.0 * torch.randn(3, 28, 7)            # change everything from the pull on
        with torch.no_grad():
            c1, c2 = m.context(v0, x, mask), m.context(v0, x2, mask)
            x3 = x.clone()
            x3[:, :22] += 1.0
            c3 = m.context(v0, x3, mask)
        assert c1.shape == (3, 16 + (16 if vis else 0)) and torch.allclose(c1, c2, atol=1e-6) and not torch.allclose(c1, c3)
        print(f"v2 traj-context ({'TV' if vis else 'T'}): shape {tuple(c1.shape)}; invariant to post-pull samples, "
              f"sensitive to pre-pull samples")
    # v2 through the real training path: pre_pull_mask + step_losses, gradients to the context nets
    sys.path.insert(0, os.path.dirname(__file__))
    import numpy as np
    from train_anchor_edit import pre_pull_mask
    for rule in ("strict", "round"):
        Ls = np.array([174, 186, 207, 260])
        mk = pre_pull_mask(Ls, 110, 50, rule)
        tt = np.arange(50)[None] * (Ls[:, None] - 1) / 49
        ceil_last = np.array([np.ceil(tt[i][mk[i]]).max() for i in range(len(Ls))])
        print(f"pre_pull_mask rule {rule}: last kept sample's upper interpolation step {ceil_last.tolist()} "
              f"({'all <= 109' if (ceil_last <= 109).all() else 'touches step 110'})")
    assert (ceil_last >= 0).all()
    for vis in (0, 512):
        m = AnchorEditVAE(vis_dim=vis, traj_ctx_dim=16)
        rows = 8
        Ls = np.array([174, 186, 207, 260] * 2)
        data = PairData(torch.randn(rows, 50, 7), torch.rand(rows), ["a"] * 4 + ["b"] * 4, list(range(rows)),
                        torch.randn(rows, 50, 512) if vis else None, torch.randn(rows, 512) if vis else None,
                        pre_mask=pre_pull_mask(Ls, 110, 50, "strict"))
        q = np.arange(rows)
        a_ = data.anchors_for(q, np.random.default_rng(0), 0.5)
        loss, _ = step_losses(m, data, q, a_, dict(free_bits=0.05, alpha=1.0, beta=4.0, lambda_rank=1.0, lambda_pair=1.0))
        loss.backward()
        no_grad = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
        assert not no_grad, no_grad
        print(f"v2 step_losses ({'TV' if vis else 'T'}): all {sum(1 for _ in m.parameters())} parameter tensors get gradient")
    src = inspect.getsource(model_anchor)
    for bad in ("o_star", "target_openness", "requested"):
        assert bad not in src.split('"""', 2)[-1], f"'{bad}' appears in model code"
    print("no target-openness identifier in model_anchor.py code; checks passed for", ok)


if __name__ == "__main__":
    main()
