import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

torch = pytest.importorskip("torch")

from cosmicweb.losses import DEFAULT_PIXEL_ARCMIN, HybridLoss, PowerSpectrumLoss, build_loss  # noqa: E402
from cosmicweb.metrics import ARCMIN, power_spectrum  # noqa: E402


def smooth_maps(n=3, size=64, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([gaussian_filter(rng.normal(size=(size, size)), 2.0) for _ in range(n)]).astype(np.float32)


@pytest.mark.parametrize("shape", [(64, 64), (256, 256), (48, 64)])
def test_binned_power_matches_the_metric(shape):
    """Same bins and estimator as cosmicweb.metrics, up to the pixel solid angle."""
    x = smooth_maps(size=max(shape))[:, : shape[0], : shape[1]].copy()
    loss = PowerSpectrumLoss()
    p = loss.binned_power(torch.tensor(x)).numpy() * (DEFAULT_PIXEL_ARCMIN * ARCMIN) ** 2
    ref = power_spectrum(x, DEFAULT_PIXEL_ARCMIN)
    np.testing.assert_allclose(p, ref.power, rtol=1e-4)
    np.testing.assert_allclose(loss.bins(shape)["ell"], ref.ell, rtol=1e-10)


def test_zero_for_identical_maps_and_scale_free():
    t = torch.tensor(smooth_maps())
    for form in ("log", "ratio"):
        loss = PowerSpectrumLoss(form=form)
        assert loss(t, t).item() == pytest.approx(0, abs=1e-10)
        assert loss(t * 3, t * 3).item() == pytest.approx(0, abs=1e-10)
    log = PowerSpectrumLoss(form="log", eps=1e-6)
    # a factor 2 in amplitude is a factor 4 in power: (log 4)² in every bin
    assert log(2 * t, t).item() == pytest.approx(np.log(4) ** 2, rel=1e-4)
    assert log(2 * t, t).item() == pytest.approx(log(20 * t, 10 * t).item(), rel=1e-5)
    assert PowerSpectrumLoss(form="ratio")(2 * t, t).item() == pytest.approx(9.0, rel=1e-4)  # (4 − 1)²


def test_penalises_missing_small_scale_power_and_ignores_phase():
    """MSE prefers a smoothed map; the spectrum loss prefers the right amount of structure."""
    t = torch.tensor(smooth_maps(n=4, size=64, seed=1))
    blurred = torch.tensor(np.stack([gaussian_filter(m, 3.0) for m in t.numpy()]))
    shuffled = t[torch.tensor([1, 2, 3, 0])]  # other maps from the same field: wrong pixels, right spectrum
    mse = torch.nn.functional.mse_loss
    ps = PowerSpectrumLoss()
    assert mse(blurred, t) < mse(shuffled, t)
    assert ps(blurred, t) > ps(shuffled, t)


def test_gradients_are_finite_for_a_blank_prediction():
    t = torch.tensor(smooth_maps())
    z = torch.zeros_like(t, requires_grad=True)
    out = HybridLoss(ps_weight=1.0)(z[:, None], t[:, None])
    out.backward()
    assert torch.isfinite(out) and torch.isfinite(z.grad).all()


def test_gradient_matches_finite_differences():
    """Autograd through the FFT and the binning agrees with a central difference (float32 inside)."""
    torch.manual_seed(0)
    t = torch.tensor(smooth_maps(n=1, size=16, seed=3))
    p = (t * 0.7 + 0.01 * torch.randn_like(t)).requires_grad_(True)
    loss = PowerSpectrumLoss(form="log", eps=1e-3)
    g = torch.autograd.grad(loss(p, t), p)[0]
    h = 1e-2
    for i in [(0, 5, 7), (0, 0, 0), (0, 15, 3)]:
        up, dn = p.detach().clone(), p.detach().clone()
        up[i] += h
        dn[i] -= h
        num = (loss(up, t) - loss(dn, t)).item() / (2 * h)
        assert g[i].item() == pytest.approx(num, rel=5e-2, abs=1e-3)


def test_hybrid_weight_zero_is_exactly_mse_and_terms_add_up():
    t = torch.tensor(smooth_maps())[:, None]
    p = 0.5 * t + 0.1
    assert build_loss({"name": "hybrid", "ps_weight": 0})(p, t).item() == torch.nn.functional.mse_loss(p, t).item()
    h = build_loss({"name": "hybrid", "ps_weight": "2.5e-3"})  # YAML overrides arrive as strings
    terms = h.terms(p, t)
    assert h(p, t).item() == pytest.approx(terms["mse"].item() + 2.5e-3 * terms["ps"].item(), rel=1e-6)


def test_ell_range_selects_bins():
    full = PowerSpectrumLoss().bins((256, 256))
    cut = PowerSpectrumLoss(ell_max=5000).bins((256, 256))
    assert len(cut["ell"]) < len(full["ell"]) and cut["ell"].max() <= 5000
    with pytest.raises(ValueError, match="no ℓ bin"):
        PowerSpectrumLoss(ell_min=1e7).bins((64, 64))


@pytest.mark.parametrize("cfg, match", [
    ({"name": "hybrid"}, "needs ps_weight"),
    ({"name": "hybrid", "ps_weight": -1}, "ps_weight"),
    ({"name": "hybrid", "ps_weight": 1, "forms": "log"}, "unknown hybrid loss option"),
    ({"name": "hybrid", "ps_weight": 1, "form": "abs"}, "form must be"),
    ({"name": "hybrid", "ps_weight": "lots"}, "must be float"),
    ({"name": "hybrid", "ps_weight": 1, "form": "log", "eps": 0}, "eps > 0"),
    ({"name": "mse", "ps_weight": 1}, "takes no options"),
    ({"name": "l1"}, "unknown loss"),
])
def test_bad_loss_configs(cfg, match):
    with pytest.raises(ValueError, match=match):
        build_loss(cfg)


def test_training_with_the_hybrid_loss(tmp_path, built):
    """A tiny run trains, logs a val loss that splits into its MSE and spectrum parts, and resumes."""
    from cosmicweb.train import read_run_metrics, train

    from test_train import experiment, run_dir

    cfg = experiment(tmp_path, built, ["train.epochs=2", "loss.name=hybrid", "loss.ps_weight=1e-2"])
    info = train(cfg, device="cpu", verbose=False)
    assert info["stop_reason"] == "completed" and info["best_val_loss"] > 0
    rows = read_run_metrics(run_dir(cfg))
    assert len(rows) == 2
    for r in rows:
        assert r["val_ps"] is not None and r["val_ps"] > 0
        assert r["val_loss"] == pytest.approx(r["val_mse"] + 1e-2 * r["val_ps"], rel=1e-4)
    with pytest.raises(ValueError, match="cannot resume"):  # a different weight is a different experiment
        train(experiment(tmp_path, built, ["train.epochs=3", "loss.name=hybrid", "loss.ps_weight=1e-1"]),
              resume=True, device="cpu", verbose=False)
