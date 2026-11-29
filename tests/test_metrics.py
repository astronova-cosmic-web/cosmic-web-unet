import numpy as np
import pytest
import torch
from scipy import ndimage

from cosmicweb.metrics import (ARCMIN, MapEvaluator, cross_power_spectrum, default_ell_bins, default_peak_edges,
                               evaluate_maps, find_peaks, peak_border, peak_counts, power_spectrum, rmse, smooth, ssim)

PIX = 3.5 * 60 / 512  # arcmin, the dataset's pixel size


def grf(n, slope, rng, size=128):
    """Periodic Gaussian random fields with P(ℓ) ∝ ℓ^slope, shape (n, size, size)."""
    ky, kx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
    k = np.hypot(ky, kx)
    amp = np.zeros_like(k)
    amp[k > 0] = k[k > 0] ** (slope / 2)
    f = np.fft.fft2(rng.standard_normal((n, size, size))) * amp
    return np.fft.ifft2(f).real


# --- RMSE -------------------------------------------------------------------------

def test_rmse_per_map_and_weighted():
    t = np.zeros((2, 4, 4))
    p = t.copy()
    p[0] += 2.0
    p[1, :2] += 1.0  # half the pixels off by 1
    np.testing.assert_allclose(rmse(p, t), [2.0, np.sqrt(0.5)])
    w = np.zeros((4, 4))
    w[:2] = 1
    np.testing.assert_allclose(rmse(p, t, weight=w), [2.0, 1.0])
    np.testing.assert_allclose(rmse(p, t, weight=1 - w), [2.0, 0.0])
    with pytest.raises(ValueError, match="zero everywhere"):
        rmse(p, t, weight=np.zeros((4, 4)))
    with pytest.raises(ValueError, match="shapes differ"):
        rmse(p, t[:1])


# --- SSIM -------------------------------------------------------------------------

def test_ssim_matches_scikit_image():
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(0)
    t = grf(3, -2.0, rng, size=64)
    p = t + 0.5 * t.std() * rng.standard_normal(t.shape)
    for dr in (None, 0.7):
        ours = ssim(p, t, data_range=dr)
        ref = [structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                                     data_range=dr if dr is not None else b.max() - b.min())
               for a, b in zip(p, t)]
        np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12)
    assert ours.shape == (3,)


def test_ssim_is_one_for_a_perfect_map_and_drops_with_noise():
    rng = np.random.default_rng(1)
    t = grf(1, -2.0, rng, size=64)[0]
    assert ssim(t, t) == pytest.approx(1.0)
    noisy = [ssim(t + s * t.std() * rng.standard_normal(t.shape), t) for s in (0.1, 0.5, 2.0)]
    assert noisy[0] > noisy[1] > noisy[2]
    with pytest.raises(ValueError, match="at least 11"):
        ssim(np.zeros((8, 8)), np.ones((8, 8)))
    with pytest.raises(ValueError, match="positive"):
        ssim(t, np.zeros_like(t))


# --- Power spectrum ----------------------------------------------------------------

def test_default_ell_bins_span_fundamental_to_nyquist():
    e = default_ell_bins((512, 512), PIX)
    assert len(e) == 21
    assert e[0] == pytest.approx(2 * np.pi / np.deg2rad(3.5))  # ≈ 102.9
    assert e[-1] == pytest.approx(np.pi / (PIX * ARCMIN))       # ≈ 26,331
    assert len(default_ell_bins((256, 256), PIX)) == 21           # no empty bins for 256² tiles either
    small = default_ell_bins((64, 64), PIX)                       # small maps: empty low-ℓ bins are merged
    assert len(small) < 21 and small[0] == pytest.approx(8 * e[0]) and small[-1] == pytest.approx(e[-1])
    power_spectrum(np.zeros((64, 64)), PIX, ell_bins=small)


def test_white_noise_spectrum_is_sigma2_times_pixel_area():
    rng = np.random.default_rng(2)
    sigma = 0.3
    s = power_spectrum(sigma * rng.standard_normal((8, 256, 256)), PIX)
    expected = sigma**2 * (PIX * ARCMIN) ** 2
    mean = s.power.mean(axis=0)
    assert s.power.shape == (8, 20)
    big = s.n_modes >= 200
    np.testing.assert_allclose(mean[big] / expected, 1.0, atol=0.06)
    assert np.average(mean / expected, weights=s.n_modes) == pytest.approx(1.0, abs=0.01)
    assert np.all(np.diff(s.ell) > 0) and s.n_modes.sum() > 0


def test_power_law_slope_is_recovered():
    rng = np.random.default_rng(3)
    s = power_spectrum(grf(4, -2.5, rng), PIX)
    good = s.n_modes >= 20
    slope = np.polyfit(np.log(s.ell[good]), np.log(s.power.mean(axis=0)[good]), 1)[0]
    assert slope == pytest.approx(-2.5, abs=0.1)


def test_cross_spectrum():
    rng = np.random.default_rng(4)
    a, b = grf(2, -2.0, rng), grf(2, -2.0, rng)
    np.testing.assert_allclose(cross_power_spectrum(a, a, PIX).power, power_spectrum(a, PIX).power, rtol=1e-12)
    pa, pb = power_spectrum(a, PIX).power, power_spectrum(b, PIX).power
    r = cross_power_spectrum(a, b, PIX).power.mean(0) / np.sqrt(pa.mean(0) * pb.mean(0))
    assert np.abs(r).mean() < 0.15  # independent fields
    with pytest.raises(ValueError, match="no modes"):
        power_spectrum(a, PIX, ell_bins=np.geomspace(100, 120, 5))
    with pytest.raises(ValueError, match="shapes differ"):
        cross_power_spectrum(a, b[:1], PIX)


def test_metrics_accept_torch_tensors():
    rng = np.random.default_rng(5)
    t = grf(2, -2.0, rng, size=32)
    p = t + 0.1 * rng.standard_normal(t.shape)
    tp, tt = torch.from_numpy(p).float(), torch.from_numpy(t).float()
    np.testing.assert_allclose(rmse(tp, tt), rmse(p, t), rtol=1e-5)
    np.testing.assert_allclose(power_spectrum(tt, PIX).power, power_spectrum(t, PIX).power, rtol=1e-5)


# --- Peaks ----------------------------------------------------------------------

def bumps(size=64):
    y, x = np.mgrid[:size, :size]
    m = 0.05 * np.exp(-((y - 20) ** 2 + (x - 20) ** 2) / 8) + 0.02 * np.exp(-((y - 44) ** 2 + (x - 40) ** 2) / 8)
    return m - 0.03 * np.exp(-((y - 44) ** 2 + (x - 12) ** 2) / 8)  # and one trough


def test_find_peaks_and_minima():
    m = bumps()
    assert set(map(tuple, np.argwhere(find_peaks(m)))) == {(20, 20), (44, 40)}
    assert set(map(tuple, np.argwhere(find_peaks(m, minima=True)))) == {(44, 12)}
    assert not find_peaks(m, border=21)[20, 20]
    flat = np.zeros((8, 8))
    assert not find_peaks(flat).any()  # a plateau has no strict maximum
    with pytest.raises(ValueError):
        find_peaks(m, border=0)


def test_peak_counts_bin_the_peak_heights():
    m = np.stack([bumps(), -bumps()])
    edges = np.array([-0.1, -0.04, 0.0, 0.025, 0.1])
    c = peak_counts(m, edges, PIX)
    assert c.shape == (2, 4)
    np.testing.assert_array_equal(c[0], [0, 0, 1, 1])  # peaks at κ = 0.02 and 0.05
    np.testing.assert_array_equal(c[1], [0, 0, 0, 1])  # -bumps: the trough becomes a peak at +0.03
    np.testing.assert_array_equal(peak_counts(m[0], edges, PIX, minima=True), [0, 1, 0, 0])  # trough at -0.03


def test_smoothing_removes_noise_peaks():
    rng = np.random.default_rng(6)
    noise = rng.standard_normal((128, 128))
    edges = np.array([-10.0, 10.0])
    raw = peak_counts(noise, edges, PIX)[0]
    smoothed = peak_counts(noise, edges, PIX, smoothing_arcmin=1.0)[0]
    assert smoothed < raw / 5
    assert peak_border(PIX, 2.0) == 1 + int(np.ceil(3 * 2.0 / PIX))
    np.testing.assert_allclose(smooth(noise, PIX, 0.0), noise)
    np.testing.assert_allclose(smooth(noise, PIX, 1.0), ndimage.gaussian_filter(noise, 1.0 / PIX, mode="reflect"))


# --- Evaluation ----------------------------------------------------------------------

def test_perfect_prediction_scores_perfectly():
    rng = np.random.default_rng(7)
    t = 0.01 * grf(3, -2.0, rng)
    s = evaluate_maps(t, t, PIX)["summary"]
    assert s["rmse"] == 0 and s["ssim"] == pytest.approx(1.0)
    assert s["ps_rel_err"] == pytest.approx(0, abs=1e-12) and s["r_mean"] == pytest.approx(1.0)
    assert s["peaks_rel_err"] == 0 and s["minima_rel_err"] == 0 and s["n_maps"] == 3


def test_a_smoothed_prediction_loses_small_scale_power_and_peaks():
    """What an MSE-trained network tends to do: smooth the map."""
    rng = np.random.default_rng(8)
    t = 0.01 * grf(4, -1.5, rng)
    blurred = ndimage.gaussian_filter(t, (0, 2, 2))
    res = evaluate_maps(blurred, t, PIX, smoothing_arcmin=0.5)
    ratio = res["ps_ratio"]
    assert ratio[-1] < 0.1 < 0.9 < ratio[0]           # small scales suppressed, large kept
    assert res["r_ell"][0] > 0.99                     # still well correlated on large scales
    assert res["peaks_pred"].sum() < res["peaks_true"].sum()
    assert res["summary"]["rmse"] > 0 and res["summary"]["ssim"] < 1


def test_minima_use_mirrored_bins():
    """Minima sit below zero: the default bins (ν = −6 … 2) catch the deep ones that ν = −2 … 6 would drop."""
    rng = np.random.default_rng(10)
    t = 0.01 * grf(3, -2.0, rng)
    res = evaluate_maps(t, t, PIX)
    np.testing.assert_allclose(res["minima_edges"], -res["peak_edges"][::-1])
    deep = res["minima_true"][res["minima_edges"][1:] <= res["peak_edges"][0]].sum()  # below ν = −2
    assert deep > 0
    s = smooth(t, PIX, 2.0)
    b = peak_border(PIX, 2.0)
    found = find_peaks(s, b, minima=True)
    assert res["minima_true"].sum() == pytest.approx(found.sum() / len(t))  # every minimum binned


def test_batched_updates_match_a_single_pass():
    rng = np.random.default_rng(9)
    t = 0.01 * grf(4, -2.0, rng)
    p = t + 0.003 * rng.standard_normal(t.shape)
    edges = default_peak_edges(t, PIX)
    one = MapEvaluator(PIX, t.shape[-2:], edges)
    one.update(p, t)
    two = MapEvaluator(PIX, t.shape[-2:], edges)
    two.update(p[:1], t[:1])
    two.update(torch.from_numpy(p[1:]), torch.from_numpy(t[1:]))
    a, b = one.result(), two.result()
    for k in ("rmse", "ssim", "p_true", "p_pred", "p_cross", "peaks_true", "peaks_pred", "minima_pred"):
        np.testing.assert_allclose(a[k], b[k], rtol=1e-12, err_msg=k)
    assert a["summary"] == pytest.approx(b["summary"])
    with pytest.raises(ValueError, match="expected"):
        one.update(p[:, :64], t[:, :64])
    with pytest.raises(ValueError, match="no maps"):
        MapEvaluator(PIX, (128, 128), edges).result()
