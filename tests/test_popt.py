"""Exercise PopT preprocessing without BrainTreebank or model weights."""

import argparse
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import signal

os.environ.setdefault("ROOT_DIR_BRAINTREEBANK", "/tmp")
from examples import eval_popt as runner, popt


def options(*flags):
    parser = argparse.ArgumentParser()
    runner.add_preprocess_arguments(parser)
    return runner.preprocess_parameters(parser.parse_args(flags))


def test_april_defaults():
    params = options()
    assert params["zscore"] == "global"
    popt.validate_preprocess(params, 646)
    x = np.random.default_rng(42).normal(size=(4, 2048)).astype(np.float32)
    indices = popt.laplacian_indices(["X1", "A1", "A2", "A3"])
    actual = popt.preprocess_window(x, indices, params)
    for hz in range(60, 361, 60):
        x = signal.lfilter(*signal.iirnotch(hz, 30, fs=2048), x)
    _, a, b, c = torch.from_numpy(x.astype(np.float32))
    ref = torch.stack([a - b, b - (a + c) / 2, c - b])
    z = torch.stft(ref, 512, hop_length=128, window=torch.hann_window(512), return_complex=True)
    np.testing.assert_array_equal(actual, z[:, :38].abs().transpose(1, 2))


def test_learning_rates():
    rates = list(runner.learning_rates())
    assert len(rates) == 1000 and rates[0] == (0, 0)
    assert rates[25] == rates[34] == (5e-5, 5e-4)
    assert rates[35] == (5e-5 * 0.99, 5e-4 * 0.99)


@pytest.mark.parametrize("cross_subject, axes", [(False, (0, 2)), (True, (0, 1))])
def test_training_statistics(cross_subject, axes):
    x = np.random.default_rng(1).normal(size=(4, 3, 17, 38))
    mean, std = popt.fit_statistics(x, cross_subject)
    np.testing.assert_allclose(mean, x.mean(axes, keepdims=True)[0], rtol=1e-6)
    np.testing.assert_allclose(std, x.std(axes, keepdims=True)[0], rtol=1e-6)
    assert np.all(popt.fit_statistics(np.ones_like(x), cross_subject)[1] == np.float32(1e-8))


def test_per_window_and_contact_order():
    class Windows(list):
        subject = SimpleNamespace(electrode_ids={"A1": 0, "A2": 1})
        electrode_labels = ["A2", "A1"]
        electrode_coordinates = torch.tensor([[4, 5, 6], [1, 2, 3]])

    params = options("--preprocess.type", "none", "--preprocess.zscore", "per-window")
    fold = {}
    for i, part in enumerate(("train", "val", "test")):
        data = torch.tensor([[3.0, 3.0], [1.0, 5.0]]) + 10 * i
        fold[part + "_dataset"] = Windows([{"data": data, "label": 0}])
    for loader, lip in runner.prepare_fold(fold, 0, True, True, params).values():
        assert lip.tolist() == [[1, 3, 2], [4, 6, 5]]
        assert loader.dataset.tensors[0].flatten().tolist() == [-1, 1, 0, 0]


@pytest.mark.parametrize("stage", ["stft_absangle", "stft_realimag"])
def test_reject_complex_stft(stage):
    params = options("--preprocess.type", f"laplacian-{stage}-projection")
    with pytest.raises(ValueError, match="stft_abs"):
        popt.validate_preprocess(params, 192)


@pytest.mark.parametrize("method", ["pca", "random"])
def test_custom_pipeline(method):
    params = options(
        "--preprocess.type=downsample_500-stft_abs-projection",
        "--preprocess.stft.window=boxcar",
        "--preprocess.stft.nperseg=100",
        "--preprocess.stft.poverlap=0.5",
        "--preprocess.stft.min_frequency=5",
        "--preprocess.stft.max_frequency=15",
        "--preprocess.projection.dim=4",
        f"--preprocess.projection.method={method}",
    )
    x = np.random.default_rng(0).normal(size=(10, 2048)).astype(np.float32)
    tokens = popt.preprocess_window(x, None, params)
    assert tokens.shape == (10, 11, 3)
    project = runner.fit_projection(tokens[:8].reshape(8, -1), params["projection"])
    assert project(tokens[8:].reshape(2, -1)).shape == (2, 4)
    popt.validate_preprocess(params, 4)
    with pytest.raises(ValueError, match="4.*646"):
        popt.validate_preprocess(params, 646)
