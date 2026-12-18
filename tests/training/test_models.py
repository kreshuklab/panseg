import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from panseg.functionals.model_geometry.layers import ordered_ops
from panseg.functionals.training import model as model_module
from panseg.functionals.training.embeddings import embeddings_to_affinities
from panseg.functionals.training.model import (
    InterpolateUpsampling,
    SpocoNet,
    UNet2D,
)
from tests.conftest import IS_CUDA_AVAILABLE, requires_cuda


def _forward_with_final_conv_output(model, x) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(forward output, output of the final 1x1 conv)`` for `x`."""
    captured: dict[str, torch.Tensor] = {}
    handle = model.final_conv.register_forward_hook(
        lambda module, inputs, output: captured.setdefault("logits", output)
    )
    try:
        with torch.no_grad():
            y = model(x)
    finally:
        handle.remove()
    return y, captured["logits"]


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="Cuda is not available")
class TestModelPrediction:
    def test_UNet2D(self):
        torch.manual_seed(0)
        model = UNet2D(in_channels=3, out_channels=1)
        model.eval()
        x = torch.randn(4, 3, 260, 260)
        y, logits = _forward_with_final_conv_output(model, x)
        assert y.shape == (4, 1, 260, 260)
        # forward() returns the final conv's logits unchanged in eval mode too:
        # nothing (in particular no activation) is applied after it
        assert torch.equal(y, logits)

    def test_SpocoNet(self):
        model = SpocoNet.from_unet_params(
            in_channels=1, out_channels=8, f_maps=[16, 32, 64, 128, 256]
        )
        model.eval()
        x1 = torch.randn(4, 1, 260, 260)
        x2 = torch.rand(4, 1, 260, 260)
        y1, y2 = model(x1, x2)
        assert y1.shape == (4, 8, 260, 260)
        assert y2.shape == (4, 8, 260, 260)

    def test_embeddings_to_affinities(self):
        x = torch.randn(4, 8, 128, 128)
        offsets = [[-1, 0], [0, -1]]
        delta = 0.5
        affs = embeddings_to_affinities(x, offsets, delta)
        assert affs.shape == (4, 2, 128, 128)
        assert torch.all(affs >= 0) and torch.all(affs <= 1)


class TestOutputContract:
    """`forward()` returns logits in every mode; `predict()` returns probabilities."""

    @staticmethod
    def _model(final_sigmoid: bool, out_channels: int = 1, **kwargs) -> UNet2D:
        # "gcr" (GroupNorm) has no mode-dependent state, unlike BatchNorm or
        # Dropout. The train/eval outputs of these fixtures are therefore equal
        # by construction; that equality only pins that the contract does not
        # depend on the mode, not a general train/eval equivalence.
        torch.manual_seed(0)
        return UNet2D(
            in_channels=3,
            out_channels=out_channels,
            final_sigmoid=final_sigmoid,
            f_maps=(8, 16),
            layer_order="gcr",
            **kwargs,
        )

    def test_forward_returns_logits_in_train_and_eval_mode(self):
        torch.manual_seed(1)
        x = torch.randn(2, 3, 32, 32)
        model = self._model(final_sigmoid=True)
        with torch.no_grad():
            model.train()
            train_out = model(x)
            train_probs = model.predict(x)
            model.eval()
            eval_out = model(x)
            eval_probs = model.predict(x)

        # the real contract, asserted in each mode: predict() is
        # activate(forward()), and forward() returns logits, not probabilities
        # (sigmoid outputs would be strictly positive)
        torch.testing.assert_close(train_probs, model.activate(train_out))
        torch.testing.assert_close(eval_probs, model.activate(eval_out))
        assert (train_out < 0).any()
        assert (eval_out < 0).any()

        # "gcr" (GroupNorm) carries no mode-dependent state, so the values
        # happen to be identical here; this is not a general claim that
        # forward() is mode-invariant for every architecture
        assert torch.equal(train_out, eval_out)

    def test_predict_returns_probabilities(self):
        torch.manual_seed(1)
        x = torch.randn(2, 3, 32, 32)
        model = self._model(final_sigmoid=True)
        with torch.no_grad():
            model.eval()
            logits = model(x)
            probs = model.predict(x)

            assert probs.shape == logits.shape
            assert (probs >= 0).all() and (probs <= 1).all()
            torch.testing.assert_close(probs, torch.sigmoid(logits))
            torch.testing.assert_close(probs, model.activate(logits))

            # the contract holds in train mode too; with "gcr" (GroupNorm) the
            # values themselves cannot change between modes
            model.train()
            assert torch.equal(model.predict(x), probs)

    def test_predict_applies_softmax_when_configured(self):
        torch.manual_seed(1)
        x = torch.randn(2, 3, 32, 32)
        model = self._model(final_sigmoid=False, out_channels=2)
        with torch.no_grad():
            model.eval()
            logits = model(x)
            probs = model.predict(x)

        torch.testing.assert_close(probs, torch.softmax(logits, dim=1))

    def test_predict_is_a_no_op_for_regression_models(self):
        torch.manual_seed(1)
        x = torch.randn(2, 3, 32, 32)
        model = self._model(final_sigmoid=True, is_segmentation=False)
        with torch.no_grad():
            model.eval()
            assert torch.equal(model.predict(x), model(x))


def test_unet2d_forward_with_batch_renorm():
    model = UNet2D(1, 1, f_maps=(8, 16), layer_order="ncr")
    x = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        model.train()
        assert model(x).shape == (2, 1, 32, 32)
        model.eval()
        assert model(x).shape == (2, 1, 32, 32)


def test_batch_renorm_is_transparent_to_model_geometry():
    """Normalisation is childless and spatial-attribute-free: no replay rule."""
    renorm = UNet2D(1, 1, f_maps=(8, 16), layer_order="ncr")
    conv_only = UNet2D(1, 1, f_maps=(8, 16), layer_order="cr")
    assert ordered_ops(renorm) == ordered_ops(conv_only)


def _tensor_stub(shape, is_cuda=True):
    """What `_should_split_channels` reads of a tensor, so it runs without a GPU."""
    return SimpleNamespace(is_cuda=is_cuda, ndim=len(shape), shape=torch.Size(shape))


class TestLargeUpsampling:
    """Large nearest 3D upsampling on CUDA runs the channels as batch items."""

    @pytest.mark.parametrize("mode", ["nearest", "nearest-exact"])
    def test_split_interpolates_each_channel_alone(self, mocker, mode):
        mocker.patch.object(model_module, "_should_split_channels", return_value=True)
        x = torch.randn(2, 6, 3, 4, 5, requires_grad=True)
        size = (5, 8, 9)
        expected = F.interpolate(x, size=size, mode=mode)
        grad_out = torch.randn_like(expected)
        (expected_grad,) = torch.autograd.grad(expected, x, grad_out)
        interpolate = mocker.spy(F, "interpolate")
        out = InterpolateUpsampling._interpolate(x, size, mode)
        assert interpolate.call_args.args[0].shape == (12, 1, 3, 4, 5)
        assert torch.equal(out, expected)
        (grad,) = torch.autograd.grad(out, x, grad_out)
        assert torch.equal(grad, expected_grad)

    @pytest.mark.parametrize(
        ("shape", "mode", "is_cuda", "split"),
        [
            ((2, 6, 3, 4, 5), "nearest", True, True),
            ((2, 6, 3, 4, 5), "nearest-exact", True, True),
            ((2, 6, 3, 4, 5), "trilinear", True, False),
            ((2, 6, 4, 5), "nearest", True, False),
            ((2, 6, 3, 4, 5), "nearest", False, False),
        ],
    )
    def test_only_cuda_nearest_3d_is_split(
        self, monkeypatch, shape, mode, is_cuda, split
    ):
        monkeypatch.setattr(model_module, "MAX_UPSAMPLE_ELEMENTS", 0)
        x = _tensor_stub(shape, is_cuda)
        size = tuple(2 * s for s in shape[2:])
        assert model_module._should_split_channels(x, size, mode) is split

    def test_split_from_either_threshold(self, monkeypatch):
        x = _tensor_stub((2, 6, 3, 4, 5))
        size = (6, 8, 10)
        voxels = math.prod(size)
        elements = x.shape[1] * voxels

        def splits(min_voxels, max_elements):
            monkeypatch.setattr(model_module, "SPLIT_UPSAMPLE_VOXELS", min_voxels)
            monkeypatch.setattr(model_module, "MAX_UPSAMPLE_ELEMENTS", max_elements)
            return model_module._should_split_channels(x, size, "nearest")

        assert not splits(voxels + 1, elements + 1)
        assert splits(voxels, elements + 1)  # for speed
        assert splits(voxels + 1, elements)  # against the overflow

    @requires_cuda
    @pytest.mark.parametrize(
        "shape",
        [
            (1, 32, 255, 273, 241),  # 2**32 - 256: plain interpolation raises
            (1, 32, 256, 256, 256),  # exactly 2**32: plain interpolation raises
            (1, 64, 204, 204, 204),  # just above: plain interpolation is wrong
        ],
    )
    def test_large_cuda_output_is_complete(self, monkeypatch, shape):
        # Split for the overflow alone, not for speed
        monkeypatch.setattr(model_module, "SPLIT_UPSAMPLE_VOXELS", math.inf)
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        if free < 5 * 2**30:  # the peak is 4.63 GiB
            pytest.skip(f"Needs 5 GiB of free GPU memory, has {free / 2**30:.1f} GiB")
        # Each channel holds its own nonzero value: unwritten output keeps what the
        # memory held before, such as zeros or the previous case's output.
        values = torch.arange(1, shape[1] + 1, dtype=torch.uint8, device="cuda")
        x = values.view(-1, 1, 1, 1).expand(shape).contiguous()
        size = torch.Size(2 * s for s in shape[2:])
        out = InterpolateUpsampling._interpolate(x, size, "nearest")
        assert out.shape == (*shape[:2], *size)
        assert all(bool((out[0, c] == value).all()) for c, value in enumerate(values))
        del x, out
        torch.cuda.empty_cache()
