"""Batch Renormalization (`n` in `layer_order`), checked against BatchNorm.

In the unclipped regime (`rmax == 1`, `dmax == 0`, which is where the anneal
starts) the layer must be numerically identical to `nn.BatchNorm`: same
output, same running statistics, same state-dict keys. Everything else here
pins the clipping and the inference path.
"""

import copy
import io

import pytest
import torch
from torch import nn

from panseg.functionals.training.model import (
    BatchRenorm2d,
    BatchRenorm3d,
    UNet2D,
    UNet3D,
    create_conv,
)

_LAYERS = [
    pytest.param(BatchRenorm2d, nn.BatchNorm2d, (2, 3, 7, 8), id="2d"),
    pytest.param(BatchRenorm3d, nn.BatchNorm3d, (2, 3, 4, 5, 6), id="3d"),
]
_SHAPES = [
    pytest.param(BatchRenorm2d, (2, 3, 7, 8), id="2d"),
    pytest.param(BatchRenorm3d, (2, 3, 4, 5, 6), id="3d"),
]


def _pair(renorm_cls, norm_cls, num_features=3, **kwargs):
    return renorm_cls(num_features, **kwargs), norm_cls(num_features, **kwargs)


@pytest.mark.parametrize(("renorm_cls", "norm_cls", "shape"), _LAYERS)
def test_zero_updates_mean_plain_batchnorm(renorm_cls, norm_cls, shape):
    renorm, _ = _pair(renorm_cls, norm_cls)
    assert renorm.rmax == 1.0
    assert renorm.dmax == 0.0


@pytest.mark.parametrize(
    ("updates", "expected_rmax", "expected_dmax"),
    [
        (0, 1.0, 0.0),  # clamped from below
        (1999, 1.0, 0.0),  # below the start of the anneal
        (2000, 1.0, 0.0),  # anneal starts here
        (2500, 2.0, 2.5),  # halfway through
        (3000, 3.0, 5.0),  # anneal ends here
        (10**6, 3.0, 5.0),  # capped
    ],
)
def test_bounds_anneal_linearly_and_saturate(updates, expected_rmax, expected_dmax):
    renorm = BatchRenorm2d(1)
    renorm.num_batches_tracked.fill_(updates)
    assert renorm.rmax.item() == pytest.approx(expected_rmax)
    assert renorm.dmax.item() == pytest.approx(expected_dmax)


@pytest.mark.parametrize(("renorm_cls", "norm_cls", "shape"), _LAYERS)
def test_first_update_matches_batchnorm(renorm_cls, norm_cls, shape):
    torch.manual_seed(0)
    renorm, norm = _pair(renorm_cls, norm_cls)
    renorm.train()
    norm.train()
    x = torch.randn(*shape)

    torch.testing.assert_close(renorm(x), norm(x))
    torch.testing.assert_close(renorm.running_mean, norm.running_mean)
    torch.testing.assert_close(renorm.running_var, norm.running_var)
    assert renorm.num_batches_tracked == norm.num_batches_tracked


@pytest.mark.parametrize(("renorm_cls", "norm_cls", "shape"), _LAYERS)
def test_running_stats_match_batchnorm_across_updates(renorm_cls, norm_cls, shape):
    torch.manual_seed(0)
    renorm, norm = _pair(renorm_cls, norm_cls)
    renorm.train()
    norm.train()
    batches = [torch.randn(*shape) for _ in range(5)]

    for x in batches:
        torch.testing.assert_close(renorm(x), norm(x))

    torch.testing.assert_close(renorm.running_mean, norm.running_mean)
    # BatchNorm updates `running_var` with the *unbiased* variance estimate
    torch.testing.assert_close(renorm.running_var, norm.running_var)
    assert renorm.num_batches_tracked == norm.num_batches_tracked == 5

    renorm.eval()
    norm.eval()
    torch.testing.assert_close(renorm(batches[0]), norm(batches[0]))


@pytest.mark.parametrize(("renorm_cls", "norm_cls", "shape"), _LAYERS)
def test_momentum_none_matches_batchnorm(renorm_cls, norm_cls, shape):
    torch.manual_seed(0)
    renorm, norm = _pair(renorm_cls, norm_cls, momentum=None)
    renorm.train()
    norm.train()

    for _ in range(3):
        x = torch.randn(*shape)
        torch.testing.assert_close(renorm(x), norm(x))

    torch.testing.assert_close(renorm.running_mean, norm.running_mean)
    torch.testing.assert_close(renorm.running_var, norm.running_var)


@pytest.mark.parametrize(("renorm_cls", "norm_cls", "shape"), _LAYERS)
def test_without_running_stats_matches_batchnorm(renorm_cls, norm_cls, shape):
    torch.manual_seed(0)
    renorm, norm = _pair(renorm_cls, norm_cls, track_running_stats=False)
    x = torch.randn(*shape)

    renorm.train()
    norm.train()
    torch.testing.assert_close(renorm(x), norm(x))

    renorm.eval()
    norm.eval()
    torch.testing.assert_close(renorm(x), norm(x))


@pytest.mark.parametrize(("renorm_cls", "norm_cls", "shape"), _LAYERS)
def test_bfloat16_input_keeps_buffers_float32(renorm_cls, norm_cls, shape):
    renorm, _ = _pair(renorm_cls, norm_cls)
    renorm.train()
    x = torch.randn(*shape, dtype=torch.bfloat16)

    y = renorm(x)

    assert y.dtype == torch.bfloat16
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert renorm.running_mean.dtype == torch.float32
    assert renorm.running_var.dtype == torch.float32


def test_clipping_limits_scale_and_shift():
    torch.manual_seed(0)
    renorm = BatchRenorm2d(2)
    renorm.train()
    # beyond the caps: rmax == 3, dmax == 5
    renorm.num_batches_tracked.fill_(10**6)
    renorm.running_mean.fill_(0.0)
    renorm.running_var.fill_(1.0)

    # one channel is shifted and scaled up, the other down; both deviations
    # would exceed the bounds without clipping
    x = torch.empty(2, 2, 4, 4)
    x[:, 0] = torch.randn(2, 4, 4) * 5 + 10
    x[:, 1] = torch.randn(2, 4, 4) * 0.25 - 10

    dims = (0, 2, 3)
    mean = x.mean(dims)
    var = x.var(dims, unbiased=False)
    std = torch.sqrt(var + renorm.eps)
    unclipped_r = std / torch.sqrt(renorm.running_var + renorm.eps)
    unclipped_d = (mean - renorm.running_mean) / torch.sqrt(
        renorm.running_var + renorm.eps
    )
    assert (unclipped_r > renorm.rmax).any()
    assert (unclipped_r < 1 / renorm.rmax).any()
    assert (unclipped_d.abs() > renorm.dmax).any()

    clipped_r = unclipped_r.clamp(1.0 / renorm.rmax, renorm.rmax)
    clipped_d = unclipped_d.clamp(-renorm.dmax, renorm.dmax)
    expected = (
        (x - mean.reshape(1, -1, 1, 1)) / std.reshape(1, -1, 1, 1)
    ) * clipped_r.reshape(1, -1, 1, 1) + clipped_d.reshape(1, -1, 1, 1)

    y = renorm(x)
    torch.testing.assert_close(y, expected)
    # and clipping is what makes the difference to plain BatchNorm here
    unclipped = (x - mean.reshape(1, -1, 1, 1)) / std.reshape(1, -1, 1, 1)
    assert not torch.allclose(y, unclipped)


def test_backward_through_clipped_normalization():
    renorm = BatchRenorm2d(3)
    renorm.train()
    renorm.num_batches_tracked.fill_(10**6)
    x = torch.randn(2, 3, 8, 8, requires_grad=True)

    renorm(x).square().mean().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in renorm.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_state_dict_is_interchangeable_with_batchnorm():
    batchnorm = UNet2D(1, 1, f_maps=(8, 16), layer_order="bcr")
    renorm = UNet2D(1, 1, f_maps=(8, 16), layer_order="ncr")

    # `n` is installed under the same attribute name as `b`, so checkpoints
    # (and thus fine-tuning) move between the two without key remapping
    assert set(renorm.state_dict()) == set(batchnorm.state_dict())
    renorm.load_state_dict(batchnorm.state_dict())
    batchnorm.load_state_dict(renorm.state_dict())


def test_create_conv_uses_batchnorm_attribute_name():
    modules = dict(create_conv(1, 2, 3, "ncr", num_groups=8, padding=1, is3d=True))
    assert isinstance(modules["batchnorm"], BatchRenorm3d)
    assert modules["batchnorm"].num_features == 1  # before the conv
    assert modules["conv"].bias is None

    modules = dict(create_conv(1, 5, 3, "crn", num_groups=8, padding=1, is3d=False))
    assert isinstance(modules["batchnorm"], BatchRenorm2d)
    assert modules["batchnorm"].num_features == 5  # after the conv


def _manual_batch_renorm(layer, x):
    """The hand-written normalization the folded `F.batch_norm` path replaces.

    Mirrors the previous implementation (mean/var, clipped `r`/`d`, `addcmul`,
    explicit running-stat update) and mutates `layer` exactly like a forward
    pass does, so it can be compared against a fresh `BatchRenorm` instance.
    """
    layer._check_input_dim(x)
    dtype = x.dtype
    dims = (0,) + tuple(range(2, x.dim()))
    shape = (1, -1) + (1,) * (x.dim() - 2)

    if layer.training and layer.track_running_stats:
        batch_mean = x.mean(dims)
        batch_var = x.var(dims, unbiased=False)
        num_samples = x.numel() // x.shape[1]

        r = torch.sqrt(
            (batch_var.detach() + layer.eps) / (layer.running_var + layer.eps)
        ).clamp(1.0 / layer.rmax, layer.rmax)
        d = (
            (batch_mean.detach() - layer.running_mean)
            / torch.sqrt(layer.running_var + layer.eps)
        ).clamp(-layer.dmax, layer.dmax)

        scale = r / torch.sqrt(batch_var + layer.eps)
        x = torch.addcmul(
            d.reshape(shape),
            x - batch_mean.reshape(shape),
            scale.reshape(shape),
        )

        unbiased_var = (
            batch_var.detach() * (num_samples / (num_samples - 1))
            if num_samples > 1
            else batch_var
        )
        momentum = layer.momentum
        if momentum is None:
            momentum = 1.0 / float(layer.num_batches_tracked + 1)
        layer.num_batches_tracked.add_(1)
        layer.running_mean.mul_(1 - momentum).add_(
            batch_mean.detach().to(dtype=layer.running_mean.dtype), alpha=momentum
        )
        layer.running_var.mul_(1 - momentum).add_(
            unbiased_var.to(dtype=layer.running_var.dtype), alpha=momentum
        )
    elif not layer.training and layer.running_mean is not None:
        x = (x - layer.running_mean.reshape(shape)) / torch.sqrt(
            layer.running_var.reshape(shape) + layer.eps
        )
    else:
        batch_mean = x.mean(dims)
        batch_var = x.var(dims, unbiased=False)
        x = (x - batch_mean.reshape(shape)) / torch.sqrt(
            batch_var.reshape(shape) + layer.eps
        )

    if layer.affine:
        x = x * layer.weight.reshape(shape) + layer.bias.reshape(shape)
    return x.to(dtype)


def _reference_pair(renorm_cls, shape, *, updates=None, **kwargs):
    """A `BatchRenorm` and a clone that share nontrivial init and running stats.

    The clone is advanced by `_manual_batch_renorm`; the original must match it
    without sharing the same update code.
    """
    torch.manual_seed(0)
    folded = renorm_cls(shape[1], **kwargs)
    folded.train()
    with torch.no_grad():
        if folded.weight is not None:
            folded.weight.copy_(torch.randn(shape[1]))
            folded.bias.copy_(torch.randn(shape[1]))
        if folded.running_mean is not None:
            folded.running_mean.copy_(torch.randn(shape[1]))
            folded.running_var.copy_(torch.rand(shape[1]) + 0.5)
            if updates is not None:
                folded.num_batches_tracked.fill_(updates)
    return folded, copy.deepcopy(folded)


def _assert_forward_and_backward_match(folded, reference, x, *, rtol, atol):
    x_folded = x.clone().requires_grad_(True)
    x_reference = x.clone().requires_grad_(True)

    y_folded = folded(x_folded)
    y_reference = _manual_batch_renorm(reference, x_reference)
    torch.testing.assert_close(y_folded, y_reference, rtol=rtol, atol=atol)

    grad_output = torch.randn_like(y_folded)
    (y_folded * grad_output).sum().backward()
    (y_reference * grad_output).sum().backward()

    torch.testing.assert_close(x_folded.grad, x_reference.grad, rtol=rtol, atol=atol)
    if folded.weight is not None:
        torch.testing.assert_close(
            folded.weight.grad, reference.weight.grad, rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            folded.bias.grad, reference.bias.grad, rtol=rtol, atol=atol
        )
    folded.zero_grad()
    reference.zero_grad()


def _assert_state_matches(folded, reference, *, rtol, atol):
    assert folded.num_batches_tracked == reference.num_batches_tracked
    if folded.running_mean is not None:
        torch.testing.assert_close(
            folded.running_mean, reference.running_mean, rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            folded.running_var, reference.running_var, rtol=rtol, atol=atol
        )


@pytest.mark.parametrize(("renorm_cls", "shape"), _SHAPES)
def test_folded_matches_manual_reference(renorm_cls, shape):
    """fp32 forward/backward and running stats match the old manual formula."""
    folded, reference = _reference_pair(renorm_cls, shape, updates=2500)
    batches = [torch.randn(*shape) for _ in range(3)]

    for x in batches:
        _assert_forward_and_backward_match(folded, reference, x, rtol=1e-5, atol=1e-5)
        _assert_state_matches(folded, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("renorm_cls", "shape"), _SHAPES)
def test_folded_matches_manual_reference_bfloat16(renorm_cls, shape):
    """A bf16 input (as produced under autocast) matches at bf16 precision."""
    folded, reference = _reference_pair(renorm_cls, shape, updates=2500)
    x = torch.randn(*shape, dtype=torch.bfloat16)

    _assert_forward_and_backward_match(folded, reference, x, rtol=2e-2, atol=2e-2)
    _assert_state_matches(folded, reference, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast")
@pytest.mark.parametrize(("renorm_cls", "shape"), _SHAPES)
def test_folded_matches_manual_reference_bf16_autocast(renorm_cls, shape):
    """Inside bf16 autocast fp32 inputs still match the manual formula."""
    folded, reference = _reference_pair(renorm_cls, shape, updates=2500)
    folded = folded.cuda()
    reference = reference.cuda()
    x = torch.randn(*shape, device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        x_folded = x.clone().requires_grad_(True)
        x_reference = x.clone().requires_grad_(True)
        y_folded = folded(x_folded)
        y_reference = _manual_batch_renorm(reference, x_reference)
    torch.testing.assert_close(y_folded, y_reference, rtol=1e-5, atol=1e-5)

    grad_output = torch.randn_like(y_folded)
    (y_folded * grad_output).sum().backward()
    (y_reference * grad_output).sum().backward()
    torch.testing.assert_close(x_folded.grad, x_reference.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        folded.weight.grad, reference.weight.grad, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        folded.bias.grad, reference.bias.grad, rtol=1e-5, atol=1e-5
    )
    _assert_state_matches(folded, reference, rtol=1e-5, atol=1e-6)


_EDGE_CASES = [
    pytest.param({"affine": False}, id="no-affine"),
    pytest.param({"track_running_stats": False}, id="no-running-stats"),
    pytest.param({"momentum": None}, id="momentum-none"),
]


@pytest.mark.parametrize(("renorm_cls", "shape"), _SHAPES)
@pytest.mark.parametrize("kwargs", _EDGE_CASES)
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_edge_cases_match_manual_reference(renorm_cls, shape, kwargs, training):
    folded, reference = _reference_pair(renorm_cls, shape, updates=2500, **kwargs)
    folded.train(training)
    reference.train(training)
    x = torch.randn(*shape)

    _assert_forward_and_backward_match(folded, reference, x, rtol=1e-5, atol=1e-5)
    _assert_state_matches(folded, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("renorm_cls", "norm_cls", "shape"), _LAYERS)
def test_eval_matches_batchnorm_with_nontrivial_running_stats(
    renorm_cls, norm_cls, shape
):
    torch.manual_seed(0)
    renorm, norm = _pair(renorm_cls, norm_cls)
    renorm.eval()
    norm.eval()
    with torch.no_grad():
        mean = torch.randn(shape[1])
        var = torch.rand(shape[1]) + 0.5
        renorm.running_mean.copy_(mean)
        renorm.running_var.copy_(var)
        norm.running_mean.copy_(mean)
        norm.running_var.copy_(var)

    x_renorm = torch.randn(*shape, requires_grad=True)
    x_norm = x_renorm.detach().clone().requires_grad_(True)
    y_renorm = renorm(x_renorm)
    y_norm = norm(x_norm)
    torch.testing.assert_close(y_renorm, y_norm)

    grad_output = torch.randn_like(y_renorm)
    (y_renorm * grad_output).sum().backward()
    (y_norm * grad_output).sum().backward()
    torch.testing.assert_close(x_renorm.grad, x_norm.grad)
    torch.testing.assert_close(renorm.weight.grad, norm.weight.grad)
    torch.testing.assert_close(renorm.bias.grad, norm.bias.grad)


@pytest.mark.parametrize(
    ("unet_cls", "f_maps"), [(UNet2D, (8, 16)), (UNet3D, (8, 16))], ids=["2d", "3d"]
)
def test_ncr_state_dict_loads_into_ncr_and_bcr(unet_cls, f_maps):
    renorm = unet_cls(1, 1, f_maps=f_maps, layer_order="ncr")
    state = copy.deepcopy(renorm.state_dict())

    # round-trip through a checkpoint, as a real trained model would
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)

    fresh_renorm = unet_cls(1, 1, f_maps=f_maps, layer_order="ncr")
    fresh_renorm.load_state_dict(state, strict=True)
    batchnorm = unet_cls(1, 1, f_maps=f_maps, layer_order="bcr")
    batchnorm.load_state_dict(state, strict=True)

    assert set(state) == set(fresh_renorm.state_dict()) == set(batchnorm.state_dict())
    for key, value in state.items():
        assert fresh_renorm.state_dict()[key].dtype == value.dtype
        assert fresh_renorm.state_dict()[key].shape == value.shape

    # the per-layer keys are exactly BatchNorm's, nothing added for clipping
    assert set(BatchRenorm3d(4).state_dict()) == {
        "weight",
        "bias",
        "running_mean",
        "running_var",
        "num_batches_tracked",
    }


def test_batch_size_probe_preserves_running_stats():
    """The training probe runs real forwards; a renorm layer must survive it.

    `size_finder._preserve_bn_stats` recognises `nn.BatchNorm*` instances;
    subclassing keeps the renorm statistics (and the anneal position) out of
    the probe.
    """
    from panseg.functionals.prediction.utils.size_finder import _preserve_bn_stats

    layer = BatchRenorm2d(3)
    layer.train()

    with _preserve_bn_stats(layer):
        layer(torch.randn(2, 3, 8, 8))

    assert layer.num_batches_tracked == 0
    assert torch.equal(layer.running_mean, torch.zeros(3))
    assert torch.equal(layer.running_var, torch.ones(3))


@pytest.mark.slow
def test_compiled_forward_still_updates_running_stats():
    """`torch.compile` runs train and eval and keeps the buffer updates."""
    layer = BatchRenorm2d(3)
    layer.train()
    compiled = torch.compile(layer)
    x = torch.randn(2, 3, 8, 8)

    compiled(x)
    compiled(x)

    assert layer.num_batches_tracked == 2
    assert not torch.equal(layer.running_mean, torch.zeros(3))

    layer.eval()
    torch.testing.assert_close(compiled(x), layer(x))
