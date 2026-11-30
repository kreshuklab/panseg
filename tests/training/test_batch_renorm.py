"""Batch Renormalization (`n` in `layer_order`), checked against BatchNorm.

In the unclipped regime (`rmax == 1`, `dmax == 0`, which is where the anneal
starts) the layer must be numerically identical to `nn.BatchNorm`: same
output, same running statistics, same state-dict keys. Everything else here
pins the clipping and the inference path.
"""

import pytest
import torch
from torch import nn

from panseg.functionals.training.model import (
    BatchRenorm2d,
    BatchRenorm3d,
    UNet2D,
    create_conv,
)

_LAYERS = [
    pytest.param(BatchRenorm2d, nn.BatchNorm2d, (2, 3, 7, 8), id="2d"),
    pytest.param(BatchRenorm3d, nn.BatchNorm3d, (2, 3, 4, 5, 6), id="3d"),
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
    """`torch.compile` must preserve the in-forward buffer updates."""
    layer = BatchRenorm2d(3)
    layer.train()
    compiled = torch.compile(layer)
    x = torch.randn(2, 3, 8, 8)

    compiled(x)
    compiled(x)

    assert layer.num_batches_tracked == 2
    assert not torch.equal(layer.running_mean, torch.zeros(3))
