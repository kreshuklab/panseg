import numpy as np

from panseg.functionals.prediction.utils.slice_builder import (
    FilterSliceBuilder,
    SliceBuilder,
)


def test_filter_slice_builder_keeps_an_empty_grid_when_no_patch_survives():
    """A file whose patches are all background yields no patches, not a crash."""
    raw = np.zeros((1, 1, 64, 64), dtype="float32")
    label = np.zeros((1, 64, 64), dtype="uint8")

    builder = FilterSliceBuilder(raw, label, patch_shape=(1, 64, 64))

    assert builder.raw_slices == []
    assert builder.label_slices == []


def test_slice_builder_accepts_patch_below_64_px():
    raw = np.zeros((2, 60, 70), dtype="float32")

    builder = SliceBuilder(
        raw, label_dataset=None, patch_shape=(1, 57, 57), stride_shape=(1, 57, 57)
    )

    assert builder.raw_slices == [
        (slice(z, z + 1), slice(y, y + 57), slice(x, x + 57))
        for z in (0, 1)
        for y in (0, 3)
        for x in (0, 13)
    ]
