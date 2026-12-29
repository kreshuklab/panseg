import numpy as np
import pytest

from panseg.functionals.dataprocessing.advanced_dataprocessing import (
    find_potential_over_seg,
    fix_over_segmentation,
    fix_over_under_segmentation_from_nuclei,
    get_bbox,
    numba_find_overlaps,
    remove_false_positives_by_foreground_probability,
)


@pytest.fixture(autouse=True)
def _numba_jit_coverage(monkeypatch):
    # Let coverage record lines inside numba_find_overlaps. Scoped to this
    # module so it doesn't leak into every numba compilation in the session.
    monkeypatch.setenv("NUMBA_JIT_COVERAGE", "1")


def test_get_bbox_mask_slices():
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[0:2, 1:2, 2:3] = True
    slices = get_bbox(mask, pixel_tolerance=0)
    assert slices[0] == slice(0, 2, None)
    assert slices[1] == slice(1, 2, None)
    assert slices[2] == slice(2, 3, None)


def test_remove_false_positives_by_foreground_probability():
    seg = np.ones((10, 10, 10), dtype=np.uint16)
    seg[2:8, 2:8, 2:8] += 20
    prob = np.zeros((10, 10, 10), dtype=np.float32)
    prob[2:8, 2:8, 2:8] += 0.4
    prob[3:7, 3:7, 3:7] += 0.4

    kept, _ = remove_false_positives_by_foreground_probability(
        seg, prob, np.mean(prob[2:8, 2:8, 2:8] * 0.99)
    )
    assert np.sum(kept == 1) == 216
    assert np.sum(kept == 2) == 0
    assert np.sum(kept == 0) == 1000 - 216

    kept, removed = remove_false_positives_by_foreground_probability(
        seg, prob, np.mean(prob[2:8, 2:8, 2:8] * 1.01)
    )
    assert np.sum(kept == 1) == 0
    assert np.sum(kept == 0) == 1000
    assert np.sum(removed == 1) == 784
    assert np.sum(removed == 2) == 216


def test_fix_over_under_segmentation_from_nuclei(complex_test_data):
    """
    Test the fix_over_under_segmentation_from_nuclei function with complex input data.

    Args:
        complex_test_data (tuple): A tuple containing cell segmentation array,
                                   nuclei segmentation array, and boundary probability map.

    Tests:
        - Verifies the initial state of the input data.
        - Ensures under-segmented regions are split correctly.
        - Ensures over-segmented regions are merged correctly.
    """
    cell_seg, nuclei_seg, boundary_pmap = complex_test_data

    # Check that the input data is as expected
    assert len(np.unique(cell_seg[2:6, 2:6, 2:6])) == 1, (
        "Initial region should have 1 unique label."
    )
    assert len(np.unique(cell_seg[1:4, 1:4, 6:9])) == 1, (
        "Initial region should have 1 unique label."
    )
    assert len(np.unique(cell_seg[6:10, 6:10, 6:10])) == 2, (
        "Initial region should have 2 unique labels."
    )

    corrected_seg = fix_over_under_segmentation_from_nuclei(
        cell_seg=cell_seg,
        nuclei_seg=nuclei_seg,
        threshold_merge=0.3,
        threshold_split=0.6,
        quantile_min=0.1,
        quantile_max=0.9,
        boundary=boundary_pmap,
    )

    # Check under-segmented regions are split
    assert len(np.unique(corrected_seg[2:6, 2:6, 2:6])) == 2, (
        "Undersegmentation not split as expected."
    )
    assert len(np.unique(corrected_seg[1:4, 1:4, 6:9])) == 2, (
        "Undersegmentation not split as expected."
    )

    # Check over-segmented regions are merged
    assert len(np.unique(corrected_seg[6:10, 6:10, 6:10])) == 1, (
        "Oversegmentation not merged as expected."
    )


@pytest.fixture
def chained_test_data():
    """Two cells cut into three fragments, both nuclei reach into the middle one.

    Four well segmented cells keep the two nuclei inside the size quantiles.
    """
    cell_seg = np.zeros((4, 24, 24), dtype=np.uint16)
    nuclei_seg = np.zeros_like(cell_seg)
    cell_seg[:, :8, :8] = 1
    cell_seg[:, :8, 8:16] = 2
    cell_seg[:, :8, 16:] = 3
    nuclei_seg[1:3, 2:6, 5:11] = 1
    nuclei_seg[1:3, 2:6, 13:19] = 2

    cell_seg[:, 8:16, :12] = 4
    cell_seg[:, 8:16, 12:] = 5
    cell_seg[:, 16:, :12] = 6
    cell_seg[:, 16:, 12:] = 7
    nuclei_seg[1:3, 10:14, 4:7] = 3
    nuclei_seg[1:3, 10:14, 16:19] = 4
    nuclei_seg[1:3, 18:22, 2:10] = 5
    nuclei_seg[1:3, 18:22, 14:22] = 6
    return cell_seg, nuclei_seg


def test_fix_over_segmentation_shared_cell(chained_test_data):
    cell_seg, nuclei_seg = chained_test_data
    _, nuclei_counts, overlaps = numba_find_overlaps(cell_seg, nuclei_seg)
    assignments = find_potential_over_seg(nuclei_counts, overlaps, threshold=0.3)
    assert [a["over_seg_idx"].tolist() for a in assignments.values()] == [
        [1, 2],
        [2, 3],
    ]

    merged = fix_over_segmentation(cell_seg, assignments)

    expected = np.where(np.isin(cell_seg, [2, 3]), 1, cell_seg)
    np.testing.assert_array_equal(merged, expected)
    assert merged.dtype == cell_seg.dtype


@pytest.mark.parametrize("ndim", [2, 3])
def test_fix_over_under_segmentation_shared_cell(chained_test_data, ndim):
    cell_seg, nuclei_seg = chained_test_data
    if ndim == 2:
        cell_seg, nuclei_seg = cell_seg[1], nuclei_seg[1]

    corrected_seg = fix_over_under_segmentation_from_nuclei(
        cell_seg=cell_seg,
        nuclei_seg=nuclei_seg,
        threshold_merge=0.3,
        threshold_split=0.6,
        quantile_min=0.1,
        quantile_max=0.9,
    )

    # The fragments are merged, then split into one cell per nucleus
    cells_of_nuclei = [np.unique(corrected_seg[nuclei_seg == i]) for i in range(1, 7)]
    assert all(len(cells) == 1 for cells in cells_of_nuclei)
    assert len(np.unique(cells_of_nuclei)) == 6
    assert len(np.unique(corrected_seg)) == 6
    unchanged = cell_seg > 3
    np.testing.assert_array_equal(corrected_seg[unchanged], cell_seg[unchanged])


def test_numba_find_overlaps_exact_and_large_counts():
    # 67,240 voxels: a parallel race loses counts, and uint16 wraps past 65,535.
    cell_seg = np.ones((40, 41, 41), dtype=np.int32)
    nuc_seg = np.zeros_like(cell_seg)
    nuc_seg[:, :, :20] = 1
    nuc_seg[:, :, 20:] = 2
    cell_counts, nuc_counts, overlap_counts = numba_find_overlaps(cell_seg, nuc_seg)
    np.testing.assert_array_equal(cell_counts, [0, 67_240])
    np.testing.assert_array_equal(nuc_counts, [0, 32_800, 34_440])
    np.testing.assert_array_equal(overlap_counts, [[0, 0, 0], [0, 32_800, 34_440]])
