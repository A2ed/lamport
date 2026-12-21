"""CPU-only protocol and reproduction checks."""

import itertools
from collections import Counter
from pathlib import Path

import pytest
from design import GRID, plan
from probe import DENSE, TRIALS, dense_peak, read_samples

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("split", GRID)
def test_positions_and_directed_neighbors(split):
    cells = GRID[split]
    rows = list(plan(split))
    assert len(rows) == 144
    blocks = [rows[i : i + 12] for i in range(0, 144, 12)]
    for block, group in enumerate(blocks):
        assert Counter(group) == Counter((block, *cell) for cell in cells)
    for pos in range(12):
        assert Counter(group[pos][1:] for group in blocks) == Counter(cells)
    pairs = Counter(pair for group in blocks for pair in itertools.pairwise(r[1:] for r in group))
    assert pairs == Counter(itertools.permutations(cells, 2))


def test_unseen_batch_and_prompt():
    for column in (0, 1):
        fit = {cell[column] for cell in GRID["fit"]}
        assert fit.isdisjoint(cell[column] for cell in GRID["heldout"])


def test_probe_units_and_missing_trial():
    rows = {str(n): [2 * n**3 * rounds // 1024] * TRIALS for n, rounds in DENSE.items()}
    assert dense_peak({"gemm_ns": rows}) == 1.024e12
    rows["1024"].pop()
    with pytest.raises(ValueError, match="times in ns"):
        dense_peak({"gemm_ns": rows})


def test_read_units():
    rows = {str(n): [n * 4096] * TRIALS for n in (96, 192, 288)}
    runs = read_samples({"read_ns": rows})
    assert len(runs) == 3 * TRIALS
    for row in runs:
        assert row["bytes"] / row["seconds"] == pytest.approx(256e9)
