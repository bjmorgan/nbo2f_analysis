"""Tests for the anion-neighbour table and the coordination fractions."""
from __future__ import annotations

import numpy as np
import pytest

from nbo2f_analysis.ce_tools import (
    cis_fraction,
    nb_anion_neighbours,
    nbo4f2_fraction,
)


def test_nb_anion_neighbours_is_read_only():
    with pytest.raises(ValueError):
        nb_anion_neighbours(3)[0, 0] = 1


@pytest.mark.parametrize(
    ("f_vertices", "n_cis", "n_nbo4f2"),
    [
        ((0,), 0, 0),
        ((0, 1), 0, 1),  # +x, -x
        ((2, 3), 0, 1),  # +y, -y
        ((4, 5), 0, 1),  # +z, -z
        ((0, 2), 1, 1),  # +x, +y
        ((1, 4), 1, 1),  # -x, +z
        ((3, 5), 1, 1),  # -y, -z
        ((0, 2, 4), 0, 0),
        ((0, 1, 2), 0, 0),
    ],
)
def test_coordination_fractions_of_a_single_cation(f_vertices, n_cis, n_nbo4f2):
    # F only on the chosen vertices of one Nb; each neighbouring Nb then has
    # at most one F, so only the chosen Nb can count.
    n_sc = 3
    f_mask = np.zeros(3 * n_sc**3, dtype=bool)
    f_mask[nb_anion_neighbours(n_sc)[0, list(f_vertices)]] = True
    assert cis_fraction(f_mask, n_sc) == n_cis / n_sc**3
    assert nbo4f2_fraction(f_mask, n_sc) == n_nbo4f2 / n_sc**3
