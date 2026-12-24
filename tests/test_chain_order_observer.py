"""Tests for the lifted NbO2F chain-ordering observer."""
from __future__ import annotations

import pickle

import numpy as np
import pytest
from chainorder import SublatticeOccupation, order_params

from nbo2f_analysis.ce_tools import (
    atoms_from_f_mask_stable,
    build_tiled_groundstate_atoms,
    load_orbit_rep,
    nb_anion_neighbours,
    _f_mask_from_atoms,
)
from nbo2f_analysis.chain_order_observer import (
    ALLOWED_OPS,
    ChainOrderObserver,
    OrbitReference,
    _apply_spacegroup_op,
    _generate_orbit_references,
    build_chain_order_observer,
)

# The order parameters with captured golden values (a subset of
# ALLOWED_OPS; collinear_ff is validated by its own dedicated tests below).
_GOLDEN_OPS = (
    "chi_11", "closest_chi", "closest_sim", "icoh_global",
    "icoh_nn", "oof_amp", "cis_frac", "nbo4f2_frac",
)

# Golden values captured from the original PT-script observer
# (data_NbO2F/analysis/pt/run_pt_with_custom_moves.py) on fixed N=3
# structures. closest_orbit (categorical) is deliberately excluded.
_GOLDEN_TILED_GS_N3 = {
    "chi_11": 0.4444444444444444,
    "closest_chi": 0.4444444444444444,
    "closest_sim": 1.0,
    "icoh_global": 0.9999999999999997,
    "icoh_nn": 1.0,
    "oof_amp": 0.3333333333333333,
    "cis_frac": 1.0,
    "nbo4f2_frac": 1.0,
}
_GOLDEN_RANDOM_N3 = {
    "chi_11": 0.0,
    "closest_chi": 0.024691358024691357,
    "closest_sim": 0.7283950617283951,
    "icoh_global": 0.29229929851825565,
    "icoh_nn": 0.33639188948512944,
    "oof_amp": 0.2222222222222222,
    "cis_frac": 0.18518518518518517,
    "nbo4f2_frac": 0.25925925925925924,
}
# Golden similarity and coordination values for the N=6 tiled ground state
# with 40 F/O pairs exchanged at random.
_GOLDEN_PARTLY_ORDERED_N6 = {
    "chi_11": 0.29320987654320985,
    "closest_chi": 0.29320987654320985,
    "closest_sim": 0.8765432098765432,
    "cis_frac": 0.47685185185185186,
    "nbo4f2_frac": 0.5,
}


@pytest.fixture(scope="module")
def refs():
    return _generate_orbit_references(n_sc_orbit=3)


@pytest.fixture(scope="module")
def observer(refs):
    return ChainOrderObserver(n_sc=3, interval=1, orbit_refs=refs, ops=_GOLDEN_OPS)


def _random_stable_atoms_n3(seed: int = 12345):
    n_anion = 3 * 3**3
    rng = np.random.default_rng(seed)
    mask = np.zeros(n_anion, dtype=bool)
    mask[rng.choice(n_anion, size=3**3, replace=False)] = True
    return atoms_from_f_mask_stable(3, mask)


def test_reproduces_golden_on_tiled_gs(observer):
    out = observer.get_observable(build_tiled_groundstate_atoms(n_sc=3))
    assert set(out) == set(_GOLDEN_OPS)
    for k, v in _GOLDEN_TILED_GS_N3.items():
        assert out[k] == pytest.approx(v, abs=1e-9), k


def test_reproduces_golden_on_random_config(observer):
    out = observer.get_observable(_random_stable_atoms_n3())
    for k, v in _GOLDEN_RANDOM_N3.items():
        assert out[k] == pytest.approx(v, abs=1e-9), k


def test_reproduces_golden_on_partly_ordered_config(refs):
    atoms = build_tiled_groundstate_atoms(n_sc=6)
    anions = atoms.numbers[6**3:]
    rng = np.random.default_rng(7)
    f_sites = rng.choice(np.flatnonzero(anions == 9), 40, replace=False)
    o_sites = rng.choice(np.flatnonzero(anions == 8), 40, replace=False)
    anions[f_sites] = 8
    anions[o_sites] = 9
    obs = ChainOrderObserver(6, 1, refs, ops=tuple(_GOLDEN_PARTLY_ORDERED_N6))
    assert obs.get_observable(atoms) == pytest.approx(
        _GOLDEN_PARTLY_ORDERED_N6, abs=1e-12)


def test_similarity_tie_goes_to_lowest_labelled_orbit(refs):
    # Two orbits that are enantiomers of each other tie in similarity with
    # opposite handedness, so the sign of closest_chi shows which one won.
    right = refs["11"]
    left = OrbitReference(proper=right.improper, improper=right.proper)
    gs = build_tiled_groundstate_atoms(n_sc=3)

    def closest_chi(orbit_refs):
        obs = ChainOrderObserver(3, 1, orbit_refs, ops=("closest_chi",))
        return obs.get_observable(gs)["closest_chi"]

    assert closest_chi({"00": right, "01": left}) > 0
    assert closest_chi({"00": left, "01": right}) < 0


def test_observer_survives_pickling(observer):
    atoms = _random_stable_atoms_n3()
    copy = pickle.loads(pickle.dumps(observer))
    assert copy.get_observable(atoms) == observer.get_observable(atoms)


def test_tiled_gs_invariants(observer):
    out = observer.get_observable(build_tiled_groundstate_atoms(n_sc=3))
    assert out["closest_sim"] == pytest.approx(1.0)          # exact match to orbit 11
    assert out["chi_11"] == pytest.approx(out["closest_chi"])  # orbit 11 is closest
    assert out["chi_11"] > 0                                  # one signed enantiomer
    assert out["icoh_global"] == pytest.approx(1.0, abs=1e-9)


def test_ops_selects_subset(refs):
    obs = ChainOrderObserver(3, 1, refs, ops=("oof_amp", "cis_frac"))
    out = obs.get_observable(build_tiled_groundstate_atoms(n_sc=3))
    assert set(out) == {"oof_amp", "cis_frac"}


def _direct_collinear_ff_density(f_mask, n_sc):
    """Independent geometric oracle: mean collinear (trans) F-Nb-F pairs per
    cation, divided by the three axes -- the same per-(cation, axis) density
    the FF-along-chain motif route should yield.
    """
    fn = f_mask[nb_anion_neighbours(n_sc)]  # (n_nb, 6) in [+x,-x,+y,-y,+z,-z]
    pairs = ((fn[:, 0] & fn[:, 1]).astype(int)
             + (fn[:, 2] & fn[:, 3]) + (fn[:, 4] & fn[:, 5]))
    return float(pairs.mean()) / 3.0


def test_collinear_ff_zero_in_ground_state(refs):
    obs = ChainOrderObserver(3, 1, refs, ops=("collinear_ff",))
    out = obs.get_observable(build_tiled_groundstate_atoms(n_sc=3))
    assert out["collinear_ff"] == 0.0


def test_collinear_ff_zero_for_isolated_f(refs):
    # A single isolated F has no adjacent FF in any direction, so every
    # direction's motif dict lacks the (1, 1) key. This pins the None -> 0.0
    # fallback directly, independent of the ground-state geometry.
    n_sc = 3
    mask = np.zeros(3 * n_sc**3, dtype=bool)
    mask[0] = True
    obs = ChainOrderObserver(n_sc, 1, refs, ops=("collinear_ff",))
    out = obs.get_observable(atoms_from_f_mask_stable(n_sc, mask))
    assert out["collinear_ff"] == 0.0


@pytest.mark.parametrize("n_sc", [3, 6])
@pytest.mark.parametrize("seed", [0, 7, 42, 2024])
def test_collinear_ff_matches_direct_geometric_count(refs, n_sc, seed):
    # Equality to an independent geometric oracle on random fixed-composition
    # configs. The observer route (atoms -> SublatticeOccupation -> FF motif)
    # and the oracle (neighbour table -> same-axis pair count) share no code,
    # so agreement cross-validates the FF-along-chain identity. n_sc=6
    # exercises longer chains/wrap than the n_sc=3 base case.
    n_anion = 3 * n_sc**3
    rng = np.random.default_rng(seed)
    mask = np.zeros(n_anion, dtype=bool)
    mask[rng.choice(n_anion, n_sc**3, replace=False)] = True
    obs = ChainOrderObserver(n_sc, 1, refs, ops=("collinear_ff",))
    out = obs.get_observable(atoms_from_f_mask_stable(n_sc, mask))
    assert out["collinear_ff"] == pytest.approx(
        _direct_collinear_ff_density(mask, n_sc), abs=1e-12)


def test_collinear_ff_saturated_all_f(refs):
    # Every length-2 window is FF, so the per-(cation, axis) density is at
    # its maximum, 1.0 -- a per-Nb count would instead give 3.0.
    n_sc = 3
    mask = np.ones(3 * n_sc**3, dtype=bool)
    obs = ChainOrderObserver(n_sc, 1, refs, ops=("collinear_ff",))
    out = obs.get_observable(atoms_from_f_mask_stable(n_sc, mask))
    assert out["collinear_ff"] == 1.0


def test_collinear_ff_disordered_limit_is_one_ninth(refs):
    # Physics sanity check, independent of the geometric oracle: in the fully
    # disordered f_F = 1/3 limit each chain site is F with probability 1/3
    # independently, so an adjacent FF pair occurs with probability (1/3)**2
    # and the per-(cation, axis) density tends to 1/9. The mean over many
    # fixed-composition configs sits a hair below 1/9 (finite n_sc, sampling
    # without replacement); the tolerance brackets that bias and decisively
    # excludes the 0 and 1/3 (per-Nb count) alternatives.
    n_sc = 6
    n_anion = 3 * n_sc**3
    obs = ChainOrderObserver(n_sc, 1, refs, ops=("collinear_ff",))
    vals = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        mask = np.zeros(n_anion, dtype=bool)
        mask[rng.choice(n_anion, n_sc**3, replace=False)] = True
        vals.append(
            obs.get_observable(atoms_from_f_mask_stable(n_sc, mask))["collinear_ff"]
        )
    assert np.mean(vals) == pytest.approx(1 / 9, abs=5e-3)


def test_closest_orbit_not_recordable(refs):
    assert "closest_orbit" not in ALLOWED_OPS
    with pytest.raises(ValueError):
        ChainOrderObserver(3, 1, refs, ops=("closest_orbit",))


def test_empty_ops_rejected(refs):
    with pytest.raises(ValueError):
        ChainOrderObserver(3, 1, refs, ops=())


def test_n_sc_must_be_multiple_of_orbit():
    with pytest.raises(ValueError):
        ChainOrderObserver(n_sc=4, interval=1, orbit_refs={}, ops=("oof_amp",))


def test_generate_orbit_references_from_package_data(refs):
    assert set(refs) == {f"{i:02d}" for i in range(12)}
    for label, ref in refs.items():
        assert len(ref.proper) > 0, label
        assert len(ref.improper) > 0, label


def test_apply_spacegroup_op_identity():
    # Identity permutation with all-positive signs returns the input unchanged.
    occ = np.random.default_rng(0).integers(0, 2, size=(3, 3, 3, 3))
    out = _apply_spacegroup_op(occ, perm=(0, 1, 2), signs=(1, 1, 1))
    assert np.array_equal(out, occ)


def test_apply_spacegroup_op_permutes_cells():
    # Any space-group op permutes occupation cells, so the value multiset
    # (and hence the F count) is preserved.
    occ = np.random.default_rng(1).integers(0, 2, size=(3, 3, 3, 3))
    out = _apply_spacegroup_op(occ, perm=(1, 2, 0), signs=(1, -1, 1))
    assert out.shape == occ.shape
    assert sorted(out.ravel().tolist()) == sorted(occ.ravel().tolist())


def test_apply_spacegroup_op_reflection_is_involution():
    # A pure single-axis reflection is its own inverse; applying it twice
    # must recover the input. This exercises the half-integer vs integer
    # sign-dependent negation, where an off-by-one would not self-cancel.
    occ = np.random.default_rng(2).integers(0, 2, size=(3, 3, 3, 3))
    refl = _apply_spacegroup_op(occ, perm=(0, 1, 2), signs=(-1, 1, 1))
    twice = _apply_spacegroup_op(refl, perm=(0, 1, 2), signs=(-1, 1, 1))
    assert np.array_equal(twice, occ)
    assert not np.array_equal(refl, occ)  # the reflection actually moves cells


def test_chi_11_flips_sign_under_reflection(observer):
    # chi_11 is signed (Z2): the enantiomer must give the opposite sign,
    # which the Binder even-moment analysis relies on.
    gs = build_tiled_groundstate_atoms(n_sc=3)
    chi0 = observer.get_observable(gs)["chi_11"]
    mirror = gs.copy()
    scaled = mirror.get_scaled_positions(wrap=True)
    scaled[:, 0] = (-scaled[:, 0]) % 1.0
    mirror.set_scaled_positions(scaled)
    chi_mirror = observer.get_observable(mirror)["chi_11"]
    assert chi0 > 0
    assert chi_mirror == pytest.approx(-chi0, abs=1e-9)


def test_build_chain_order_observer_constructs_working_observer():
    obs = build_chain_order_observer(n_sc=3, interval=5, ops=("oof_amp",))
    assert obs.interval == 5
    out = obs.get_observable(build_tiled_groundstate_atoms(n_sc=3))
    assert out == pytest.approx({"oof_amp": 0.3333333333333333}, abs=1e-9)


def test_chirality_matches_circulation_invariants(refs):
    # The observer forwards chainorder's projected invariants unchanged. A
    # random (non-GS) config makes this a genuine pass-through check, not a
    # match to the 1/4 anchor.
    obs = ChainOrderObserver(3, 1, refs, ops=("chirality", "circ_coherence"))
    atoms = _random_stable_atoms_n3()
    out = obs.get_observable(atoms)
    occ = SublatticeOccupation.from_atoms(atoms, N=3, species="F")
    ci = order_params.circulation_invariants(occ, period=3)
    assert out["chirality"] == pytest.approx(ci.chirality, abs=1e-12)
    assert out["circ_coherence"] == pytest.approx(ci.coherence, abs=1e-12)


@pytest.mark.parametrize("n_sc", [3, 6])
def test_circulation_ground_state_is_one_quarter(refs, n_sc):
    # The tiled P3_121 ground state pins both projected invariants to 1/4,
    # L-independently. chirality is positive at the orbit-11 handedness.
    obs = ChainOrderObserver(n_sc, 1, refs, ops=("chirality", "circ_coherence"))
    out = obs.get_observable(build_tiled_groundstate_atoms(n_sc=n_sc))
    assert out["chirality"] == pytest.approx(1 / 4, abs=1e-9)
    assert out["circ_coherence"] == pytest.approx(1 / 4, abs=1e-9)


def _orbit_stable_atoms(index):
    """Orbit representative ``index`` as a stable-ordered N=3 structure."""
    return atoms_from_f_mask_stable(3, _f_mask_from_atoms(load_orbit_rep(index), n_sc=3))


def _mirror_yz(atoms):
    """Enantiomer via a mirror through the y = z plane (swap the y, z columns).

    A diagonal axis swap is an improper operation, so it maps a structure to
    its enantiomer directly on the atoms.
    """
    mirror = atoms.copy()
    pos = mirror.get_positions()
    pos[:, [1, 2]] = pos[:, [2, 1]]
    mirror.set_positions(pos)
    mirror.wrap()
    return mirror


def test_chirality_sign_tracks_chi_11_across_orbits(refs):
    # Across the 12 orbit reps and their enantiomers, the projected chirality
    # and the template chi_11 carry the same broken-symmetry sign -- up to one
    # global convention fixed by the first chiral orbit -- and both flip on the
    # enantiomer. Orbits with zero chi_11 template overlap (chi_11 == 0:
    # orbits 04, 08) are still chiral -- their chirality is nonzero and flips --
    # so they are skipped only in the sign-agreement comparison.
    obs = ChainOrderObserver(3, 1, refs, ops=("chi_11", "chirality"))
    tol = 1e-9
    relation = None
    n_compared = 0
    for i in range(12):
        atoms = _orbit_stable_atoms(i)
        mirror = _mirror_yz(atoms)
        out = obs.get_observable(atoms)
        out_m = obs.get_observable(mirror)
        # Both measures flip sign on the enantiomer (chi_11 = 0 flips trivially).
        assert out_m["chirality"] == pytest.approx(-out["chirality"], abs=1e-9), i
        assert out_m["chi_11"] == pytest.approx(-out["chi_11"], abs=1e-9), i
        if abs(out["chi_11"]) > tol and abs(out["chirality"]) > tol:
            product = int(np.sign(out["chi_11"]) * np.sign(out["chirality"]))
            if relation is None:
                relation = product
            assert product == relation, i
            n_compared += 1
    assert n_compared >= 8  # the chiral orbits were actually compared


def test_apply_spacegroup_op_inversion_offset_convention():
    # Pin nbo2f's offset convention to a known-correct physical destination --
    # the same worked example chainorder uses: a single F on sublattice 0 at
    # (1, 1, 0) in an N=4 grid, under physical inversion (perm identity, all
    # signs negative), must land on sublattice 0 at (2, 3, 0). This fixes the
    # half-integer-axis offset (c -> N-1-c on the sublattice's own axis,
    # c -> -c mod N on the others). No chainorder import: this guards nbo2f's
    # copy against drifting from that ground truth; chainorder pinning the same
    # example independently is what keeps the two aligned.
    n = 4
    grid = np.zeros((3, n, n, n), dtype=int)
    grid[0, 1, 1, 0] = 1
    out = _apply_spacegroup_op(grid, perm=(0, 1, 2), signs=(-1, -1, -1))
    assert np.argwhere(out).tolist() == [[0, 2, 3, 0]]
