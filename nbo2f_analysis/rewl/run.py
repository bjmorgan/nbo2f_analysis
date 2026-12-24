"""REWL execution entry points: fresh-start `run` and `resume`.

Both functions assume the current working directory is the run's
output directory (the CLI does the chdir before calling in). All
output paths used here are relative to CWD.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYMBAR_DISABLE_JAX", "1")

from icet import ClusterExpansion
from mchammer.calculators import ClusterExpansionCalculator
from mchammer_pt import (
    FastClusterExpansionCalculator,
    SeedSearchParams,
    WangLandauProgressPrinter,
    completed_cycles,
)
from mchammer_pt.contrib import CoordinatedCustomWangLandauEnsemble
from mchammer_pt.wl import WangLandauParallelTempering

from nbo2f_analysis.ce_tools import build_tiled_groundstate_atoms
from nbo2f_analysis.rewl.config import RewlConfig, resolve_ce_path
from nbo2f_analysis.rewl.nbo2f import (
    build_moves,
    resolve_anion_sublattice_index,
)
from nbo2f_analysis.rewl.postprocess import write_all
from nbo2f_analysis.rewl.search import find_all_window_configs


def _status(*args: object) -> None:
    """Print a run-status line, flushed immediately.

    The status lines go to stdout, which is block-buffered when redirected
    to a file (as under SLURM). A line printed just before a long
    stderr-only phase (e.g. ``Cycles done=...`` before the multi-hour
    ``pt.run`` loop) would otherwise sit unflushed in the buffer until the
    process exits -- and be lost entirely if the job is killed at walltime.
    Flushing makes each status line appear in the log as it happens.
    """
    print(*args, flush=True)


def _validate_extra_cycles(extra_cycles: int | None) -> None:
    """Reject a negative explicit ``--extra-cycles`` count.

    Shared by ``resume`` and ``measure``, which both treat ``extra_cycles``
    as an override for the auto-computed remainder. A negative override would
    otherwise fall through to the ``n_extra <= 0`` no-op branch and report
    "nothing to run" -- a misleading success that silently does no work after
    the user explicitly asked for more cycles. ``None`` (auto-remainder) and
    ``0`` (an explicit no-op) are left to the normal accounting.
    """
    if extra_cycles is not None and int(extra_cycles) < 0:
        raise ValueError(
            f"extra_cycles must not be negative when given, got {extra_cycles}"
        )


def _cycles_target(n_trials_per_walker: int, block_size: int) -> int:
    """Whole WL cycles that fit in a fresh run's per-walker trial budget.

    A cycle is one ``block_size``-step block, so the budget yields
    ``n_trials_per_walker // block_size`` whole cycles. A budget smaller than
    a single block floors to zero: the run would sample nothing yet still
    report completion -- a silent no-op the user never asked for. Reject that
    here so the misconfiguration fails before any sampling work.

    Only ``run`` uses this. ``resume`` and ``measure`` legitimately reach zero
    remaining cycles when already at target, so they keep their own
    accounting.

    Args:
        n_trials_per_walker: Per-walker trial budget from the WL config.
        block_size: Steps per cycle, ``n_atoms * block_size_sweeps``.

    Returns:
        The number of whole cycles, always >= 1.

    Raises:
        ValueError: if the budget is smaller than one block.
    """
    n_cycles = n_trials_per_walker // block_size
    if n_cycles == 0:
        raise ValueError(
            f"n_trials_per_walker ({n_trials_per_walker}) is smaller than one "
            f"block ({block_size} steps), so no WL cycles would run. Increase "
            f"n_trials_per_walker or reduce block_size_sweeps."
        )
    return n_cycles


def _build_ensemble_kwargs(cfg: RewlConfig, moves, n_atoms: int) -> dict:
    block_size = n_atoms * cfg.wl.block_size_sweeps
    # icet's BaseEnsemble does `step % trajectory_write_interval` unguarded
    # and asserts the value is an int (the `is np.inf` identity check icet
    # uses to skip writes does not survive pickling across spawn workers,
    # so we cannot pass np.inf either). Use sys.maxsize as the "disabled"
    # sentinel: it is an int, modulo is cheap, and no realistic step count
    # will reach it so no trajectory rows are written.
    traj_iv = (
        n_atoms * cfg.wl.trajectory_write_interval_sweeps
        if cfg.wl.trajectory_write_interval_sweeps > 0
        else sys.maxsize
    )
    return {
        "moves": moves,
        "schedule": cfg.wl.schedule,
        "fill_factor_limit": cfg.wl.fill_factor_limit,
        "flatness_limit": cfg.wl.flatness_limit,
        "flatness_check_interval": block_size,
        "ensemble_data_write_interval": block_size,
        "trajectory_write_interval": traj_iv,
    }


def build_moves_and_kwargs(cfg: RewlConfig, ce):
    """Replicate the move + kwargs construction used by both run and resume."""
    atoms_gs = build_tiled_groundstate_atoms(n_sc=cfg.system.n_sc)
    n_atoms = len(atoms_gs)
    calc = ClusterExpansionCalculator(atoms_gs.copy(), ce)
    sublattice_index = resolve_anion_sublattice_index(calc)
    moves = build_moves(cfg.system.n_sc, sublattice_index, cfg.moves)
    kwargs = _build_ensemble_kwargs(cfg, moves, n_atoms)
    return atoms_gs, n_atoms, moves, kwargs


def run(cfg: RewlConfig, *, force: bool = False) -> None:
    """Fresh REWL run from a `RewlConfig`."""
    cwd = Path.cwd()
    checkpoint_path = cwd / cfg.checkpoint.filename
    if checkpoint_path.exists() and not force:
        raise RuntimeError(
            f"Checkpoint already exists at {checkpoint_path}. "
            f"Use `rewl resume` to continue, or pass --force to overwrite."
        )

    _status(f"Loading CE from {resolve_ce_path(cfg)}")
    ce = ClusterExpansion.read(str(resolve_ce_path(cfg)))

    atoms_gs, n_atoms, _, ensemble_kwargs = build_moves_and_kwargs(cfg, ce)
    block_size = n_atoms * cfg.wl.block_size_sweeps
    n_cycles_target = _cycles_target(cfg.wl.n_trials_per_walker, block_size)
    n_windows = len(cfg.windows.list)
    _status(
        f"L={cfg.system.n_sc}: {n_atoms} atoms; "
        f"block={block_size} steps ({cfg.wl.block_size_sweeps} sweeps); "
        f"cycles target={n_cycles_target}; "
        f"windows={n_windows}; "
        f"walkers={cfg.windows.walkers_per_window}"
    )

    search_params = SeedSearchParams(
        window_search_penalty=cfg.config_search.window_search_penalty,
        walk_sweeps=cfg.config_search.walk_sweeps,
        max_walks_per_window=cfg.config_search.max_walks_per_window,
        n_workers=cfg.config_search.n_workers,
    )
    _status("Finding starting configurations (parallel search)...")
    atoms_per_window = find_all_window_configs(
        ce=ce,
        n_sc=cfg.system.n_sc,
        windows=cfg.windows.bounds,
        counts=cfg.windows.walkers_per_window,
        energy_spacing=cfg.windows.energy_spacing,
        moves_cfg=cfg.moves,
        params=search_params,
        seed=cfg.random_seed,
    )

    _status("Constructing WangLandauParallelTempering (process pool)...")
    pt = WangLandauParallelTempering.process_pool(
        cluster_expansion=ce,
        atoms=atoms_per_window,
        windows=cfg.windows.bounds,
        energy_spacing=cfg.windows.energy_spacing,
        block_size=block_size,
        random_seed=cfg.random_seed,
        data_container_file=None,
        ensemble_cls=CoordinatedCustomWangLandauEnsemble,
        calculator_cls=FastClusterExpansionCalculator,
        ensemble_kwargs=ensemble_kwargs,
        n_walkers_per_window=cfg.windows.walkers_per_window,
        flatness_mode=cfg.wl.flatness_mode,
        merge_cadence=cfg.wl.merge_cadence,
        one_over_t_gate=cfg.wl.one_over_t_gate,
        bp_stall_multiple=cfg.wl.bp_stall_multiple,
        one_over_t_entry=cfg.wl.one_over_t_entry,
    )
    pt.attach_cycle_callback(WangLandauProgressPrinter(pt.pool, interval=10))
    if cfg.checkpoint.interval_cycles > 0:
        pt.attach_checkpoint_writer(
            str(checkpoint_path),
            interval=cfg.checkpoint.interval_cycles,
        )

    _status(
        f"Running REWL: {n_cycles_target} cycles, "
        f"{block_size} steps/block, {n_windows} windows..."
    )
    t0 = time.perf_counter()
    pt.run(n_cycles=n_cycles_target)
    dt = time.perf_counter() - t0
    _status(f"REWL complete in {dt:.0f} s")

    # Final checkpoint guarantee (even if periodic writes disabled).
    pt.save_checkpoint(str(checkpoint_path))

    _status("Writing analysis artefacts...")
    write_all(pt, cfg)
    _status("Done.")


def resume(cfg: RewlConfig, *, extra_cycles: int | None = None) -> None:
    """Resume a previously-checkpointed REWL run."""
    from mchammer_pt.history import ExchangeHistory, read_hdf5

    _validate_extra_cycles(extra_cycles)
    cwd = Path.cwd()
    checkpoint_path = cwd / cfg.checkpoint.filename
    if not checkpoint_path.exists():
        raise RuntimeError(
            f"No checkpoint at {checkpoint_path}; use `rewl run` to start."
        )

    _status(f"Loading CE from {resolve_ce_path(cfg)}")
    ce = ClusterExpansion.read(str(resolve_ce_path(cfg)))
    _, _, _, ensemble_kwargs = build_moves_and_kwargs(cfg, ce)

    _status(f"Resuming from {checkpoint_path}")
    pt = WangLandauParallelTempering.resume_process_pool(
        str(checkpoint_path),
        cluster_expansion=ce,
        ensemble_cls=CoordinatedCustomWangLandauEnsemble,
        calculator_cls=FastClusterExpansionCalculator,
        ensemble_kwargs=ensemble_kwargs,
    )

    # `resume_process_pool` rebuilds replicas and orchestrator state but
    # does NOT repopulate `pt._history` from the checkpoint, so
    # `pt.history` is None right after resume. Read it back directly
    # from the HDF5 file so we can concatenate it with the next segment.
    prior_history, containers, meta = read_hdf5(str(checkpoint_path))
    # Count completed cycles from the restored walker step, which is
    # cumulative across resumes and correct for legacy padded
    # checkpoints. meta["block_size"] is the block size the walkers
    # actually advanced with. A walker that converges mid-block freezes
    # off a block boundary; completed_cycles counts the cycle it stopped in.
    block_size = int(meta["block_size"])
    n_done = completed_cycles(containers, block_size)
    target_total_cycles = cfg.wl.n_trials_per_walker // block_size
    if extra_cycles is not None:
        n_extra = int(extra_cycles)
    else:
        n_extra = max(0, target_total_cycles - n_done)
    _status(
        f"Cycles done={n_done}, target={target_total_cycles}, "
        f"running {n_extra} more."
    )

    if n_extra > 0:
        pt.attach_cycle_callback(
            WangLandauProgressPrinter(pt.pool, interval=10)
        )
        if cfg.checkpoint.interval_cycles > 0:
            pt.attach_checkpoint_writer(
                str(checkpoint_path),
                interval=cfg.checkpoint.interval_cycles,
            )
        t0 = time.perf_counter()
        pt.run(n_cycles=n_extra)
        dt = time.perf_counter() - t0
        _status(f"REWL complete in {dt:.0f} s")
        pt.save_checkpoint(str(checkpoint_path))
        assert pt.history is not None  # set by pt.run
        history = ExchangeHistory.concatenate(prior_history, pt.history)
    else:
        _status("Already at or beyond target; no additional cycles run.")
        history = prior_history

    _status("Writing analysis artefacts...")
    write_all(pt, cfg, history=history)
    _status("Done.")
