"""Configuration dataclasses and YAML loader for the REWL driver."""
from __future__ import annotations

import builtins
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args

import yaml

Schedule = Literal["1_over_t"]
FlatnessMode = Literal["pooled", "per_walker"]
MergeCadence = Literal["at_halve", "never"]
OneOverTGate = Literal["visit_once", "flatness"]
OneOverTEntry = Literal["window_clock", "f_continuous"]

ALLOWED_SCHEDULES: frozenset[Schedule] = frozenset(get_args(Schedule))
ALLOWED_FLATNESS_MODES: frozenset[FlatnessMode] = frozenset(
    get_args(FlatnessMode)
)
ALLOWED_MERGE_CADENCES: frozenset[MergeCadence] = frozenset(
    get_args(MergeCadence)
)
ALLOWED_ONE_OVER_T_GATES: frozenset[OneOverTGate] = frozenset(
    get_args(OneOverTGate)
)
ALLOWED_ONE_OVER_T_ENTRIES: frozenset[OneOverTEntry] = frozenset(
    get_args(OneOverTEntry)
)

_Option = TypeVar("_Option", bound=str)


@dataclass(frozen=True)
class SystemCfg:
    n_sc: int
    ce: str | None = None
    ce_path: Path | None = None


@dataclass(frozen=True)
class Window:
    lo: float
    hi: float
    walkers: int


@dataclass(frozen=True)
class WindowsCfg:
    energy_spacing: float
    list: tuple[Window, ...]

    @property
    def bounds(self) -> builtins.list[tuple[float, float]]:
        return [(w.lo, w.hi) for w in self.list]

    @property
    def walkers_per_window(self) -> builtins.list[int]:
        return [w.walkers for w in self.list]


@dataclass(frozen=True)
class WlCfg:
    flatness_limit: float
    fill_factor_limit: float
    schedule: Schedule
    flatness_mode: FlatnessMode
    merge_cadence: MergeCadence
    n_trials_per_walker: int
    block_size_sweeps: int
    trajectory_write_interval_sweeps: int
    one_over_t_gate: OneOverTGate = "visit_once"
    bp_stall_multiple: float = 4.0
    one_over_t_entry: OneOverTEntry = "window_clock"


@dataclass(frozen=True)
class MoveSpec:
    type: str
    weight: float


@dataclass(frozen=True)
class MovesCfg:
    list: tuple[MoveSpec, ...]


@dataclass(frozen=True)
class ConfigSearchCfg:
    n_workers: int | None
    window_search_penalty: float
    walk_sweeps: int
    max_walks_per_window: int


@dataclass(frozen=True)
class CheckpointCfg:
    filename: str
    interval_cycles: int


@dataclass(frozen=True)
class MeasurementCfg:
    checkpoint_filename: str
    observer_interval: int
    n_measure_cycles: int
    checkpoint_interval_cycles: int
    ops: tuple[str, ...]


@dataclass(frozen=True)
class RewlConfig:
    random_seed: int
    system: SystemCfg
    windows: WindowsCfg
    wl: WlCfg
    moves: MovesCfg
    config_search: ConfigSearchCfg
    checkpoint: CheckpointCfg
    measurement: MeasurementCfg | None = None
    source_path: Path = field(default=Path("."))


def _wl_option(
    wl_raw: Mapping[str, Any], key: str, allowed: Collection[_Option]
) -> _Option:
    """Return the ``wl`` setting ``key``, checked against its allowed values.

    Args:
        wl_raw: The ``wl`` section of the config.
        key: Name of the setting.
        allowed: The values the setting may take.

    Returns:
        The member of ``allowed`` equal to the setting.

    Raises:
        KeyError: if ``key`` is absent from ``wl_raw``.
        ValueError: if the setting is not in ``allowed``.
    """
    value = str(wl_raw[key])
    for option in allowed:
        if option == value:
            return option
    raise ValueError(f"wl.{key}={value!r} not in {sorted(allowed)}")


def load_yaml(path: str | Path) -> RewlConfig:
    """Parse a YAML config file into a validated `RewlConfig`."""
    path = Path(path).resolve()
    with open(path, "r") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    system_raw = raw["system"]
    ce = system_raw.get("ce")
    ce_path_raw = system_raw.get("ce_path")
    if (ce is None) == (ce_path_raw is None):
        raise ValueError(
            "system: exactly one of 'ce' (named preset) and 'ce_path' "
            "(filesystem path) must be set."
        )
    if ce_path_raw is not None:
        ce_path = Path(ce_path_raw)
        if not ce_path.is_absolute():
            ce_path = (path.parent / ce_path).resolve()
    else:
        ce_path = None
    system = SystemCfg(n_sc=int(system_raw["n_sc"]), ce=ce, ce_path=ce_path)
    if system.n_sc <= 0:
        raise ValueError(f"system.n_sc must be > 0, got {system.n_sc}")

    win_raw = raw["windows"]
    spacing = float(win_raw["energy_spacing"])
    if spacing <= 0:
        raise ValueError(
            f"windows.energy_spacing must be > 0, got {spacing}"
        )
    window_entries = []
    for entry in win_raw["list"]:
        if len(entry) != 3:
            raise ValueError(
                f"windows.list entries must be [lo, hi, walkers], "
                f"got {entry!r}"
            )
        lo, hi, walkers = entry
        if not (float(lo) < float(hi)):
            raise ValueError(
                f"windows.list entry {entry!r}: require lo < hi"
            )
        if int(walkers) < 1:
            raise ValueError(
                f"windows.list entry {entry!r}: walkers must be >= 1"
            )
        window_entries.append(
            Window(lo=float(lo), hi=float(hi), walkers=int(walkers))
        )
    if len(window_entries) < 1:
        raise ValueError("windows.list must contain at least one window")
    for i in range(1, len(window_entries)):
        prev = window_entries[i - 1]
        cur = window_entries[i]
        if cur.lo >= prev.hi:
            raise ValueError(
                f"windows {i - 1} and {i} do not overlap: "
                f"prev.hi={prev.hi}, cur.lo={cur.lo}"
            )
    windows = WindowsCfg(
        energy_spacing=spacing,
        list=tuple(window_entries),
    )

    wl_raw = {
        "one_over_t_gate": "visit_once",
        "one_over_t_entry": "window_clock",
        **raw["wl"],
    }
    wl = WlCfg(
        flatness_limit=float(wl_raw["flatness_limit"]),
        fill_factor_limit=float(wl_raw["fill_factor_limit"]),
        schedule=_wl_option(wl_raw, "schedule", ALLOWED_SCHEDULES),
        flatness_mode=_wl_option(
            wl_raw, "flatness_mode", ALLOWED_FLATNESS_MODES
        ),
        merge_cadence=_wl_option(
            wl_raw, "merge_cadence", ALLOWED_MERGE_CADENCES
        ),
        n_trials_per_walker=int(wl_raw["n_trials_per_walker"]),
        block_size_sweeps=int(wl_raw["block_size_sweeps"]),
        trajectory_write_interval_sweeps=int(
            wl_raw["trajectory_write_interval_sweeps"]
        ),
        one_over_t_gate=_wl_option(
            wl_raw, "one_over_t_gate", ALLOWED_ONE_OVER_T_GATES
        ),
        bp_stall_multiple=float(wl_raw.get("bp_stall_multiple", 4.0)),
        one_over_t_entry=_wl_option(
            wl_raw, "one_over_t_entry", ALLOWED_ONE_OVER_T_ENTRIES
        ),
    )
    if not (0.0 < wl.flatness_limit < 1.0):
        raise ValueError(
            f"wl.flatness_limit must be in (0, 1), got {wl.flatness_limit}"
        )
    if wl.fill_factor_limit <= 0:
        raise ValueError(
            f"wl.fill_factor_limit must be > 0, got {wl.fill_factor_limit}"
        )
    if not math.isfinite(wl.bp_stall_multiple) or wl.bp_stall_multiple <= 0:
        raise ValueError(
            f"wl.bp_stall_multiple must be a finite positive number, "
            f"got {wl.bp_stall_multiple}"
        )
    if wl.n_trials_per_walker <= 0:
        raise ValueError(
            f"wl.n_trials_per_walker must be > 0, "
            f"got {wl.n_trials_per_walker}"
        )
    if wl.block_size_sweeps <= 0:
        raise ValueError(
            f"wl.block_size_sweeps must be > 0, got {wl.block_size_sweeps}"
        )
    if wl.trajectory_write_interval_sweeps < 0:
        raise ValueError(
            f"wl.trajectory_write_interval_sweeps must be >= 0, "
            f"got {wl.trajectory_write_interval_sweeps}"
        )

    # Avoid a top-level circular import — the nbo2f module imports from
    # chain_geometry/mchammer_moves which are heavy. Lazy import here
    # keeps `load_yaml` cheap for tests that don't need icet loaded.
    from nbo2f_analysis.rewl.nbo2f import ALLOWED_MOVE_TYPES

    moves_raw = raw.get("moves")
    if moves_raw is None:
        raise ValueError("moves: section is required in the config")
    if not isinstance(moves_raw, list) or not moves_raw:
        raise ValueError(
            f"moves: must be a non-empty list of {{type, weight}} entries, "
            f"got {moves_raw!r}"
        )
    seen_types: set[str] = set()
    move_specs: list[MoveSpec] = []
    for i, entry in enumerate(moves_raw):
        if not isinstance(entry, dict):
            raise ValueError(
                f"moves[{i}] must be a {{type, weight}} dict, got {entry!r}"
            )
        extra = set(entry) - {"type", "weight"}
        if extra or set(entry) != {"type", "weight"}:
            raise ValueError(
                f"moves[{i}] must have exactly the keys 'type' and 'weight', "
                f"got {sorted(entry)}"
            )
        type_ = str(entry["type"])
        if type_ not in ALLOWED_MOVE_TYPES:
            raise ValueError(
                f"moves[{i}].type={type_!r} not recognised. "
                f"Allowed: {sorted(ALLOWED_MOVE_TYPES)}"
            )
        if type_ in seen_types:
            raise ValueError(
                f"moves[{i}].type={type_!r} appears more than once"
            )
        seen_types.add(type_)
        weight = float(entry["weight"])
        if not (weight > 0.0):
            raise ValueError(
                f"moves[{i}].weight must be > 0, got {weight}"
            )
        move_specs.append(MoveSpec(type=type_, weight=weight))
    moves_cfg = MovesCfg(list=tuple(move_specs))

    cs_raw = raw["config_search"]
    cs = ConfigSearchCfg(
        n_workers=(
            int(cs_raw["n_workers"])
            if cs_raw.get("n_workers") is not None
            else None
        ),
        window_search_penalty=float(cs_raw["window_search_penalty"]),
        walk_sweeps=int(cs_raw["walk_sweeps"]),
        max_walks_per_window=int(cs_raw["max_walks_per_window"]),
    )
    if cs.n_workers is not None and cs.n_workers < 1:
        raise ValueError(
            f"config_search.n_workers must be >= 1 when set, "
            f"got {cs.n_workers}"
        )
    if not (cs.window_search_penalty > 0):
        raise ValueError(
            f"config_search.window_search_penalty must be > 0, "
            f"got {cs.window_search_penalty}"
        )
    if cs.walk_sweeps < 1:
        raise ValueError(
            f"config_search.walk_sweeps must be >= 1, got {cs.walk_sweeps}"
        )
    if cs.max_walks_per_window < 1:
        raise ValueError(
            f"config_search.max_walks_per_window must be >= 1, "
            f"got {cs.max_walks_per_window}"
        )
    max_walkers: int = max(windows.walkers_per_window)
    if cs.max_walks_per_window < max_walkers:
        raise ValueError(
            f"config_search.max_walks_per_window ({cs.max_walks_per_window}) "
            f"must be >= the largest window walker count ({max_walkers}); "
            f"a window gains at most one config per walk round."
        )

    ck_raw = raw["checkpoint"]
    ckpt = CheckpointCfg(
        filename=str(ck_raw["filename"]),
        interval_cycles=int(ck_raw["interval_cycles"]),
    )
    if ckpt.interval_cycles < 0:
        raise ValueError(
            f"checkpoint.interval_cycles must be >= 0, "
            f"got {ckpt.interval_cycles}"
        )

    measurement_raw = raw.get("measurement")
    measurement: MeasurementCfg | None = None
    if measurement_raw is not None:
        # Lazy import: chain_order_observer pulls chainorder/mchammer/ase,
        # so only load it when a measurement section is present -- keeps
        # load_yaml cheap for DOS-only configs.
        from nbo2f_analysis.chain_order_observer import ALLOWED_OPS

        ckpt_fn = str(measurement_raw["checkpoint_filename"])
        if not ckpt_fn:
            raise ValueError(
                "measurement.checkpoint_filename must be non-empty"
            )
        if ckpt_fn == ckpt.filename:
            raise ValueError(
                f"measurement.checkpoint_filename ({ckpt_fn!r}) must differ "
                f"from checkpoint.filename"
            )
        observer_interval = int(measurement_raw["observer_interval"])
        if observer_interval <= 0:
            raise ValueError(
                f"measurement.observer_interval must be > 0, "
                f"got {observer_interval}"
            )
        n_measure_cycles = int(measurement_raw["n_measure_cycles"])
        if n_measure_cycles <= 0:
            raise ValueError(
                f"measurement.n_measure_cycles must be > 0, "
                f"got {n_measure_cycles}"
            )
        ckpt_iv = int(measurement_raw["checkpoint_interval_cycles"])
        if ckpt_iv < 0:
            raise ValueError(
                f"measurement.checkpoint_interval_cycles must be >= 0, "
                f"got {ckpt_iv}"
            )
        ops_raw = measurement_raw.get("ops")
        if ops_raw is None:
            raise ValueError("measurement.ops is required")
        if not isinstance(ops_raw, list) or not ops_raw:
            raise ValueError(
                f"measurement.ops must be a non-empty list, got {ops_raw!r}"
            )
        ops = tuple(str(o) for o in ops_raw)
        if len(set(ops)) != len(ops):
            raise ValueError(
                f"measurement.ops contains duplicates: {ops}"
            )
        unknown = set(ops) - ALLOWED_OPS
        if unknown:
            raise ValueError(
                f"measurement.ops {sorted(unknown)} not in ALLOWED_OPS "
                f"{sorted(ALLOWED_OPS)}"
            )
        measurement = MeasurementCfg(
            checkpoint_filename=ckpt_fn,
            observer_interval=observer_interval,
            n_measure_cycles=n_measure_cycles,
            checkpoint_interval_cycles=ckpt_iv,
            ops=ops,
        )

    return RewlConfig(
        random_seed=int(raw["random_seed"]),
        system=system,
        windows=windows,
        wl=wl,
        moves=moves_cfg,
        config_search=cs,
        checkpoint=ckpt,
        measurement=measurement,
        source_path=path,
    )


def resolve_ce_path(cfg: RewlConfig) -> Path:
    """Return an absolute filesystem path to the CE file referenced by `cfg`."""
    if cfg.system.ce_path is None and cfg.system.ce is None:
        raise ValueError(
            "system: neither 'ce' nor 'ce_path' is set; cannot resolve CE."
        )
    if cfg.system.ce_path is not None:
        if not cfg.system.ce_path.is_file():
            raise FileNotFoundError(
                f"CE path not found: {cfg.system.ce_path}"
            )
        return cfg.system.ce_path
    # Bundled preset: resolve via the package's bundled data directory.
    pkg_data_root = Path(__file__).resolve().parent.parent / "data" / "ces"
    candidate = pkg_data_root / f"{cfg.system.ce}.ce"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Bundled CE preset {cfg.system.ce!r} not found at {candidate}"
        )
    return candidate
