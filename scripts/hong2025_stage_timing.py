"""Time every stage of the Hong reproduction, Monte Carlo against the fast likelihood.

Copy this file into a copy of docs/examples/wppm and run it there. The 2 reproduction
scripts write fits/ and plots/ next to themselves, so the copy keeps the committed
fits untouched. Writes stage_timing_<label>.json and prints a markdown table.

    cp -r docs/examples/wppm ~/timing/wppm
    cp scripts/hong2025_stage_timing.py ~/timing/wppm/
    cd ~/timing/wppm
    python hong2025_stage_timing.py --label gpu --mode full --threshold-settings paper
    JAX_PLATFORMS=cpu python hong2025_stage_timing.py --label cpu --skip-mc-refit ...

Threshold stages (2, 4, 5) run twice per likelihood: rep 0 includes compilation.
Stage 4 and 5 both invert the fast-likelihood fit from stage 3, so the 2 rows of
a stage differ only in the likelihood used for the inversion.
Every stage function ends in np.asarray(...), which waits for the device, so the
timers stop after the computation finished.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path.cwd()))

import hong2025_reproduction as mcmod  # noqa: E402
import hong2025_reproduction_fast_neural as fastmod  # noqa: E402
import jax  # noqa: E402
import jaxlib  # noqa: E402
import matplotlib.figure  # noqa: E402

from psyphy.data.published import hong2025  # noqa: E402

ROWS: list[dict] = []
SAVEFIG = {"s": 0.0}

_orig_savefig = matplotlib.figure.Figure.savefig


def _timed_savefig(self, *a, **kw):
    t0 = time.perf_counter()
    out = _orig_savefig(self, *a, **kw)
    SAVEFIG["s"] += time.perf_counter() - t0
    return out


matplotlib.figure.Figure.savefig = _timed_savefig


def timed(stage, likelihood, rep, fn, *args):
    SAVEFIG["s"] = 0.0
    print(f"\n##### {stage} | {likelihood} | rep {rep}", flush=True)
    t0 = time.perf_counter()
    out = fn(*args)
    total = time.perf_counter() - t0
    ROWS.append(
        {
            "stage": stage,
            "likelihood": likelihood,
            "rep": rep,
            "total_s": round(total, 2),
            "savefig_s": round(SAVEFIG["s"], 2),
            "compute_s": round(total - SAVEFIG["s"], 2),
        }
    )
    print(
        f"##### {stage} | {likelihood} | rep {rep}: {total:.2f} s "
        f"(savefig {SAVEFIG['s']:.2f} s)",
        flush=True,
    )
    return out


class _FastThresholds(types.ModuleType):
    """hong2025 with build_paper_model swapped for the fast-likelihood model."""

    def __getattr__(self, name):
        return getattr(hong2025, name)

    @staticmethod
    def build_paper_model(mc_samples=None):
        return fastmod.build_fast_model()


def with_fast_thresholds(fn):
    def run(*args):
        fastmod.hong2025 = _FastThresholds("hong2025_fast")
        try:
            return fn(*args)
        finally:
            fastmod.hong2025 = hong2025

    return run


def environment() -> dict:
    env = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "devices": [str(d) for d in jax.devices()],
        "matmul_precision": str(jax.config.jax_default_matmul_precision),
        "x64": bool(jax.config.read("jax_enable_x64")),
        "os_cpu_count": os.cpu_count(),
        "usable_cpus": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
        "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS"),
    }
    if Path("/proc/cpuinfo").exists():
        names = [
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ]
        env["cpu_model"] = names[0] if names else None
    else:
        env["cpu_model"] = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    try:
        env["gpu"] = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
    except FileNotFoundError:
        env["gpu"] = None
    try:
        env["jax_environment"] = jax.print_environment_info(return_string=True)
    except Exception as e:  # older JAX
        env["jax_environment"] = repr(e)
    try:
        env["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(fastmod.__file__).parent,
        ).stdout.strip()
    except FileNotFoundError:
        env["git_commit"] = None
    return env


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--mode", default="full", choices=sorted(fastmod.MODES))
    p.add_argument(
        "--threshold-settings",
        default="paper",
        choices=sorted(fastmod.THRESHOLD_SETTINGS),
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument(
        "--skip-mc-refit",
        action="store_true",
        help="skip stage 3 with Monte Carlo (hours on a CPU)",
    )
    p.add_argument(
        "--offline",
        type=Path,
        default=None,
        metavar="CACHE_DIR",
        help="answer hong2025.fetch from this cache directory",
    )
    a = p.parse_args()

    env = environment()
    print(
        json.dumps({k: v for k, v in env.items() if k != "jax_environment"}, indent=1)
    )
    thr = fastmod.THRESHOLD_SETTINGS[a.threshold_settings]
    s = a.subject

    if a.offline:
        d = a.offline
        cached = {
            "trials": d / f"trial_data_pooled_by_type_sub{s}.csv",
            "weights": d / f"Bestfit_W_sub{s}.csv",
            "thres_ellipses": d / f"Thres_ellipses_sub{s}.csv",
            "noise_ellipses": d / f"Noise_ellipses_sub{s}.csv",
        }
        paths = timed("0 fetch", "-", 0, lambda: cached)
    else:
        paths = timed("0 fetch", "-", 0, hong2025.fetch, s)

    timed("1 exact check", "-", 0, fastmod.stage1_exact_check, paths)

    for rep in range(a.repeats):
        timed("2 thresholds W_org", "mc", rep, fastmod.stage2_thresholds, paths, thr, s)
        timed(
            "2 thresholds W_org",
            "fast",
            rep,
            with_fast_thresholds(fastmod.stage2_thresholds),
            paths,
            thr,
            s,
        )

    cfg = fastmod.MODES[a.mode]
    fit_path = timed(
        "3 refit", "fast", 0, fastmod.stage3_refit, paths, cfg, a.mode, a.seed, s
    )
    if not a.skip_mc_refit:
        timed(
            "3 refit",
            "mc",
            0,
            mcmod.stage3_refit,
            paths,
            mcmod.MODES[a.mode],
            a.mode,
            a.seed,
            s,
        )

    for rep in range(a.repeats):
        timed(
            "4 thresholds our fit",
            "mc",
            rep,
            fastmod.stage4_end_to_end,
            paths,
            fit_path,
            a.mode,
            thr,
            s,
        )
        timed(
            "4 thresholds our fit",
            "fast",
            rep,
            with_fast_thresholds(fastmod.stage4_end_to_end),
            paths,
            fit_path,
            a.mode,
            thr,
            s,
        )
    for rep in range(a.repeats):
        timed(
            "5 bootstrap envelope",
            "mc",
            rep,
            fastmod.stage5_bootstrap_envelope,
            paths,
            fit_path,
            thr,
            s,
        )
        timed(
            "5 bootstrap envelope",
            "fast",
            rep,
            with_fast_thresholds(fastmod.stage5_bootstrap_envelope),
            paths,
            fit_path,
            thr,
            s,
        )

    out = Path(f"stage_timing_{a.label}.json")
    out.write_text(
        json.dumps(
            {
                "label": a.label,
                "args": {k: str(v) for k, v in vars(a).items()},
                "env": env,
                "rows": ROWS,
            },
            indent=1,
        )
    )
    print(
        f"\n| stage | likelihood | rep | total s | savefig s | compute s |  ({a.label})"
    )
    print("|---|---|---|---|---|---|")
    for r in ROWS:
        print(
            f"| {r['stage']} | {r['likelihood']} | {r['rep']} | {r['total_s']} "
            f"| {r['savefig_s']} | {r['compute_s']} |"
        )
    print(f"\nwrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
