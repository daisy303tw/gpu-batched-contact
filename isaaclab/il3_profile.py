"""Where the time of one Isaac Lab 3.0 policy step goes on the GPU (2026-10-28).

Same setup as il3_bench.py (official task, random actions, Isaac Lab's own backend selector), then:
  1. --steps policy steps timed with a CUDA sync before and after (no profiler), as in il3_bench.py;
  2. --prof_steps more policy steps under torch.profiler (CUPTI: every CUDA kernel, memcpy and memset of the process,
     including the kernels inside Newton's CUDA graph and PhysX's), each step wrapped in record_function("step_k")
     and synced at the end, exported as a Chrome trace (.trace.json.gz) and analysed by il3_profile_analyze.py.
For Newton also the particle and color counts (VBD solves one color group after another; points of one color in
parallel) and whether Isaac Lab captured the physics step in a CUDA graph.

    python il3_profile.py --task Isaac-Lift-Cloth-Franka --num_envs 256 \\
        --out $OUT_DIR/prof/cloth_newton_n256
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import shutil
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import il3_listidx  # noqa: E402,F401  (list-index overrides such as ...solver_cfg.proxies.0.collide_interval)
from il3_contacts import contact_lists  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--warmup", type=int, default=30)
parser.add_argument("--steps", type=int, default=50, help="Timed policy steps without the profiler.")
parser.add_argument("--prof_steps", type=int, default=5, help="Policy steps under torch.profiler.")
parser.add_argument("--out", required=True, help="Output path without extension.")
parser.add_argument("--early_kineto", action="store_true", help="Start torch's CUPTI subscriber before Kit (PhysX).")
parser.add_argument("--dump_particles", action="store_true", help="Newton: save particle positions after the timed steps.")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=[])
args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def newton_info():
    info = {}
    try:
        from isaaclab_newton.physics.newton_manager import NewtonManager as NM
    except Exception as e:  # PhysX run
        return {"error": repr(e)[:200]}
    try:
        info["solver"] = type(NM._solver).__name__
        info["cuda_graph"] = NM._graph is not None
        info["num_substeps"] = int(NM._num_substeps)
        info["decimation"] = int(NM._decimation)
    except Exception as e:
        info["manager_error"] = repr(e)[:200]
    try:
        model = NM.backend.model
        info["particle_count"] = int(model.particle_count)
        info["body_count"] = int(model.body_count)
        info["shape_count"] = int(model.shape_count)
        info["tri_count"] = int(model.tri_count)
        groups = model.particle_color_groups
        info["n_colors"] = len(groups)
        info["color_sizes"] = [int(g.size) for g in groups]
    except Exception as e:
        info["model_error"] = repr(e)[:200]
    info["contact_lists"] = contact_lists(NM)
    return info


def main():
    torch.manual_seed(42)
    if args.early_kineto:
        # PhysX runs: something on the Kit / PhysX path subscribes to CUPTI first and torch.profiler then records no
        # CUDA activity (CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED); initialise torch's CUPTI subscriber first.
        with profile(activities=[ProfilerActivity.CUDA]):
            torch.zeros(1, device="cuda")
    t0 = time.perf_counter()
    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    args.device = env_cfg.sim.device
    physics = type(env_cfg.sim.physics).__name__
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        import il3_fast_contacts  # experimental contact changes, only when IL3_* environment variables ask for them

        fast = il3_fast_contacts.apply()
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        env.reset()
        u = env.unwrapped
        build_s = time.perf_counter() - t0

        def step():
            act = 2 * torch.rand(env.action_space.shape, device=u.device) - 1
            with torch.inference_mode():
                env.step(act)

        step_ms = []
        for k in range(args.warmup + args.steps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            step()
            torch.cuda.synchronize()
            if k >= args.warmup:
                step_ms.append((time.perf_counter() - t) * 1000)

        if args.dump_particles:
            from isaaclab_newton.physics.newton_manager import NewtonManager as NM

            np.save(args.out + ".particle_q.npy", NM.backend.state_0.particle_q.numpy())

        prof_ms = []
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for k in range(args.prof_steps):
                torch.cuda.synchronize()
                t = time.perf_counter()
                with record_function(f"step_{k}"):
                    step()
                    torch.cuda.synchronize()
                prof_ms.append((time.perf_counter() - t) * 1000)
        raw = args.out + ".trace.json"
        prof.export_chrome_trace(raw)
        with open(raw, "rb") as fi, gzip.open(raw + ".gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(raw)

        summary = dict(task=args.task, hydra_args=hydra_args, physics=physics, num_envs=int(u.num_envs),
                       physics_dt=float(u.physics_dt), decimation=int(u.cfg.decimation), build_s=round(build_s, 1),
                       step_ms_median=float(np.median(step_ms)), step_ms_p90=float(np.percentile(step_ms, 90)),
                       prof_step_ms=[round(x, 2) for x in prof_ms], newton=newton_info(),
                       fast_contacts=fast)
        with open(args.out + ".json", "w") as f:
            json.dump(dict(summary, step_ms=step_ms), f)
        print("IL3_JSON " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
