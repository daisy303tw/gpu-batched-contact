# Characterizing and Accelerating Contact Processing in GPU-Batched Robot Simulation

Code, build scripts and run scripts for the paper of the same title (NTU Parallel Programming 2026 MiniConf).

GPU-batched physics simulators step thousands of robot environments in the same kernel launches to produce training
data for reinforcement learning, but tasks with many touching objects remain slow. The paper profiles PhysX and Newton
on official manipulation tasks and finds that the time goes to a small part of contact processing. It then speeds this
part up in two ways. Validated workload reductions remove contact work the task does not need: a shape rule that keeps
Newton's full-surface cloth contact only for shapes thinner than the cloth's median edge, and a guarded search over
cheaper PhysX collision shapes. Exact changes keep every contact: an order-preserving O(k) contact-force
accumulation, thread capping of Newton's contact-detection kernels, culled contact generation for Newton 1.6.1, and
world tiling (splitting the batch into smaller simulations).

None of this code edits a simulator's source. The Newton kernels are generated at run time from the installed Newton's
own source text with a small rewrite and swapped in; the PhysX changes are applied to the USD stage before the
simulation starts.

## Hardware

| GPU | Used for |
|---|---|
| NVIDIA RTX PRO 6000 Blackwell Workstation Edition (188 SMs, 128 MB L2, 96 GB) | every number in the paper's main text, tables and figures |
| NVIDIA RTX PRO 6000 Blackwell Max-Q (300 W), GeForce RTX 5090, GeForce RTX 4090 | thread capping and tiling on other GPUs (added after review) |
| NVIDIA RTX 6000 Ada Generation | multi-seed 2-substep training runs (added after review; three runs shared one GPU, so compare iterations, not time) |

Driver 595.84 for the main GPU (CUDA 13.0 for the Isaac Lab 3.0 and Isaac Lab main environments). Linux x86-64; we
used Ubuntu 22.04.

The timing runs assume that nothing else computes on the GPU (paper, Section 3.1). The run scripts print a warning when
they see another compute process on the selected GPU; repeat any run that printed it. Training runs were not held to
this rule.

## Software

Four Python environments, each built by one script in `scripts/`:

| Environment | Built by | Versions (as recorded in our runs) | Used for |
|---|---|---|---|
| `pp_newton_161` | `install_newton_bench.sh` | Python 3.12.15, newton 1.6.1, warp-lang 1.19.0 (numpy 2.5.4) | standalone benchmark |
| `pp_newton_180rc2` | `install_newton_bench.sh` | Python 3.12.15, newton 1.8.0rc2, warp-lang 1.19.0 (numpy 2.5.4) | standalone benchmark |
| `isaaclab3` | `install_isaaclab3.sh` | Python 3.12.15, isaaclab 3.0.0, isaacsim 6.2.0.0, newton 1.6.1, warp-lang 1.17.0, mujoco / mujoco-warp 3.12.0, torch 2.11.0+cu130, rsl-rl-lib 5.5.1 | Lift-Cloth and Lift-Soft on Newton 1.6.1 |
| `isaaclab_main` | `install_isaaclab_main.sh` | Isaac Lab main at commit `3e7e613` (2026-11-17), whose lock file pins Newton commit `3f428bf` (reports 1.9.0.dev0), warp-lang 1.17.0, mujoco-warp 3.17.0, torch 2.11.0+cu130 | Newton 1.9 runs (Sections 5.1, 5.2, 7; multi-seed 2-substep runs) |

**Specific commits.** Everything that the paper reports for Newton 1.9 (Section 7, the last sentences of Sections 5.1
and 5.2, and the multi-seed 2-substep runs on Newton 1.9) needs exactly Isaac Lab `3e7e6137089d1db8823f3011941ab1ee73cc9954`
with Newton `3f428bf1a7183d3d9a10cc17241e8a9eac3841eb`. `install_isaaclab_main.sh` checks out that commit; `uv sync`
then installs the pinned Newton. We have not tested an environment built another way. The kernel generators
(`newton/gen_cull.py`, `newton/gen_gather.py`) rewrite the installed Newton's source text and are written for 1.6.1
and 1.8.0rc2; they will likely fail on other versions.

The PhysX experiments used a fifth environment (Python 3.11.17, isaacsim 5.1.0.0, isaaclab 2.3.2.post1, torch
2.7.0+cu128; PhysX 5.6) together with the Play2Perfect scene scripts, which are not part of this release (see
"Not included").

## Install

All scripts read their settings from environment variables (`scripts/env.sh`):

| Variable | Default | Meaning |
|---|---|---|
| `GPU` | `0` | GPU index (or UUID) to use; sets `CUDA_VISIBLE_DEVICES` |
| `ENVS_DIR` | `<repo>/envs` | where the environments are created |
| `OUT_DIR` | `<repo>/out` | where logs and results go |
| `PY161`, `PY180`, `PY_IL3`, `PY_MAIN` | under `ENVS_DIR` | interpreters of the four environments, if you built them elsewhere |
| `SEEDS` | depends on the script | training seeds, space-separated |

```bash
bash scripts/install_newton_bench.sh     # needs python3.12; minutes
bash scripts/install_isaaclab3.sh        # needs uv; downloads Isaac Sim (tens of GB)
bash scripts/install_isaaclab_main.sh    # needs uv and git
bash scripts/run_newton_bench.sh setup   # generate the culling / gather kernels from the installed Newton
bash scripts/run_launch_shape.sh setup   # kernel variants for the thread-capping runs
bash scripts/run_isaaclab_train.sh setup # culling / capping kernels for the isaaclab3 environment
```

Isaac Sim asks you to accept its EULA on first start. The scripts do not accept it for you; export
`OMNI_KIT_ACCEPT_EULA=yes` yourself if you accept it. If Isaac Sim fails to load `libXt` or `libGLU`, install the
system packages (Ubuntu: `libxt6 libglu1-mesa`).

## Paper item → script → command

All commands run from the repository root; prefix them with e.g. `GPU=1 OUT_DIR=/data/runs` as needed.

| Paper | Script | Command |
|---|---|---|
| Figure 1 | (screenshots) | not reproduced by code |
| Figure 2, Table 1 (PhysX, Play2Perfect) | not included | needs the Play2Perfect scene scripts (see "Not included"); `figs/make_figs.py` draws Figure 2 from their output |
| Figure 3, Table 2 (Lift-Cloth time per policy step, Newton 1.6.1) | `run_isaaclab_profile.sh` | `bash scripts/run_isaaclab_profile.sh` |
| Figure 4 (cost per environment vs. batch size) | `run_newton_bench.sh` | `bash scripts/run_newton_bench.sh scaling` then `bash scripts/make_figs.sh` |
| Section 3.4 / 5.2 (why the cost grows; tiling with the other changes) | `run_newton_bench.sh`, `newton/knee4_analyze.py` | `bash scripts/run_newton_bench.sh tiling` |
| Table 3, Figure 6 (frame time per configuration) | `run_newton_bench.sh` | `bash scripts/run_newton_bench.sh table` then `bash scripts/make_figs.sh` |
| Table 3 row "1.6.1 + cap"; Section 5.1 "Thread capping and culling" | `run_launch_shape.sh` | `bash scripts/run_launch_shape.sh check` and `... run` (`copy_mb188` vs. `copy`) |
| Sections 5.1, 5.2 (shape rule and tiling on Newton 1.9) | `run_newton19.sh` | `bash scripts/run_newton19.sh` |
| Section 5.3 (exactness of culling and sorted gather) | `run_newton_bench.sh` | `bash scripts/run_newton_bench.sh exact` |
| Table 4 (Lift-Cloth training, 8 substeps) | `run_isaaclab_train.sh` | see "Table 4" below |
| Table 4, ms/step column | `run_isaaclab_profile.sh` | `ENVS=2048 SUBSTEPS=8 MODES="none auto all" bash scripts/run_isaaclab_profile.sh` |
| Table 5 (Lift-Soft training) | `run_isaaclab_train.sh` | see "Table 5" below |
| Section 5.4 (kernel time and culling statistics with a trained policy) | `isaaclab/il3_kprof.py`, `isaaclab/il3_cullstat.py` | usage in each file's docstring (wrappers around `il3_eval.py`) |
| Table 6 (guarded PhysX search) | `run_physx_search.sh` | needs the Play2Perfect scene scripts and a policy; see the script header |
| Section 7 ("Settings can matter more than kernels", Newton 1.9) | `run_multiseed_2substep.sh` | `ITERS=601 bash scripts/run_multiseed_2substep.sh newton19 none "42 43 44 45 48 49"` |
| Multi-seed 2-substep runs (added after review) | `run_multiseed_2substep.sh` | `bash scripts/run_multiseed_2substep.sh newton161` and `... newton19` |
| GPUs other than the main one (added after review) | `run_launch_shape.sh`, `run_newton_bench.sh` | the same commands with `GPU=<index>`; set `SMS=<SM count>` for the block counts of `run_launch_shape.sh` |

Training settings are environment variables of `scripts/run_isaaclab_train.sh` (header of the script):
`STACK=il3|main`, `MODE=none|gk|auto|all|cap` (none = the task as shipped; auto = shape rule + list-order O(k)
gather; all = auto + culling; cap = auto + thread capping), `PADS=ship|m` (finger-pad stiffness / damping as shipped,
or mass-scaled as in Section 7), `TASK`, `NUM_ENVS`, `ITERS`, `SEEDS`, `SUBSTEPS`, `EVAL_ITERS`, `EVAL_SUBSTEPS`,
`PARALLEL`. Every run ends with a line `TTT ...` (GPU time to 50 / 90 / 95% training success, `isaaclab/ttt.py`) and
evaluations of the checkpoints in the task's original setting (`IL3_EVAL {...}` lines).

### Table 4

Lift-Cloth, Newton 1.6.1, 2,048 environments, 8 substeps; one run per row.

```bash
MODE=none SEEDS="44 45" ITERS=1500 bash scripts/run_isaaclab_train.sh run   # original
MODE=auto SEEDS=45      ITERS=800  bash scripts/run_isaaclab_train.sh run   # rule
MODE=all  SEEDS=44      ITERS=1500 bash scripts/run_isaaclab_train.sh run   # rule + cull
MODE=all  SEEDS=45      ITERS=800  bash scripts/run_isaaclab_train.sh run
MODE=cap  SEEDS="44 45" ITERS=501  bash scripts/run_isaaclab_train.sh run   # rule + cap
```

### Table 5

Lift-Soft, Newton 1.6.1, the task's own 2 substeps, 3,000 iterations.

```bash
TASK=Isaac-Lift-Soft-Franka SUBSTEPS= EVAL_SUBSTEPS= ITERS=3000 SEEDS="42 43 44" MODE=none bash scripts/run_isaaclab_train.sh run
TASK=Isaac-Lift-Soft-Franka SUBSTEPS= EVAL_SUBSTEPS= ITERS=3000 SEEDS="42 43 44" MODE=auto bash scripts/run_isaaclab_train.sh run
```

### Section 7, the task as shipped on Newton 1.9

The comparison runs with the task's own pads and 8 substeps (seeds 42-47; our runs had at least 501 iterations):

```bash
STACK=main MODE=none PADS=ship SUBSTEPS=8 SEEDS="42 43 44 45 46 47" ITERS=501 EVAL_ITERS="300 400 500" bash scripts/run_isaaclab_train.sh run
```

## Layout

| Folder | Content |
|---|---|
| `scripts/` | install scripts, run scripts, `env.sh` (settings) and `isaaclab_common.sh` (stack, pads and mode definitions) |
| `newton/` | standalone cloth benchmark (`bench_cloth.py`), culled contact generation (`gen_cull.py`, `pp_cull.py`), order-preserving O(k) gather (`gen_gather.py`), exactness check (`pp_gather_check.py`), tiling analysis (`knee4_analyze.py`) |
| `newton/launch/` | kernel variants for the launch-shape / thread-capping runs (`gen_sep.py`, `pp_cull.py` with variant switches) |
| `isaaclab/` | wrappers that apply the same changes inside Isaac Lab training, profiling and evaluation: list-order gather (`il3_gather_linear.py`), shape rule (`il3_auto_shapes.py`, installed by `il3_fast_contacts.py`), culling (`il3_pp_cull.py`), finger-pad contact settings (`il3_shape_contact.py`; `il3_shape_contact_nv.py` for Isaac Lab main), list-index overrides (`il3_listidx.py`), NaN report (`nan_probe.py`), profiling (`il3_profile.py`, `il3_profile_analyze.py`, `il3_kprof.py`, `il3_cullstat.py`), evaluation (`il3_eval.py`, `il3_upright.py`), time to success (`ttt.py`) |
| `physx/` | cheaper PhysX collision shapes on the USD stage (`px_approx.py`) and the guarded search (`px_auto_search.py`) |
| `figs/` | `make_figs.py`, which draws Figures 2, 3, 4 and 6 |

Python files carry their working notes and dates in comments; each file's docstring explains its environment variables.

## Status and known limitations

- The Python sources are the ones that produced the paper's numbers. For this release only hard-coded folders were
  replaced by settings, comments were trimmed, and `figs/make_figs.py` was taught the log names the scripts write.
  `physx/px_approx.py` now takes the scene's USD bake hook from `PX_BAKE_HOOK` instead of importing it by name, and
  `newton/knee4_analyze.py` reads `nvidia-smi` timestamps in local time.
- The shell scripts in `scripts/` are rewrites of the job queues we ran (which also coordinated a shared machine). They
  keep the same commands and arguments but have passed a syntax check only; they have not yet been run end to end
  from a clean checkout. In particular `run_isaaclab_train.sh` with `MODE=cap` (kernel set-up in `build/il3_cap`) and
  `STACK=main` were assembled from separate queues and are untested in this form.
- Training seeds: with one to six seeds per configuration, times to a success level are indicative (paper Section 7).
  `PARALLEL=1` in `run_multiseed_2substep.sh` runs the seeds of one mode on the same GPU at the same time, as we did;
  per-iteration times from runs that shared a GPU are not comparable with exclusive-GPU timings.
- Thread capping uses `max_blocks = 188` (one block per SM of the main GPU). On another GPU set `CAP_BLOCKS` (training)
  or `SMS` (`run_launch_shape.sh`) to its SM count; `newton/pp_cull.py` also defaults to 188 x 2,048 threads
  (`PP_CULL_THREADS`).
- On `STACK=main`, `MODE=auto` sets `IL3_GATHER_LINEAR=1`, whose kernel follows the Newton 1.6.1 signature; Newton 1.9
  has its own per-particle contact lists. We ran it this way; check the `IL3_FAST_CONTACTS applied` line of the log.
- `il3_listidx.py` can optionally import `il3_arm_gravcomp.py` and `il3_cable.py` (diagnostics, other tasks); they are
  not part of this release and are only imported when `IL3_ARM_GRAVCOMP` / `IL3_CABLE_GRASP_SEG` are set.

## Not included

- The Play2Perfect scene scripts (`bench_p2p.py`, `profile_p2p.py`, `profile_p2p_phases.py`, `eval_p2p.py`), the
  Play2Perfect benchmark itself and the trained policy checkpoints. They belong to a separate project. Without them,
  Figure 2, Table 1 and Table 6 cannot be reproduced from this repository; `physx/` contains our part of that pipeline.
- Trained checkpoints and raw logs.

## License

MIT License; see [LICENSE](LICENSE).
