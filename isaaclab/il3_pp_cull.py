"""Use the contact culling kernel of ``newton/pp_cull.py`` in Isaac Lab runs (2026-11-11).

``newton/pp_cull.py`` replaces Newton 1.6.1's full-surface soft
contact launch (``launch_soft_ef_contacts``) with: per-world cloth AABB -> keep only the (shape) blocks of the
(edge or triangle, shape) pair arrays whose world's cloth could touch the shape (the same test the original kernel
applies per feature, so conservative) -> exclusive scan -> a fixed number of threads striding over the kept pairs,
running the original kernel body. Same contacts, same records; falls back to the original launch when the pair arrays
break its assumptions. Active only with ``enable_rigid_soft_full_surface_contact=True``. Newton's files are not edited.

``IL3_PP_CULL=1`` imports it (kernels generated for this venv: ``$IL3_PP_DIR/pp_cull_gen_il3.py``, default ``../newton``; override with
``PP_CULL_GEN``), then runs the given script:

    IL3_PP_CULL=1 python il3_pp_cull.py il3_profile.py --task Isaac-Lift-Cloth-Franka ...
    IL3_PP_CULL=1 python il3_pp_cull.py il3_listidx.py train --task ...
"""

import os
import runpy
import sys

PP_DIR = os.path.expanduser(os.environ.get("IL3_PP_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "newton")))

if os.environ.get("IL3_PP_CULL") == "1":
    os.environ.setdefault("PP_CULL_GEN", os.path.join(PP_DIR, "pp_cull_gen_il3.py"))
    sys.path.insert(0, PP_DIR)
    import pp_cull  # noqa: F401  (installs on import)

    print(f"IL3_PP_CULL on: {pp_cull.__file__} gen {os.environ['PP_CULL_GEN']}", flush=True)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    script = os.path.join(here, sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
