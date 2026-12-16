"""Set the contact stiffness and/or damping (``shape_material_ke`` / ``shape_material_kd``) of chosen rigid shapes in a
Newton task after the model is built (2026-11-11 20:00; copy of an earlier il3_shape_kd.py
plus ``IL3_KE_VALUE``). The finger pads' 10,000 / 200 come from
``mjc:solref = [0.01, 1]`` in the Franka asset's ``mujoco`` physics variant, converted by Newton as if MuJoCo's
per-unit-mass reference values were absolute N/m and N s/m; scaled by the finger's 0.015 kg they would be 150 / 3.
Original note (il3_shape_kd.py, 18:10; NaN at 2 substeps):

il3_nan_locate.py (17:45) showed the cloth NaN starts as a huge force the cloth puts on a finger proxy in VBD (118 N,
then 1,401 N on a cloth of about 40 g) that the next MJWarp step applies to the finger (finger joint 26 -> 40 m/s ->
divergence -> NaN). The soft_contact_ke sweep (8,000 -> 1,000) did not change the NaN count. Read at runtime: VBD
uses, per body-particle contact, kd = mean(soft_contact_kd 0.01, shape kd): finger pads 200 (so 100 N s/m per
contact), other shapes 100. VBD treats that damping implicitly for the particles, but the harvested reaction goes to
MJWarp as an explicit force one step later, on a finger of about 15 g.

``IL3_KE_VALUE`` (float, optional) replaces the ke of the same shapes (VBD rebuilds per-contact stiffness from it at
every detection too).
``IL3_KD_VALUE`` (float) replaces the kd of every shape whose label matches ``IL3_KD_SHAPES`` (regex, default ``.*``)
in the Newton model and in the VBD entry's model if that is a separate object. VBD rebuilds per-contact materials from
these arrays at every contact detection (``init_body_particle_contacts``), so the change applies from the first step.
MJWarp's own contact parameters are not touched. Prints IL3_KD before/after. Run as a wrapper:

    IL3_KD_VALUE=1 python il3_shape_kd.py il3_eval.py --out x.json -- play --task Isaac-Lift-Cloth-Franka ...
"""

import os
import re
import runpy
import sys

VALUE = os.environ.get("IL3_KD_VALUE")
KE_VALUE = os.environ.get("IL3_KE_VALUE")
PATTERN = os.environ.get("IL3_KD_SHAPES", ".*")


def apply():
    import torch
    import warp as wp
    from isaaclab_newton.physics.newton_manager import NewtonManager

    models = [NewtonManager.get_model()]
    sol = NewtonManager._solver
    ents = getattr(sol, "_entries", {}) or {}
    for e in ents.values():
        m = getattr(e.solver, "model", None)
        if m is not None and all(m is not x for x in models):
            models.append(m)
    rx = re.compile(PATTERN)
    for i, m in enumerate(models):
        labels = list(m.shape_label)
        kd = wp.to_torch(m.shape_material_kd)
        ke = wp.to_torch(m.shape_material_ke)
        idx = [j for j, lab in enumerate(labels) if lab and rx.search(lab)]
        before = (sorted({round(float(ke[j]), 4) for j in idx}), sorted({round(float(kd[j]), 4) for j in idx}))
        if idx:
            t = torch.tensor(idx, device=kd.device)
            if VALUE is not None:
                kd[t] = float(VALUE)
            if KE_VALUE is not None:
                ke[t] = float(KE_VALUE)
        after = (sorted({round(float(ke[j]), 4) for j in idx}), sorted({round(float(kd[j]), 4) for j in idx}))
        names = sorted({labels[j].split("/")[-1] for j in idx})[:12]
        print(f"IL3_KD model{i} ({type(m).__name__}) shapes {len(idx)}/{len(labels)} ke,kd {before} -> {after}; "
              f"names {names}", flush=True)


if VALUE is not None or KE_VALUE is not None:
    import gymnasium as gym

    _orig_make = gym.make

    def make(*a, **kw):
        gym.make = _orig_make
        env = _orig_make(*a, **kw)
        apply()
        return env

    gym.make = make

if __name__ == "__main__":
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
