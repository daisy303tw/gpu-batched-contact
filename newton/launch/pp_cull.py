"""Experiment copy of ../pp_cull.py for the launch-shape runs (scripts/run_launch_shape.sh): adds PP_EDGE_MODE / PP_FACE_MODE (cull, copy, flag, cullsep, keepsep), PP_MAX_BLOCKS, PP_BLOCK_DIM and PP_SHIFT. The released culling is ../pp_cull.py.

Two-level culling + compaction for Newton 1.6.1's full-surface soft contacts (PP final project, 2026-11-11).

Import before building the CollisionPipeline (``PP_CULL=1`` in bench_cloth.py). Newton's files are not edited:

- ``CollisionPipeline.__init__`` is wrapped: after the original builds the world-compatible (edge, shape) and
  (triangle, shape) pair arrays (sorted by shape), we read them once on the host and record the shape blocks
  (start, length, shape, world), and allocate the per-collide work arrays. Culling is disabled for a pair array if
  a block mixes worlds (e.g. global soft features), so results never change.
- ``launch_soft_ef_contacts`` (as imported in newton/_src/sim/collide.py) is replaced. Per collide():
  1. ``pp_world_aabb``: AABB of every world's particles (atomic min/max; arrays reset with fill_).
  2. ``pp_block_count``: one thread per shape block; the block keeps its length if the whole cloth of its world
     could touch the shape (same test as Newton's per-feature cull, with the world AABB and the largest particle
     radius, so it is conservative), else 0.
  3. ``wp.utils.array_scan`` (exclusive) gives each kept block its offset in the candidate list; ``pp_total`` the
     count, which stays on the GPU (CUDA-graph capturable, no host read).
  4. The generated kernels (gen_cull.py) run with a fixed number of threads (``PP_CULL_THREADS``, default
     188 SMs x 2,048) striding over the candidates; each candidate is an original pair index, so the contact records
     and replay tids are those of the original kernel.
"""

import os

import numpy as np
import warp as wp

from newton._src.geometry import soft_contacts_sdf as _sdf
from newton._src.sim import collide as _collide

import importlib.util

_gen_path = os.environ.get("PP_CULL_GEN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pp_cull_gen_161.py"))
_spec = importlib.util.spec_from_file_location("pp_cull_gen", _gen_path)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

THREADS = int(os.environ.get("PP_CULL_THREADS", str(188 * 2048)))
STATS = {"pipelines": 0}
MODE = {"edge": os.environ.get("PP_EDGE_MODE", "cull"), "face": os.environ.get("PP_FACE_MODE", "cull")}
SEP = {}
MAX_BLOCKS = int(os.environ.get("PP_MAX_BLOCKS", "0"))
BLOCK_DIM = int(os.environ.get("PP_BLOCK_DIM", "0"))
SHIFT = float(os.environ.get("PP_SHIFT", "0"))
LAUNCH_KW = {}
if MAX_BLOCKS > 0:
    LAUNCH_KW["max_blocks"] = MAX_BLOCKS
if BLOCK_DIM > 0:
    LAUNCH_KW["block_dim"] = BLOCK_DIM
if SHIFT != 0.0:
    _p3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pp_shift.py")
    _s3 = importlib.util.spec_from_file_location("pp_shift", _p3)
    SH = importlib.util.module_from_spec(_s3)
    _s3.loader.exec_module(SH)
print(f"PP_STRIDEEXP max_blocks {MAX_BLOCKS} block_dim {BLOCK_DIM} shift {SHIFT}", flush=True)
for _kind, _mode in MODE.items():
    if _mode in ("copy", "flag", "cullsep", "keepsep"):  # keepsep: cullsep kernel, every block kept
        _p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"pp_{_kind}_{_mode}.py".replace("keepsep", "cullsep"))
        _s2 = importlib.util.spec_from_file_location(f"pp_{_kind}_{_mode}", _p2)
        SEP[_kind] = importlib.util.module_from_spec(_s2)
        _s2.loader.exec_module(SEP[_kind])
ENABLED = True  # check_cull.py flips this to run the original launch on the same state


class _Blocks:
    """Shape blocks of one pair array plus the work arrays for one collide()."""

    def __init__(self, pairs, feature_world, shape_world, world_count, device):
        p = pairs.numpy()
        self.n_pairs = len(p)
        self.ok = False
        if self.n_pairs == 0:
            return
        shapes = p[:, 1]
        if np.any(np.diff(shapes) < 0):
            print("PP_CULL: pairs not sorted by shape, culling off", flush=True)
            return
        starts = np.flatnonzero(np.r_[True, np.diff(shapes) != 0])
        lens = np.diff(np.r_[starts, len(p)])
        bshape = shapes[starts]
        bworld = shape_world[bshape]
        # every feature in a local shape's block must be in that shape's world
        fw = feature_world[p[:, 0]]
        bw = bworld[np.repeat(np.arange(len(starts)), lens)]
        local = bw >= 0  # blocks of global shapes (world -1) are always kept, so only local blocks need this
        if np.any(fw[local] != bw[local]):
            print("PP_CULL: a block mixes worlds, culling off", flush=True)
            return
        self.n_blocks = len(starts)
        i32 = lambda a: wp.array(np.asarray(a, np.int32), dtype=wp.int32, device=device)  # noqa: E731
        self.block_start, self.block_len = i32(starts), i32(lens)
        self.block_shape, self.block_world = i32(bshape), i32(bworld)
        self.block_val = wp.zeros(self.n_blocks, dtype=wp.int32, device=device)
        self.block_off = wp.zeros(self.n_blocks, dtype=wp.int32, device=device)
        self.total = wp.zeros(1, dtype=wp.int32, device=device)
        self.pair_block = i32(np.repeat(np.arange(len(starts)), lens))
        self.threads = min(THREADS, self.n_pairs)
        self.ok = True


def _wrap_init(orig):
    def __init__(self, model, *a, **kw):
        orig(self, model, *a, **kw)
        self._pp = None
        if not getattr(self, "enable_rigid_soft_full_surface_contact", False):
            return
        dev = model.device
        wc = int(model.world_count)
        pw = model.particle_world.numpy()
        sw = model.shape_world.numpy()
        tri_w = pw[model.tri_indices.numpy()[:, 0]] if model.tri_count else np.zeros(0, np.int32)
        edge_w = pw[model.edge_indices.numpy()[:, 2]] if model.edge_count else np.zeros(0, np.int32)
        edge = _Blocks(self.soft_edge_rigid_pairs, edge_w, sw, wc, dev)
        face = _Blocks(self.soft_face_rigid_pairs, tri_w, sw, wc, dev)
        radius = float(model.particle_radius.numpy().max()) if model.particle_count else 0.0
        self._pp = {"edge": edge, "face": face, "radius": radius, "world_count": wc,
                    "world_lo": wp.empty((max(wc, 1), 3), dtype=float, device=dev),
                    "world_hi": wp.empty((max(wc, 1), 3), dtype=float, device=dev)}
        _REG[self.soft_face_rigid_pairs.ptr if self.soft_face_rigid_pairs.shape[0] else id(self)] = self._pp
        STATS["pipelines"] += 1
        print(f"PP_CULL pipeline: edge pairs {edge.n_pairs} blocks {getattr(edge, 'n_blocks', 0)} ok {edge.ok}; "
              f"face pairs {face.n_pairs} blocks {getattr(face, 'n_blocks', 0)} ok {face.ok}; threads {THREADS}; "
              f"radius {radius}; modes {MODE}", flush=True)
    return __init__


_REG = {}
_orig_launch = _sdf.launch_soft_ef_contacts


def launch_soft_ef_contacts(*, model, state, contacts, margin, device, edge_pairs, face_pairs, n_particle_pairs,
                            shape_aabb_lower=None, shape_aabb_upper=None):
    pp = _REG.get(face_pairs.ptr) if face_pairs.shape[0] else None
    if not ENABLED or pp is None or shape_aabb_lower is None or not (pp["edge"].ok or pp["face"].ok):
        return _orig_launch(model=model, state=state, contacts=contacts, margin=margin, device=device,
                            edge_pairs=edge_pairs, face_pairs=face_pairs, n_particle_pairs=n_particle_pairs,
                            shape_aabb_lower=shape_aabb_lower, shape_aabb_upper=shape_aabb_upper)
    n_edge_pairs = int(edge_pairs.shape[0])
    pq = state.particle_q
    if SHIFT != 0.0:
        if "q_far" not in pp:
            pp["q_far"] = wp.empty_like(state.particle_q)
        wp.launch(SH.pp_shift, dim=model.particle_count, inputs=[state.particle_q, SHIFT], outputs=[pp["q_far"]],
                  device=device)
        pq = pp["q_far"]
    pp["world_lo"].fill_(1.0e30)
    pp["world_hi"].fill_(-1.0e30)
    wp.launch(G.pp_world_aabb, dim=model.particle_count,
              inputs=[pq, model.particle_world, pp["world_lo"], pp["world_hi"]], device=device)
    shape_args = [model.shape_body, model.shape_type, model.shape_flags, model.shape_transform, model.shape_scale,
                  state.body_q, model._shape_sdf_index, model._texture_sdf_data, model.shape_margin, model.shape_gap,
                  shape_aabb_lower, shape_aabb_upper]
    outputs = [contacts.soft_contact_count, contacts.soft_contact_tids, contacts.soft_contact_particle,
               contacts.soft_contact_indices, contacts.soft_contact_barycentric, contacts.soft_contact_shape,
               contacts.soft_contact_body_pos, contacts.soft_contact_body_vel, contacts.soft_contact_normal]
    for kind, pairs in (("edge", edge_pairs), ("face", face_pairs)):
        blk = pp[kind]
        if blk.n_pairs == 0:
            continue
        mode = MODE[kind]
        if blk.ok and mode in ("copy", "flag"):
            feat = model.edge_indices if kind == "edge" else model.tri_indices
            iters = [_sdf.SDF_EDGE_ITERS] if kind == "edge" else [_sdf.SDF_FACE_ITERS, _sdf.SDF_LS_ITERS]
            base = n_particle_pairs if kind == "edge" else n_particle_pairs + n_edge_pairs
            extra = []
            if mode == "flag":
                wp.launch(G.pp_block_count, dim=blk.n_blocks,
                          inputs=[blk.block_shape, blk.block_world, blk.block_len, pp["world_lo"], pp["world_hi"],
                                  pp["radius"], model.shape_type, model.shape_gap, shape_aabb_lower, shape_aabb_upper,
                                  margin],
                          outputs=[blk.block_val], device=device)
                extra = [blk.pair_block, blk.block_val]
            wp.launch(getattr(SEP[kind], f"pp_{mode}_create_soft_{kind}_contacts"), dim=blk.n_pairs,
                      inputs=[pairs, pq, model.particle_radius, feat, *shape_args, *iters, margin, base,
                              contacts.soft_contact_max],
                      outputs=outputs + extra, device=device, **LAUNCH_KW)
            continue
        if not blk.ok or mode == "orig":  # fall back to the original single-pass launch for this kind
            kern = _sdf.create_soft_edge_contacts if kind == "edge" else _sdf.create_soft_face_contacts
            feat = model.edge_indices if kind == "edge" else model.tri_indices
            iters = [_sdf.SDF_EDGE_ITERS] if kind == "edge" else [_sdf.SDF_FACE_ITERS, _sdf.SDF_LS_ITERS]
            base = n_particle_pairs if kind == "edge" else n_particle_pairs + n_edge_pairs
            wp.launch(kern, dim=blk.n_pairs, inputs=[pairs, pq, model.particle_radius, feat, *shape_args,
                                                     *iters, margin, base, contacts.soft_contact_max],
                      outputs=outputs, device=device)
            continue
        if mode == "keepsep":
            wp.copy(blk.block_val, blk.block_len)
        else:
            wp.launch(G.pp_block_count, dim=blk.n_blocks,
                      inputs=[blk.block_shape, blk.block_world, blk.block_len, pp["world_lo"], pp["world_hi"], pp["radius"],
                              model.shape_type, model.shape_gap, shape_aabb_lower, shape_aabb_upper, margin],
                      outputs=[blk.block_val], device=device)
        wp.utils.array_scan(blk.block_val, blk.block_off, inclusive=False)
        wp.launch(G.pp_total, dim=1, inputs=[blk.block_val, blk.block_off, blk.n_blocks], outputs=[blk.total],
                  device=device)
        if kind == "edge":
            wp.launch((SEP["edge"] if mode in ("cullsep", "keepsep") else G).pp_cull_create_soft_edge_contacts, dim=blk.threads,
                      inputs=[pairs, pq, model.particle_radius, model.edge_indices, *shape_args,
                              _sdf.SDF_EDGE_ITERS, margin, n_particle_pairs, contacts.soft_contact_max],
                      outputs=outputs + [blk.block_start, blk.block_off, blk.n_blocks, blk.total, blk.threads],
                      device=device)
        else:
            wp.launch((SEP["face"] if mode in ("cullsep", "keepsep") else G).pp_cull_create_soft_face_contacts, dim=blk.threads,
                      inputs=[pairs, pq, model.particle_radius, model.tri_indices, *shape_args,
                              _sdf.SDF_FACE_ITERS, _sdf.SDF_LS_ITERS, margin, n_particle_pairs + n_edge_pairs,
                              contacts.soft_contact_max],
                      outputs=outputs + [blk.block_start, blk.block_off, blk.n_blocks, blk.total, blk.threads],
                      device=device)


def install():
    _collide.CollisionPipeline.__init__ = _wrap_init(_collide.CollisionPipeline.__init__)
    _sdf.launch_soft_ef_contacts = launch_soft_ef_contacts
    if hasattr(_collide, "launch_soft_ef_contacts"):
        _collide.launch_soft_ef_contacts = launch_soft_ef_contacts
    print(f"PP_CULL installed (generated kernels {_gen_path})", flush=True)


install()
