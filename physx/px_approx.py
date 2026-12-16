"""Give chosen collision shapes of a PhysX scene a cheaper collision, without naming the task (2026-11-03).

Goal: the automatic choice of which contacts matter should be general, not task specific. PhysX already culls pairs that cannot touch (bounding boxes, BVH), but it computes every pair that
can touch at full precision, whether the task needs it or not; on Play2Perfect Screw-Leg one such pair (found by hand
on 10/15) made the step 3 to 5 times slower. This wrapper is the general part: it works on the USD files the scene is
built from, so it needs no names. Every prim with UsdPhysics.CollisionAPI is listed; for the ones with a cheaper
collision in PhysX, that cheaper collision can be switched on:

  exact cylinder or cone (UsdGeom.Cylinder / Cone, PhysX "convex core")  -> a 24-sided convex prism of the same size
  triangle mesh, SDF mesh or convex decomposition (UsdPhysics.MeshCollisionAPI) -> its convex hull
  box, sphere, capsule, plane, convex hull                               -> nothing cheaper; listed only

2026-11-04: other official PhysX collision
approximations, each its own method (the first one of a prim's list is the default above):
  convexDecomposition  several convex hulls (PhysxConvexDecompositionCollisionAPI defaults); keeps holes and threads
  sphereFill           spheres filling the mesh (PhysxSphereFillCollisionAPI defaults)
  sdfRes               SDF mesh only: physxSDFMeshCollision:sdfResolution / 4 (the schema default is 256)
  sdfTri               SDF mesh only: physxSDFMeshCollision:sdfTriangleCountReductionFactor 0.25 (keep a quarter
                       of the triangles the contact generation goes through)

  PX_APPROX="asset:prim-glob;asset:prim-glob@method"  which prims get a cheaper collision (fnmatch on the asset name
                                               and on the prim path inside that asset; "*:*" = all of them); without
                                               "@method" a prim gets its default
  PX_INVENTORY=path.json                       write the list of collision prims of every asset

Usage: python px_approx.py SCRIPT [script args]   (SCRIPT is run as __main__, e.g. bench_p2p.py or eval_p2p.py)
The hook is installed on the scene's USD bake step as soon as the app is up: ``PX_BAKE_HOOK=module:function`` names
the function every asset goes through, called as function(raw_usd_path, bake_root, baked_subdir, **kw) and returning
the baked USD path (for the Play2Perfect scene scripts we used, its ``_bake_usd``). That is the only scene-specific
line.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import runpy
import sys
from pathlib import Path

SIDES = 24
_inventory: list[dict] = []


def _rules():  # [(asset glob, path glob, method or None)]
    spec = os.environ.get("PX_APPROX", "").strip()
    out = []
    for x in spec.split(";"):
        if ":" in x:
            a, p = x.split(":", 1)
            p, _, m = p.partition("@")
            out.append((a, p, m or None))
    return out


def _match(asset: str, path: str, options: list[str]):  # the method to apply, or None
    for a, p, m in _rules():
        if fnmatch.fnmatch(asset, a) and fnmatch.fnmatch(path, p):
            m = m or options[0]
            if m in options:
                return m
    return None


def _prism(stage, prim, radius: float, height: float, axis: str):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    h = height / 2
    ring = [(radius * math.cos(2 * math.pi * k / SIDES), radius * math.sin(2 * math.pi * k / SIDES)) for k in range(SIDES)]
    pts = [(x, y, -h) for x, y in ring] + [(x, y, h) for x, y in ring]
    if axis == "X":
        pts = [(z, x, y) for x, y, z in pts]
    elif axis == "Y":
        pts = [(y, z, x) for x, y, z in pts]
    faces, counts = [], []
    for k in range(SIDES):
        a, b = k, (k + 1) % SIDES
        faces += [a, b, b + SIDES, a + SIDES]
        counts.append(4)
    faces += list(range(SIDES - 1, -1, -1)) + list(range(SIDES, 2 * SIDES))
    counts += [SIDES, SIDES]
    # a sibling with the cylinder's local transform (a gprim's children are not reliably parsed as colliders)
    mesh = UsdGeom.Mesh.Define(stage, prim.GetPath().GetParentPath().AppendChild(prim.GetName() + "_px_hull"))
    mesh.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    m = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(m)
    UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr().Set("convexHull")
    src = PhysxSchema.PhysxCollisionAPI(prim)
    dst = PhysxSchema.PhysxCollisionAPI.Apply(m)
    for get, make in (("GetContactOffsetAttr", "CreateContactOffsetAttr"), ("GetRestOffsetAttr", "CreateRestOffsetAttr")):
        a = getattr(src, get)() if src else None
        if a and a.HasAuthoredValue():
            getattr(dst, make)().Set(a.Get())
    from pxr import UsdShade

    mat = UsdShade.MaterialBindingAPI(prim).GetDirectBinding("physics").GetMaterial()
    if mat:
        UsdShade.MaterialBindingAPI.Apply(m).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)


def process(usd_path: str, asset: str) -> None:
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim() or next(iter(stage.GetPseudoRoot().GetChildren()), None)
    changed = 0
    for prim in list(Usd.PrimRange(root)):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        ce = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
        if ce and ce.HasAuthoredValue() and ce.Get() is False:
            continue
        path = str(prim.GetPath())[len(str(root.GetPath())):] or "/"
        kind, options, info = prim.GetTypeName(), [], {}
        if prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Cone):
            g = UsdGeom.Cylinder(prim) if prim.IsA(UsdGeom.Cylinder) else UsdGeom.Cone(prim)
            info = dict(radius=g.GetRadiusAttr().Get(), height=g.GetHeightAttr().Get(), axis=g.GetAxisAttr().Get())
            options = ["prism"]
        else:
            # meshes: the URDF importer puts CollisionAPI on an Xform above the mesh, so look at the whole subtree
            sub = list(Usd.PrimRange(prim))
            approx = next((q.GetAttribute("physics:approximation").Get() for q in sub
                           if q.HasAttribute("physics:approximation") and q.GetAttribute("physics:approximation").Get()),
                          None)
            meshes = [q for q in sub if q.IsA(UsdGeom.Mesh)]
            if meshes and approx is None:
                approx = "none"  # a triangle mesh
            if approx:
                kind = f"{kind}/{approx}"
                info = dict(points=sum(len(UsdGeom.Mesh(q).GetPointsAttr().Get() or []) for q in meshes))
                options = {"none": ["convexHull", "convexDecomposition", "sphereFill"],
                           "sdf": ["convexHull", "convexDecomposition", "sphereFill", "sdfRes", "sdfTri"],
                           "convexDecomposition": ["convexHull", "sphereFill"],
                           "meshSimplification": ["convexHull", "sphereFill"]}.get(approx, [])
                if approx == "sdf":
                    res = next((q.GetAttribute("physxSDFMeshCollision:sdfResolution").Get() for q in sub
                                if q.HasAttribute("physxSDFMeshCollision:sdfResolution")), None)
                    info["sdf_resolution"] = res if res is not None else 256
        rec = dict(asset=asset, path=path, type=kind, cheaper=options[0] if options else None, options=options, **info)
        method = _match(asset, path, options) if options else None
        if method:
            if method == "prism":
                _prism(stage, prim, float(info["radius"]), float(info["height"]), str(info["axis"]))
            else:
                for q in Usd.PrimRange(prim):
                    if not (q.IsA(UsdGeom.Mesh) or q.HasAttribute("physics:approximation")):
                        continue
                    if method in ("convexHull", "convexDecomposition", "sphereFill"):
                        UsdPhysics.MeshCollisionAPI.Apply(q).CreateApproximationAttr().Set(method)
                        if method == "convexDecomposition":
                            PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(q)
                        elif method == "sphereFill":
                            PhysxSchema.PhysxSphereFillCollisionAPI.Apply(q)
                    elif q.HasAttribute("physics:approximation"):  # sdfRes / sdfTri keep the SDF, set on the SDF prim
                        api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(q)
                        if method == "sdfRes":
                            api.CreateSdfResolutionAttr().Set(max(16, int(info["sdf_resolution"]) // 4))
                        else:
                            api.CreateSdfTriangleCountReductionFactorAttr().Set(0.25)
            rec["applied"] = method
            changed += 1
        _inventory.append(rec)
    if changed:
        stage.GetRootLayer().Save()
    print(f"[PX_APPROX] {asset}: {sum(r['asset'] == asset for r in _inventory)} collision prims, {changed} made cheaper",
          flush=True)
    inv = os.environ.get("PX_INVENTORY")
    if inv:
        Path(inv).write_text(json.dumps(_inventory, indent=1), encoding="utf-8")


def install() -> None:
    import importlib

    spec = os.environ.get("PX_BAKE_HOOK")
    if not spec or ":" not in spec:
        raise SystemExit("px_approx.py: set PX_BAKE_HOOK=module:function (the scene's USD bake step)")
    mod_name, fn_name = spec.split(":", 1)
    p2p_env = importlib.import_module(mod_name)
    orig = getattr(p2p_env, fn_name)

    def bake(raw_usd_path, bake_root, baked_subdir, **kw):
        out = orig(raw_usd_path, bake_root, baked_subdir, **kw)
        process(out, baked_subdir)
        return out

    setattr(p2p_env, fn_name, bake)
    print(f"[PX_APPROX] hook installed, rules {_rules()}", flush=True)


def main():
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(Path(script).resolve().parents[1]))
    from isaaclab.app import AppLauncher

    orig_init = AppLauncher.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        install()

    AppLauncher.__init__ = init
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
