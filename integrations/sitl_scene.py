"""Non-invasively enrich the warehouse USD stage from a JSON manifest and export 3D ground truth.

Works completely offline using assets already cached under the warehouse asset root
(or procedural USD primitives with PhysX CollisionAPI), without modifying tools/ or the base USD.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
from typing import Any

from sitl_textures import render_shipping_label, render_spill_puddle, render_zone_sign

# Default Iris spawn in tools/vio_sitl_static.py (World ENU Z-up, facing +X = East).
DEFAULT_SPAWN_ENU = (-3.0, -5.0, 0.14)
HOVER_Z_ENU = 1.86

# Local bottom-Z offsets (meters, before scaling) measured from cached Isaac 5.0 assets.
ASSET_Z_MIN = {
    "Environments/Simple_Warehouse/Props/SM_CardBoxA_02.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_CardBoxC_01.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_CardBoxD_02.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_BarelPlastic_A_01.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_BarelPlastic_A_03.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_FireExtinguisher_02.usd": -0.48,
    "Environments/Simple_Warehouse/Props/SM_PushcartA_02.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_PaletteA_02.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_FuseBox_01.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_FuseBox_04.usd": -0.11,
    "Environments/Simple_Warehouse/Props/SM_Rackshield_02.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_BracketBeam_3m.usd": -0.035,
    "Environments/Simple_Warehouse/Props/SM_RackFrame_03.usd": 0.0,
    "Environments/Simple_Warehouse/Props/SM_RackShelf_01.usd": -0.34,
    "Environments/Simple_Warehouse/Props/SM_SignA_02.usd": -0.11,
    "Environments/Simple_Warehouse/Props/SM_SignB_02.usd": -0.11,
    "Environments/Simple_Warehouse/Props/SM_SignB_11.usd": -0.25,
    "Environments/Simple_Warehouse/Props/SM_EmergencyBoardFull_01.usd": -0.58,
    "Props/KLT_Bin/small_KLT_visual_collision.usd": -0.075,
    "Props/Forklift/forklift.usd": 0.0,
}


def resolve_asset_root(scene_path: Path) -> Path:
    """Derive '.../Assets/Isaac/5.0/Isaac' from '.../Environments/Simple_Warehouse/warehouse_*.usd'."""
    scene_path = Path(scene_path).resolve()
    for parent in scene_path.parents:
        if (parent / "Environments" / "Simple_Warehouse" / "Props").is_dir():
            return parent
    raise FileNotFoundError(f"Could not locate Isaac asset root above {scene_path}")


def load_manifest(manifest_path: Path, presets: list[str] | None = None) -> dict[str, Any]:
    """Load JSON manifest and merge any requested obstacle/scenario presets."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Scene manifest must be a JSON object")
    items = list(data.get("items", []))
    extra_racks = list(data.get("racks", []))
    available = data.get("presets", {})
    applied_presets: list[str] = []
    for name in presets or ():
        if not name:
            continue
        if name not in available:
            raise ValueError(f"Unknown scene preset {name!r}; available: {sorted(available)}")
        preset = available[name]
        extra_racks.extend(preset.get("racks", []))
        items.extend(preset.get("items", []))
        applied_presets.append(name)
    seen_ids: set[str] = set()
    for item in items:
        iid = item["id"]
        if iid in seen_ids:
            raise ValueError(f"Duplicate item id in manifest/presets: {iid!r}")
        seen_ids.add(iid)
    return {
        "name": data.get("name", Path(manifest_path).stem),
        "description": data.get("description", ""),
        "spawn_enu": tuple(data.get("spawn_enu", DEFAULT_SPAWN_ENU)),
        "presets_applied": applied_presets,
        "racks": extra_racks,
        "items": items,
    }


def _make_material(stage, mat_path: str, rgb: list[float], roughness: float = 0.45, metallic: float = 0.05):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind_material_strong(prim, mat):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )


def _set_xform(prim, xyz, yaw_deg: float = 0.0, scale=(1.0, 1.0, 1.0), pitch_deg: float = 0.0, roll_deg: float = 0.0):
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
    if any(abs(a) > 1e-6 for a in (roll_deg, pitch_deg, yaw_deg)):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(roll_deg), float(pitch_deg), float(yaw_deg)))
    if any(abs(float(s) - 1.0) > 1e-6 for s in scale):
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def _add_reference_prim(
    stage,
    prim_path: str,
    usd_file: Path,
    xyz,
    yaw_deg: float = 0.0,
    scale=(1.0, 1.0, 1.0),
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
):
    if not usd_file.is_file():
        raise FileNotFoundError(f"Referenced USD asset not found: {usd_file}")
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(str(usd_file))
    _set_xform(prim, xyz, yaw_deg=yaw_deg, scale=scale, pitch_deg=pitch_deg, roll_deg=roll_deg)
    return prim


def _make_textured_material(
    stage,
    mat_path: str,
    png_path: Path,
    *,
    roughness: float = 0.55,
    metallic: float = 0.05,
    use_alpha: bool = False,
    clearcoat: float = 0.0,
):
    from pxr import Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if clearcoat > 0.0:
        pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        pbr.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.04)

    st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/STReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    tex = UsdShade.Shader.Define(stage, f"{mat_path}/DiffuseTex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(png_path))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")

    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    if use_alpha:
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "a")
        pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.05)

    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def _add_textured_quad_prim(
    stage,
    prim_path: str,
    width_m: float,
    height_m: float,
    xyz,
    *,
    orientation: str = "vertical",
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    double_sided: bool = False,
):
    """Create a UV-mapped quad mesh for signs/labels (facing +X) or floor decals (facing +Z)."""
    from pxr import Gf, Sdf, UsdGeom, Vt

    parent = stage.DefinePrim(prim_path, "Xform")
    _set_xform(parent, xyz, yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg)
    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/Quad")
    hw, hh = 0.5 * float(width_m), 0.5 * float(height_m)
    if orientation == "horizontal":
        # Lies in XY plane facing +Z (upward); width along X, height along Y.
        pts = [Gf.Vec3f(-hw, -hh, 0.0), Gf.Vec3f(hw, -hh, 0.0), Gf.Vec3f(hw, hh, 0.0), Gf.Vec3f(-hw, hh, 0.0)]
        normals = [Gf.Vec3f(0.0, 0.0, 1.0)] * 4
    else:
        # Vertical plate facing +X (when yaw=0): left-to-right is -Y -> +Y, bottom-to-top is -Z -> +Z.
        pts = [Gf.Vec3f(0.0, -hw, -hh), Gf.Vec3f(0.0, hw, -hh), Gf.Vec3f(0.0, hw, hh), Gf.Vec3f(0.0, -hw, hh)]
        normals = [Gf.Vec3f(1.0, 0.0, 0.0)] * 4

    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(bool(double_sided))
    primvars = UsdGeom.PrimvarsAPI(mesh)
    st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)]))
    return parent


def _add_primitive_prim(stage, prim_path: str, shape: str, size_xyz, xyz, yaw_deg: float = 0.0):
    from pxr import Gf, UsdGeom, UsdPhysics

    sx, sy, sz = map(float, size_xyz)
    parent = stage.DefinePrim(prim_path, "Xform")
    _set_xform(parent, xyz, yaw_deg=yaw_deg)
    geom_path = f"{prim_path}/Geom"
    if shape == "box":
        cube = UsdGeom.Cube.Define(stage, geom_path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, sz / 2.0))
        xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        gprim = cube.GetPrim()
    elif shape == "cylinder":
        cyl = UsdGeom.Cylinder.Define(stage, geom_path)
        cyl.CreateRadiusAttr(0.5 * max(sx, sy))
        cyl.CreateHeightAttr(sz)
        cyl.CreateAxisAttr(UsdGeom.Tokens.z)
        xf = UsdGeom.Xformable(cyl)
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, sz / 2.0))
        gprim = cyl.GetPrim()
    else:
        raise ValueError(f"Unsupported primitive shape: {shape!r}")
    UsdPhysics.CollisionAPI.Apply(gprim)
    return parent


def _build_extra_rack(stage, root_path: str, asset_root: Path, rack: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a multi-bay rack from cached SM_RackFrame_03 and SM_RackShelf_01 assets."""
    rid = rack["id"]
    cx, cy = map(float, rack["center_xy"])
    yaw_deg = float(rack.get("yaw_deg", 0.0))
    bays = int(rack.get("bays", 1))
    bay_len = 4.0
    # Shelf top Z heights (e.g., [1.33, 2.83]); SM_RackShelf_01 top surface is at origin_z + 0.03.
    tier_tops = [float(z) for z in rack.get("shelf_top_z", [1.33, 2.83])]
    tall = max(tier_tops, default=0.0) > 2.95

    rad = math.radians(yaw_deg)
    ux, uy = math.cos(rad), math.sin(rad)  # unit vector along rack length
    frame_usd = asset_root / "Environments/Simple_Warehouse/Props/SM_RackFrame_03.usd"
    shelf_usd = asset_root / "Environments/Simple_Warehouse/Props/SM_RackShelf_01.usd"
    pallet_usd = asset_root / "Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd"

    rack_prim = stage.DefinePrim(f"{root_path}/Rack_{rid}", "Xform")
    created_records: list[dict[str, Any]] = []
    start_s = -0.5 * bays * bay_len

    # Place upright frames at bay boundaries.
    for i in range(bays + 1):
        s = start_s + i * bay_len
        fx, fy = cx + s * ux, cy + s * uy
        _add_reference_prim(stage, f"{rack_prim.GetPath()}/Frame_{i}_Low", frame_usd, (fx, fy, 0.0), yaw_deg=yaw_deg)
        if tall:
            _add_reference_prim(stage, f"{rack_prim.GetPath()}/Frame_{i}_High", frame_usd, (fx, fy, 3.0), yaw_deg=yaw_deg)

    # Place shelves and optional ground pallets per bay.
    for b in range(bays):
        s_mid = start_s + (b + 0.5) * bay_len
        bx, by = cx + s_mid * ux, cy + s_mid * uy
        for t_idx, top_z in enumerate(tier_tops, start=2):
            _add_reference_prim(
                stage,
                f"{rack_prim.GetPath()}/Bay_{b+1}_Tier_{t_idx}_Shelf",
                shelf_usd,
                (bx, by, top_z - 0.03),
                yaw_deg=yaw_deg,
            )
        if rack.get("ground_pallets", True):
            for p_idx, offset in enumerate((-1.25, 0.0, 1.25), start=1):
                px, py = bx + offset * ux, by + offset * uy
                _add_reference_prim(
                    stage,
                    f"{rack_prim.GetPath()}/Bay_{b+1}_Pallet_{p_idx}",
                    pallet_usd,
                    (px, py, 0.0),
                    yaw_deg=yaw_deg,
                )
        if rack.get("shelf_pallets", False):
            for t_idx, top_z in enumerate(tier_tops, start=2):
                for p_idx, offset in enumerate((-1.25, 0.0, 1.25), start=1):
                    px, py = bx + offset * ux, by + offset * uy
                    _add_reference_prim(
                        stage,
                        f"{rack_prim.GetPath()}/Bay_{b+1}_Tier_{t_idx}_Pallet_{p_idx}",
                        pallet_usd,
                        (px, py, top_z),
                        yaw_deg=yaw_deg,
                    )
    created_records.append({
        "id": f"rack_{rid}",
        "prim_path": str(rack_prim.GetPath()),
        "role": "structure",
        "category": "rack",
        "rack": rid,
        "bays": bays,
        "shelf_top_z": tier_tops,
    })
    return created_records


def _enu_to_ned_rel(world_xyz, spawn_enu) -> list[float]:
    """Convert World ENU point to takeoff-relative PX4 NED (North=+Y, East=+X, Down=-Z)."""
    dx = float(world_xyz[0]) - float(spawn_enu[0])
    dy = float(world_xyz[1]) - float(spawn_enu[1])
    dz = float(world_xyz[2]) - float(spawn_enu[2])
    return [round(dy, 4), round(dx, 4), round(-dz, 4)]


def _compute_aabb(bbox_cache, prim) -> dict[str, Any] | None:
    bb = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if bb.IsEmpty():
        return None
    mn = bb.GetMin()
    mx = bb.GetMax()
    ctr = [(mn[i] + mx[i]) * 0.5 for i in range(3)]
    sz = [mx[i] - mn[i] for i in range(3)]
    return {
        "world_min_m": [round(float(mn[i]), 4) for i in range(3)],
        "world_max_m": [round(float(mx[i]), 4) for i in range(3)],
        "world_center_m": [round(float(ctr[i]), 4) for i in range(3)],
        "size_m": [round(float(sz[i]), 4) for i in range(3)],
    }


def apply_scene_manifest(
    stage,
    manifest_path: Path,
    scene_path: Path,
    output_dir: Path | None = None,
    presets: list[str] | None = None,
) -> dict[str, Any]:
    """Populate the loaded USD stage from manifest_path and optionally write scene-ground-truth.json."""
    from pxr import Usd, UsdGeom

    manifest = load_manifest(manifest_path, presets=presets)
    asset_root = resolve_asset_root(scene_path)
    root_path = "/World/Su17EnrichedScene"
    stage.DefinePrim(root_path, "Xform")
    looks_path = f"{root_path}/Looks"
    stage.DefinePrim(looks_path, "Scope")

    material_cache: dict[tuple, Any] = {}
    records: list[dict[str, Any]] = []
    tex_dir = (
        Path(output_dir) / "scene_textures"
        if output_dir is not None
        else Path(tempfile.gettempdir()) / f"su17_scene_tex_{hashlib.sha1(str(manifest_path).encode()).hexdigest()[:8]}"
    )

    for rack in manifest["racks"]:
        records.extend(_build_extra_rack(stage, root_path, asset_root, rack))

    for item in manifest["items"]:
        iid = item["id"]
        prim_path = f"{root_path}/Item_{iid}"
        scale = item.get("scale", [1.0, 1.0, 1.0])
        if isinstance(scale, (int, float)):
            scale = [float(scale)] * 3
        yaw_deg = float(item.get("yaw_deg", 0.0))
        pitch_deg = float(item.get("pitch_deg", 0.0))
        roll_deg = float(item.get("roll_deg", 0.0))
        x, y, surface_z = map(float, item["pos_xyz"])

        if "sign" in item:
            spec = item["sign"]
            w_m, h_m = map(float, item.get("size_wh", [0.55, 0.28]))
            png = render_zone_sign(
                tex_dir / f"sign_{iid}.png",
                code=spec["code"],
                subtitle=spec.get("subtitle", ""),
                theme=spec.get("theme", "yellow_black"),
                strip=bool(spec.get("strip", w_m / max(h_m, 1e-3) >= 3.0)),
            )
            prim = _add_textured_quad_prim(
                stage, prim_path, w_m, h_m, (x, y, surface_z),
                orientation="vertical", yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg,
                double_sided=bool(item.get("double_sided", True)),
            )
            mat = _make_textured_material(stage, f"{looks_path}/Tex_{iid}", png, roughness=0.38, metallic=0.18)
            _bind_material_strong(prim, mat)
        elif "label" in item:
            spec = item["label"]
            w_m, h_m = map(float, item.get("size_wh", [0.36, 0.24]))
            png = render_shipping_label(
                tex_dir / f"label_{iid}.png",
                code=spec["code"],
                title=spec.get("title", ""),
                warning=spec.get("warning", ""),
                style=spec.get("style", "thermal"),
            )
            prim = _add_textured_quad_prim(
                stage, prim_path, w_m, h_m, (x, y, surface_z),
                orientation="vertical", yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg,
                double_sided=False,
            )
            mat = _make_textured_material(stage, f"{looks_path}/Tex_{iid}", png, roughness=0.78, metallic=0.02)
            _bind_material_strong(prim, mat)
        elif "spill" in item:
            spec = item["spill"]
            w_m, h_m = map(float, item.get("size_wh", [1.35, 1.10]))
            color = tuple(int(c) for c in spec.get("color_rgb", [32, 54, 70]))
            png = render_spill_puddle(tex_dir / f"spill_{iid}.png", color_rgb=color, seed=int(spec.get("seed", 42)))
            prim = _add_textured_quad_prim(
                stage, prim_path, w_m, h_m, (x, y, max(0.005, surface_z)),
                orientation="horizontal", yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg,
                double_sided=False,
            )
            mat = _make_textured_material(
                stage, f"{looks_path}/Tex_{iid}", png,
                roughness=0.05, metallic=0.08, use_alpha=True, clearcoat=1.0,
            )
            _bind_material_strong(prim, mat)
        elif "primitive" in item:
            shape = item["primitive"]
            size_xyz = item["size_xyz"]
            prim = _add_primitive_prim(stage, prim_path, shape, size_xyz, (x, y, surface_z), yaw_deg=yaw_deg)
        else:
            rel = item["asset"]
            z_min = float(item.get("asset_z_min", ASSET_Z_MIN.get(rel, 0.0)))
            place_z = surface_z - z_min * float(scale[2])
            prim = _add_reference_prim(
                stage, prim_path, asset_root / rel, (x, y, place_z),
                yaw_deg=yaw_deg, scale=scale, pitch_deg=pitch_deg, roll_deg=roll_deg,
            )

        tint = item.get("tint_rgb")
        if tint is not None:
            rough = float(item.get("roughness", 0.45))
            metal = float(item.get("metallic", 0.05))
            key = (tuple(round(float(c), 3) for c in tint), round(rough, 3), round(metal, 3))
            if key not in material_cache:
                mat_name = f"Mat_{len(material_cache)}_{iid}"
                material_cache[key] = _make_material(stage, f"{looks_path}/{mat_name}", tint, rough, metal)
            _bind_material_strong(prim, material_cache[key])

        rec = {
            "id": iid,
            "prim_path": prim_path,
            "role": item.get("role", "cargo"),
            "category": item.get("category", "unknown"),
            "color": item.get("color", ""),
            "material_hint": item.get("material_hint", ""),
            "label_zh": item.get("label_zh", ""),
            "rack": item.get("rack"),
            "bay": item.get("bay"),
            "tier": item.get("tier"),
            "asset": item.get("asset", "textured_quad" if any(k in item for k in ("sign", "label", "spill"))
                              else f"primitive:{item.get('primitive')}"),
        }
        if item.get("anomaly_type"):
            rec["anomaly_type"] = item["anomaly_type"]
        if item.get("label_text"):
            rec["label_text"] = item["label_text"]
        records.append(rec)

    # Compute exact world AABBs and spawn-relative NED geometry for all added items + key base props.
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    )
    spawn_enu = manifest["spawn_enu"]
    hover_enu = (spawn_enu[0], spawn_enu[1], HOVER_Z_ENU)

    def annotate(rec: dict[str, Any]) -> dict[str, Any]:
        prim = stage.GetPrimAtPath(rec["prim_path"])
        if not prim or not prim.IsValid():
            return rec
        box = _compute_aabb(bbox_cache, prim)
        if box is not None:
            rec.update(box)
            ctr = box["world_center_m"]
            rec["ned_center_m"] = _enu_to_ned_rel(ctr, spawn_enu)
            dx = ctr[0] - hover_enu[0]
            dy = ctr[1] - hover_enu[1]
            dz = ctr[2] - hover_enu[2]
            rec["range_from_hover_m"] = round(math.sqrt(dx * dx + dy * dy + dz * dz), 3)
            # Bearing in PX4 NED degrees (0=North/+Y, 90=East/+X, -90=West/-X, +-180=South/-Y).
            rec["bearing_ned_deg"] = round(math.degrees(math.atan2(dx, dy)), 1)
        return rec

    enriched_out = [annotate(r) for r in records]

    # Also capture key pre-existing warehouse items for unified collision & QA ground truth.
    base_items_spec = [
        ("/World/Forklift", "base_forklift_east", "obstacle", "forklift", "yellow", "东侧叉车"),
        ("/World/Forklift_01", "base_forklift_west", "obstacle", "forklift", "yellow", "西侧叉车"),
        ("/World/SM_BarelPlastic_A_01", "base_barrel_blue", "cargo", "barrel", "blue", "原场景蓝桶", "W", 3, 2),
        ("/World/SM_BarelPlastic_A_03", "base_barrel_white", "cargo", "barrel", "white", "原场景白桶", "W", 3, 2),
        ("/World/SM_CardBoxC_01", "base_box_c1", "cargo", "cardboard_box", "brown", "原场景中纸箱", "W", 3, 2),
        ("/World/SM_CardBoxD_02", "base_box_d2", "cargo", "cardboard_box", "brown", "原场景小纸箱", "W", 3, 2),
        ("/World/Warehouse_Empty_small_realtime/SM_CardBoxA_02", "base_box_a2", "cargo", "cardboard_box", "brown", "原场景大纸箱", "W", 4, 2),
        ("/World/Warehouse_Empty_small_realtime/KLT_Bins", "base_klt_bins", "cargo", "klt_bin_cluster", "blue_grey", "原场景KLT料箱组", "W", 4, 1),
    ]
    base_out: list[dict[str, Any]] = []
    for spec in base_items_spec:
        ppath, bid, role, cat, col, zh = spec[:6]
        rack_name = spec[6] if len(spec) > 6 else None
        bay = spec[7] if len(spec) > 7 else None
        tier = spec[8] if len(spec) > 8 else None
        prim = stage.GetPrimAtPath(ppath)
        if prim and prim.IsValid():
            base_out.append(annotate({
                "id": bid,
                "prim_path": ppath,
                "role": role,
                "category": cat,
                "color": col,
                "label_zh": zh,
                "rack": rack_name,
                "bay": bay,
                "tier": tier,
            }))

    truth = {
        "manifest_name": manifest["name"],
        "description": manifest["description"],
        "presets_applied": manifest["presets_applied"],
        "spawn_enu_m": list(spawn_enu),
        "hover_reference_enu_m": list(hover_enu),
        "summary": {
            "added_items": sum(1 for r in enriched_out if r.get("role") != "structure"),
            "added_cargo": sum(1 for r in enriched_out if r.get("role") == "cargo"),
            "added_obstacles": sum(1 for r in enriched_out if r.get("role") == "obstacle"),
            "added_racks": sum(1 for r in enriched_out if r.get("role") == "structure"),
            "base_items": len(base_out),
        },
        "items": enriched_out,
        "base_items": base_out,
    }
    if output_dir is not None:
        out_path = Path(output_dir) / "scene-ground-truth.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return truth
