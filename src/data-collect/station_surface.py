"""Set surface friction and add marks to the table."""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade


TABLE_RGB = (0.66, 0.63, 0.57)


def contact_material(stage, path, static, dynamic):
    material = UsdShade.Material.Define(stage, path)
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(static)
    friction.CreateDynamicFrictionAttr(dynamic)
    friction.CreateRestitutionAttr(0.0)
    return material


def station_materials(stage, path, seed):
    rng = np.random.default_rng([seed, 601])
    settings = {"seed": seed}
    materials = {}
    for name, static, dynamic in [("Plastic", 1.2, 1.0), ("Table", 0.5, 0.5)]:
        factor = rng.uniform(0.85, 1.15)
        settings[name.lower()] = {
            "static_friction": static * factor,
            "dynamic_friction": dynamic * factor,
        }
        materials[name] = contact_material(
            stage, f"{path}/{name}Contact", static * factor, dynamic * factor
        )
    return materials, settings


def table_finish(stage, path, seed):
    """Set the matte finish on the table and its marks."""
    rng = np.random.default_rng([seed, 604])
    roughness = float(rng.uniform(0.82, 0.98))
    ior = float(rng.uniform(1.18, 1.33))
    material_path = path + "/TableFinish"
    mat = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("roughness", types.Float).Set(roughness)
    shader.CreateInput("ior", types.Float).Set(ior)
    shader.CreateInput("metallic", types.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, material_path + "/DisplayColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", types.String).Set("displayColor")
    reader.CreateInput("fallback", types.Float3).Set(Gf.Vec3f(*TABLE_RGB))
    shader.CreateInput("diffuseColor", types.Color3f).ConnectToSource(
        reader.CreateOutput("result", types.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    for name in ("Table", "TableSmudges"):
        prim = stage.GetPrimAtPath(f"{path}/{name}")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return {"roughness": roughness, "ior": ior, "metallic": 0.0}


def table_smudges(stage, path, origin, seed):
    """Use a flat mesh with a soft edge for each mark."""
    rng = np.random.default_rng([seed, 602])
    mesh = UsdGeom.Mesh.Define(stage, path + "/TableSmudges")
    points, indices, colors, marks = [], [], [], []
    sides = 12
    angles = np.arange(sides) * (2 * np.pi / sides)
    for i in range(10):
        center = rng.uniform([0.04, -0.29], [0.48, 0.27])
        radii = rng.uniform([0.010, 0.003], [0.044, 0.016])
        angle = rng.uniform(0, np.pi)
        strength = rng.uniform(0.06, 0.20)
        edge = rng.uniform(0.75, 1.2, sides)
        c, s = np.cos(angle), np.sin(angle)
        outline = np.column_stack((np.cos(angles), np.sin(angles))) * radii
        outline = (outline * edge[:, None]) @ np.array([[c, s], [-s, c]])
        # Keep each mark below the tape and above the table.
        z = origin[2] + 0.000025 + i * 0.000002
        start = len(points)
        for xy in [center, *(center + outline)]:
            points.append(Gf.Vec3f(float(origin[0] + xy[0]), float(origin[1] + xy[1]), z))
        colors.append(Gf.Vec3f(*(np.array(TABLE_RGB) * (1 - strength))))
        colors.extend([Gf.Vec3f(*TABLE_RGB)] * sides)
        for j in range(sides):
            indices.extend((start, start + 1 + j, start + 1 + (j + 1) % sides))
        marks.append({
            "center_xy_m": center.tolist(),
            "radii_m": radii.tolist(),
            "yaw_rad": angle,
            "strength": strength,
            "edge_scale": edge.tolist(),
        })
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr().Set(points)
    mesh.CreateFaceVertexCountsAttr().Set([3] * (len(indices) // 3))
    mesh.CreateFaceVertexIndicesAttr().Set(indices)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(colors)
    return marks
