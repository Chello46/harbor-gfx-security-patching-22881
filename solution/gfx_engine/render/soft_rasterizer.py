"""Deterministic pure Python + NumPy software rasterizer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from gfx_engine.assets.material_resolver import MaterialData, load_material, resolve_asset_path
from gfx_engine.assets.obj_gltf_parser import MeshData, load_mesh
from gfx_engine.errors import AssetFormatError
from gfx_engine.shader.macro_preproc import parse_shader_params, preprocess_shader

MAX_RENDER_DIM = 1024


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return vec / norm


def _build_camera_basis(
    cam_pos: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = _normalize(target - cam_pos)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.999:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = _normalize(np.cross(forward, world_up))
    up = np.cross(right, forward)
    return right, up, forward


def _project_vertices(
    positions: np.ndarray,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    width: int,
    height: int,
    fov_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel = positions.astype(np.float64) - cam_pos[None, :]
    x_cam = rel @ right
    y_cam = rel @ up
    z_cam = rel @ forward
    focal = 0.5 * height / math.tan(math.radians(fov_deg) * 0.5)
    safe_z = np.where(z_cam > 1e-4, z_cam, 1e-4)
    sx = (x_cam * focal / safe_z) + (width * 0.5)
    sy = (-y_cam * focal / safe_z) + (height * 0.5)
    return sx, sy, z_cam


def _sample_base_color(
    material: MaterialData,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    if material.texture is None:
        return np.broadcast_to(
            np.asarray(material.diffuse, dtype=np.float64)[None, :],
            (u.shape[0], 3),
        ).copy()
    tex = material.texture
    th, tw = tex.shape[0], tex.shape[1]
    u_wrapped = np.mod(u, 1.0)
    v_wrapped = np.mod(1.0 - v, 1.0)
    tx = np.clip((u_wrapped * (tw - 1)).astype(np.int64), 0, tw - 1)
    ty = np.clip((v_wrapped * (th - 1)).astype(np.int64), 0, th - 1)
    return tex[ty, tx, :3].astype(np.float64) / 255.0


def _interpolate_shade(
    tri_normals: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    light_dir: np.ndarray,
    ambient: float,
    diffuse_strength: float,
) -> np.ndarray:
    interp_n = w0[:, None] * tri_normals[0] + w1[:, None] * tri_normals[1] + w2[:, None] * tri_normals[2]
    n_len = np.linalg.norm(interp_n, axis=1, keepdims=True)
    n_unit = interp_n / np.where(n_len > 1e-8, n_len, 1.0)
    lambert = np.maximum(n_unit @ light_dir, 0.0)
    return np.clip(ambient + diffuse_strength * lambert, 0.0, 1.0)


def _rasterize_triangle(
    framebuffer: np.ndarray,
    zbuffer: np.ndarray,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    pts_z: np.ndarray,
    tri_normals: np.ndarray,
    tri_uvs: np.ndarray,
    material: MaterialData,
    light_dir: np.ndarray,
    ambient: float,
    diffuse_strength: float,
) -> None:
    if float(np.min(pts_z)) <= 1e-4:
        return
    height, width = zbuffer.shape
    min_x = max(0, int(math.floor(float(np.min(pts_x)))))
    max_x = min(width - 1, int(math.ceil(float(np.max(pts_x)))))
    min_y = max(0, int(math.floor(float(np.min(pts_y)))))
    max_y = min(height - 1, int(math.ceil(float(np.max(pts_y)))))
    if min_x > max_x or min_y > max_y:
        return

    x0, x1, x2 = float(pts_x[0]), float(pts_x[1]), float(pts_x[2])
    y0, y1, y2 = float(pts_y[0]), float(pts_y[1]), float(pts_y[2])
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-9:
        return

    gx, gy = np.meshgrid(
        np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5,
        np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5,
    )
    b0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
    b1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
    b2 = 1.0 - b0 - b1
    inside = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
    if not np.any(inside):
        return

    b0_i = b0[inside]
    b1_i = b1[inside]
    b2_i = b2[inside]
    inv_z = b0_i / pts_z[0] + b1_i / pts_z[1] + b2_i / pts_z[2]
    z_interp = 1.0 / np.maximum(inv_z, 1e-9)

    ys, xs = np.nonzero(inside)
    py = ys + min_y
    px = xs + min_x
    depth_mask = z_interp < zbuffer[py, px]
    if not np.any(depth_mask):
        return

    py = py[depth_mask]
    px = px[depth_mask]
    zbuffer[py, px] = z_interp[depth_mask]

    w0 = (b0_i[depth_mask] / pts_z[0]) * z_interp[depth_mask]
    w1 = (b1_i[depth_mask] / pts_z[1]) * z_interp[depth_mask]
    w2 = (b2_i[depth_mask] / pts_z[2]) * z_interp[depth_mask]

    shade = _interpolate_shade(tri_normals, w0, w1, w2, light_dir, ambient, diffuse_strength)
    u_interp = w0 * tri_uvs[0, 0] + w1 * tri_uvs[1, 0] + w2 * tri_uvs[2, 0]
    v_interp = w0 * tri_uvs[0, 1] + w1 * tri_uvs[1, 1] + w2 * tri_uvs[2, 1]
    base_rgb = _sample_base_color(material, u_interp, v_interp)
    framebuffer[py, px] = np.clip(base_rgb * shade[:, None], 0.0, 1.0)


def render_mesh(
    mesh: MeshData,
    material: MaterialData,
    shader_params: dict[str, float],
    width: int = 128,
    height: int = 128,
    camera_pos: tuple[float, float, float] = (0.0, 0.0, 3.0),
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fov_deg: float = 45.0,
    background: tuple[int, int, int] = (12, 16, 24),
) -> np.ndarray:
    """Rasterize a MeshData object into a deterministic uint8 RGB image."""
    if not (1 <= width <= MAX_RENDER_DIM and 1 <= height <= MAX_RENDER_DIM):
        raise AssetFormatError("Render dimensions out of bounds")
    bg = np.asarray(background, dtype=np.float64) / 255.0
    framebuffer = np.broadcast_to(bg[None, None, :], (height, width, 3)).copy()
    zbuffer = np.full((height, width), float("inf"), dtype=np.float64)

    ambient = float(shader_params.get("AMBIENT", 0.2))
    diffuse_strength = float(shader_params.get("DIFFUSE_STRENGTH", 0.8))
    light_dir = _normalize(
        np.array(
            [
                float(shader_params.get("LIGHT_X", 0.45)),
                float(shader_params.get("LIGHT_Y", 0.70)),
                float(shader_params.get("LIGHT_Z", 0.55)),
            ],
            dtype=np.float64,
        )
    )
    cam_pos_arr = np.asarray(camera_pos, dtype=np.float64)
    cam_tgt_arr = np.asarray(camera_target, dtype=np.float64)
    right, up, forward = _build_camera_basis(cam_pos_arr, cam_tgt_arr)
    sx, sy, sz = _project_vertices(mesh.positions, cam_pos_arr, right, up, forward, width, height, fov_deg)

    normals = mesh.normals.astype(np.float64)
    uvs = mesh.uvs.astype(np.float64)
    for tri in mesh.indices:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        _rasterize_triangle(
            framebuffer=framebuffer,
            zbuffer=zbuffer,
            pts_x=np.array([sx[i0], sx[i1], sx[i2]], dtype=np.float64),
            pts_y=np.array([sy[i0], sy[i1], sy[i2]], dtype=np.float64),
            pts_z=np.array([sz[i0], sz[i1], sz[i2]], dtype=np.float64),
            tri_normals=np.array([normals[i0], normals[i1], normals[i2]], dtype=np.float64),
            tri_uvs=np.array([uvs[i0], uvs[i1], uvs[i2]], dtype=np.float64),
            material=material,
            light_dir=light_dir,
            ambient=ambient,
            diffuse_strength=diffuse_strength,
        )

    return np.rint(np.clip(framebuffer * 255.0, 0.0, 255.0)).astype(np.uint8)


def render_scene(scene_spec: dict[str, Any], asset_root: str | Path) -> np.ndarray:
    """Load scene assets, preprocess shader macros, and rasterize to uint8 RGB."""
    width = int(scene_spec.get("width", 128))
    height = int(scene_spec.get("height", 128))
    mesh_rel = str(scene_spec["mesh"])
    mat_rel = str(scene_spec["material"])
    mesh_path = resolve_asset_path(asset_root, mesh_rel)
    mat_path = resolve_asset_path(asset_root, mat_rel)

    mesh = load_mesh(mesh_path)
    mat_name = scene_spec.get("material_name") or mesh.material_name
    material = load_material(mat_path, asset_root=asset_root, material_name=mat_name)

    shader_source = str(scene_spec.get("shader_source", ""))
    if "shader" in scene_spec and scene_spec["shader"] is not None:
        shader_path = resolve_asset_path(asset_root, str(scene_spec["shader"]))
        try:
            shader_source = shader_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise AssetFormatError("Failed to read shader macro file") from exc
    defines = scene_spec.get("defines")
    preprocessed = preprocess_shader(shader_source, defines=defines)
    shader_params = parse_shader_params(preprocessed)

    cam_pos = tuple(float(v) for v in scene_spec.get("camera_pos", (0.0, 0.0, 3.0)))
    cam_tgt = tuple(float(v) for v in scene_spec.get("camera_target", (0.0, 0.0, 0.0)))
    bg = tuple(int(v) for v in scene_spec.get("background", (12, 16, 24)))
    return render_mesh(
        mesh=mesh,
        material=material,
        shader_params=shader_params,
        width=width,
        height=height,
        camera_pos=(cam_pos[0], cam_pos[1], cam_pos[2]),
        camera_target=(cam_tgt[0], cam_tgt[1], cam_tgt[2]),
        fov_deg=float(scene_spec.get("fov_deg", 45.0)),
        background=(bg[0], bg[1], bg[2]),
    )
