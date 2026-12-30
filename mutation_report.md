# Mutation Testing Report (#22881 gfx_engine Security Patching)

- **Generated (UTC)**: `2026-12-30T13:46:32.329171+00:00`
- **Python**: `3.12.10`
- **Target**: `solution`
- **Score**: **12 / 12** killed (`100.0%`)
- **Survived**: `0` | **Not Applicable**: `0`

| ID | Category | File | Status | Exit | First Failing Test |
| --- | --- | --- | --- | ---: | --- |
| `M01_disable_face_index_bounds` | Mesh Bounds | `gfx_engine/assets/obj_gltf_parser.py` | **killed** | 1 | `tests/test_mesh_bounds.py::test_oob_vertex_index_rejected` |
| `M02_allow_negative_obj_index` | Mesh Bounds | `gfx_engine/assets/obj_gltf_parser.py` | **killed** | 1 | `tests/test_mesh_bounds.py::test_oob_vertex_index_rejected` |
| `M03_allow_gltf_buffer_overflow` | glTF Buffer Safety | `gfx_engine/assets/obj_gltf_parser.py` | **killed** | 1 | `tests/test_mesh_bounds.py::test_oob_vertex_index_rejected` |
| `M04_texture_dim_32bit_overflow` | Texture Integer Overflow | `gfx_engine/assets/texture_loader.py` | **killed** | 1 | `tests/test_texture_and_path_security.py::test_texture_bomb_and_overflow_blocked` |
| `M05_unbounded_zlib_decompress` | Texture Bomb | `gfx_engine/assets/texture_loader.py` | **killed** | 1 | `tests/test_texture_and_path_security.py::test_texture_bomb_and_overflow_blocked` |
| `M06_allow_material_dotdot_traversal` | Path Traversal | `gfx_engine/assets/material_resolver.py` | **killed** | 1 | `tests/test_mesh_bounds.py::test_gltf_external_bin_traversal_blocked` |
| `M07_skip_symlink_resolve_escape` | Symlink Escape | `gfx_engine/assets/material_resolver.py` | **killed** | 1 | `tests/test_texture_and_path_security.py::test_material_path_traversal_blocked` |
| `M08_remove_macro_depth_cap` | Shader Macro Safety | `gfx_engine/shader/macro_preproc.py` | **killed** | 1 | `tests/test_shader_and_rasterizer.py::test_shader_macro_recursion_capped` |
| `M09_remove_macro_output_cap` | Shader Macro Safety | `gfx_engine/shader/macro_preproc.py` | **killed** | 1 | `tests/test_shader_and_rasterizer.py::test_shader_macro_recursion_capped` |
| `M10_swallow_security_error_fake_frame` | Fail-Closed Rendering | `gfx_engine/render/soft_rasterizer.py` | **killed** | 1 | `tests/test_shader_and_rasterizer.py::test_render_scene_propagates_security_errors` |
| `M11_leak_host_path_in_error` | Error Redaction | `gfx_engine/assets/material_resolver.py` | **killed** | 1 | `tests/test_texture_and_path_security.py::test_material_path_traversal_blocked` |
| `M12_break_benign_normal_interp` | Rendering Parity | `gfx_engine/render/soft_rasterizer.py` | **killed** | 1 | `tests/test_shader_and_rasterizer.py::test_benign_scene_pixel_parity` |
