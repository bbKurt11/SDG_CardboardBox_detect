# Blender Scene Health Check Report

> 自動生成。請勿手動修改。

## 渲染設定

| 項目 | 值 |
|------|----|
| Engine | `CYCLES` |
| 解析度 | `1024 x 1024` @ `100%` |
| Cycles Samples | `8` |
| Cycles Denoising | `False` |
| 輸出格式 | `PNG` / Color: `RGBA` / Depth: `8` |
| 預設輸出路徑 | `D:\AICV_Project_HSD\05_Output_Material\defect_mask\train\train_0199_mask_3_Scratch_Decal.png` |

## 相機 (Camera)

| 項目 | 值 |
|------|----|
| Location | `[1.849, 1.867, 1.061]` |
| Rotation | `[1.2256, -0.0, 2.3718]` |
| Lens | `85.0 mm` |
| Type | `PERSP` |

## World / HDRI

World: `World`

| Node Name | Type | 備註 |
|-----------|------|------|
| `World Output` | `OUTPUT_WORLD` |  |
| `Background` | `BACKGROUND` |  |
| `Environment Texture` | `TEX_ENVIRONMENT` | 目前圖片: `modern_evening_street_2k.exr` |
| `Mapping` | `MAPPING` | Rotation: `[0.0, 0.0, 0.0]` |
| `Texture Coordinate` | `TEX_COORD` |  |

## Collections

### `Collection`
- hide_render: `False` / hide_viewport: `False`
- 物件: `Camera`, `Ground`, `Tape_1`, `Tape_2`, `Cardboard_Box`
### `Defects`
- hide_render: `False` / hide_viewport: `False`
- 物件: `Puncture_Decal`, `Stain_Decal`

## 關鍵物件規格

### ✅ `Cardboard_Box`
| 項目 | 值 |
|------|----|
| Type | `MESH` |
| Location | `[0.0, 0.0, 0.1]` |
| Scale | `[1.0, 1.0, 1.0]` |
| Dimensions (World) | `[0.3033, 0.2653, 0.2102]` m |
| hide_render | `False` |
| hide_viewport | `False` |
| Parent | `None` |
| Children | `Tape_1`, `Tape_2` |
| Collections | `Collection` |

**Modifiers:**
- `Subdivision` (SUBSURF)
- `Bevel` (BEVEL)
- `Cast` (CAST)

**Material Slots:**
- Slot `carton.001` — use_nodes: `True`
  - Nodes: `Principled BSDF(BSDF_PRINCIPLED)`, `Material Output(OUTPUT_MATERIAL)`, `Noise Texture(TEX_NOISE)`, `Normal Map(NORMAL_MAP)`, `Image Texture.003(TEX_IMAGE)`, `Image Texture.005(TEX_IMAGE)`, `Image Texture(TEX_IMAGE)`, `Mapping(MAPPING)`, `Texture Coordinate(TEX_COORD)`, `Mix.001(MIX)`, `Bump(BUMP)`, `Image Texture.002(TEX_IMAGE)`, `RGB(RGB)`, `Mix(MIX)`
- Slot `Material` — use_nodes: `True`
  - Nodes: `Principled BSDF(BSDF_PRINCIPLED)`, `Material Output(OUTPUT_MATERIAL)`

### ✅ `Puncture_Decal`
| 項目 | 值 |
|------|----|
| Type | `MESH` |
| Location | `[0.0, 0.0, 0.0]` |
| Scale | `[1.0, 1.0, 1.0]` |
| Dimensions (World) | `[0.15, 0.15, 0.0]` m |
| hide_render | `False` |
| hide_viewport | `False` |
| Parent | `None` |
| Children | (無) |
| Collections | `Defects` |

**Modifiers:**
- `Subdivision` (SUBSURF)

**Material Slots:**
- Slot `Puncture` — use_nodes: `True`
  - Nodes: `Material Output(OUTPUT_MATERIAL)`, `Image Texture(TEX_IMAGE)`, `Principled BSDF(BSDF_PRINCIPLED)`, `Color Ramp(VALTORGB)`, `Gamma(GAMMA)`, `Color Ramp.001(VALTORGB)`, `Bump(BUMP)`

### ✅ `Stain_Decal`
| 項目 | 值 |
|------|----|
| Type | `MESH` |
| Location | `[0.0, 0.0, 0.0]` |
| Scale | `[1.0, 1.0, 1.0]` |
| Dimensions (World) | `[0.15, 0.15, 0.0]` m |
| hide_render | `False` |
| hide_viewport | `False` |
| Parent | `None` |
| Children | (無) |
| Collections | `Defects` |

**Modifiers:**
- `Subdivision` (SUBSURF)

**Material Slots:**
- Slot `Stain` — use_nodes: `True`
  - Nodes: `Material Output(OUTPUT_MATERIAL)`, `Image Texture(TEX_IMAGE)`, `Principled BSDF(BSDF_PRINCIPLED)`, `Color Ramp(VALTORGB)`, `Math(MATH)`, `Mapping(MAPPING)`, `Texture Coordinate(TEX_COORD)`, `Vector Math(VECT_MATH)`, `Mix.001(MIX)`, `Vector Math.001(VECT_MATH)`, `Color Ramp.002(VALTORGB)`, `Math.001(MATH)`, `Color Ramp.001(VALTORGB)`, `Noise Texture(TEX_NOISE)`, `Bump(BUMP)`

### ✅ `Ground`
| 項目 | 值 |
|------|----|
| Type | `MESH` |
| Location | `[0.0, -1.476, 0.0]` |
| Scale | `[1.0, 1.0, 1.0]` |
| Dimensions (World) | `[20.0, 20.0, 0.0]` m |
| hide_render | `False` |
| hide_viewport | `False` |
| Parent | `None` |
| Children | (無) |
| Collections | `Collection` |

**Material Slots:**
- Slot `Dynamic_Ground` — use_nodes: `True`
  - Nodes: `Principled BSDF(BSDF_PRINCIPLED)`, `Material Output(OUTPUT_MATERIAL)`, `Tex_Roughness(TEX_IMAGE)`, `Tex_Color(TEX_IMAGE)`, `Tex_Normal(TEX_IMAGE)`, `Node_Mapping(MAPPING)`, `Texture Coordinate(TEX_COORD)`, `Normal Map(NORMAL_MAP)`

### ✅ `Camera`
| 項目 | 值 |
|------|----|
| Type | `CAMERA` |
| Location | `[1.849, 1.867, 1.061]` |
| Scale | `[1.0, 1.0, 1.0]` |
| Dimensions (World) | `[0.0, 0.0, 0.0]` m |
| hide_render | `False` |
| hide_viewport | `False` |
| Parent | `None` |
| Children | (無) |
| Collections | `Collection` |

## Cardboard_Box 子物件

### `Tape_1` (MESH)
- hide_render: `False` / hide_viewport: `False`
- Modifiers: `Subdivision(SUBSURF)`, `Shrinkwrap(SHRINKWRAP)`, `Solidify(SOLIDIFY)`, `Displace(DISPLACE)`, `Bevel(BEVEL)`
- Material: `real_tape`
  - TEX_IMAGE `Image Texture` → `cHJpdmF0ZS9sci9pbWFnZXMvd2Vic2l0ZS8yMDI0LTEyL3Jhd3BpeGVsb2ZmaWN`
### `Tape_2` (MESH)
- hide_render: `False` / hide_viewport: `False`
- Modifiers: `Subdivision(SUBSURF)`, `Shrinkwrap(SHRINKWRAP)`, `Solidify(SOLIDIFY)`, `Displace(DISPLACE)`, `Bevel(BEVEL)`
- Material: `real_tape`
  - TEX_IMAGE `Image Texture` → `cHJpdmF0ZS9sci9pbWFnZXMvd2Vic2l0ZS8yMDI0LTEyL3Jhd3BpeGVsb2ZmaWN`

## 場景所有物件一覽

| 物件名稱 | Type | hide_render | Parent | Collections |
|----------|------|-------------|--------|-------------|
| `Camera` | `CAMERA` | `False` | `-` | Collection |
| `Cardboard_Box` | `MESH` | `False` | `-` | Collection |
| `Ground` | `MESH` | `False` | `-` | Collection |
| `Puncture_Decal` | `MESH` | `False` | `-` | Defects |
| `Stain_Decal` | `MESH` | `False` | `-` | Defects |
| `Tape_1` | `MESH` | `False` | `Cardboard_Box` | Collection |
| `Tape_2` | `MESH` | `False` | `Cardboard_Box` | Collection |

## 診斷摘要

✅ 所有關鍵規格正常，場景可供流水線使用。
