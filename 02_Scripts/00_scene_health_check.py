"""
00_scene_health_check.py
Usage: blender -b <blend_file> --python 00_scene_health_check.py

Scans all Blender scene objects relevant to the pipeline and outputs a markdown
report, so developers can inspect exact scene specs without opening Blender.
"""

import bpy
import os
import json
from mathutils import Vector

# ==========================================
# 輸出路徑
# ==========================================
blend_dir = bpy.path.abspath("//")
if not blend_dir or blend_dir == "":
    project_root = r"D:\CardboardBox_detect"
else:
    project_root = os.path.dirname(os.path.normpath(blend_dir))

OUTPUT_JSON = os.path.join(project_root, "02_Scripts", "scene_spec.json")
OUTPUT_MD   = os.path.join(project_root, "02_Scripts", "scene_spec.md")

# ==========================================
# 工具函式
# ==========================================
def check_obj(name):
    obj = bpy.data.objects.get(name)
    if not obj:
        return {"exists": False}
    bb = obj.bound_box
    world_corners = [obj.matrix_world @ Vector(c) for c in bb]
    xs = [v.x for v in world_corners]
    ys = [v.y for v in world_corners]
    zs = [v.z for v in world_corners]
    return {
        "exists": True,
        "type": obj.type,
        "location": list(obj.location),
        "rotation_euler": list(obj.rotation_euler),
        "scale": list(obj.scale),
        "hide_render": obj.hide_render,
        "hide_viewport": obj.hide_viewport,
        "parent": obj.parent.name if obj.parent else None,
        "children": [c.name for c in obj.children],
        "collections": [c.name for c in obj.users_collection],
        "dimensions_world": [
            round(max(xs) - min(xs), 4),
            round(max(ys) - min(ys), 4),
            round(max(zs) - min(zs), 4),
        ],
        "modifiers": [{"name": m.name, "type": m.type} for m in obj.modifiers],
    }

def check_material(obj_name):
    obj = bpy.data.objects.get(obj_name)
    if not obj or not obj.active_material:
        return {"has_material": False}
    mat = obj.active_material
    if not mat.use_nodes:
        return {"has_material": True, "name": mat.name, "use_nodes": False}
    nodes = mat.node_tree.nodes
    node_list = []
    for n in nodes:
        entry = {"name": n.name, "type": n.type}
        if n.type == 'TEX_IMAGE':
            entry["image"] = n.image.name if n.image else None
            entry["filepath"] = bpy.path.abspath(n.image.filepath) if n.image and n.image.filepath else None
        node_list.append(entry)
    return {
        "has_material": True,
        "name": mat.name,
        "use_nodes": True,
        "nodes": node_list,
    }

def check_all_materials(obj_name):
    obj = bpy.data.objects.get(obj_name)
    if not obj:
        return []
    results = []
    for slot in obj.material_slots:
        if not slot.material:
            results.append({"slot": slot.name, "has_material": False})
            continue
        mat = slot.material
        nodes_info = []
        if mat.use_nodes:
            for n in mat.node_tree.nodes:
                entry = {"name": n.name, "type": n.type}
                if n.type == 'TEX_IMAGE':
                    entry["image"] = n.image.name if n.image else None
                nodes_info.append(entry)
        results.append({
            "slot": slot.name,
            "material_name": mat.name,
            "use_nodes": mat.use_nodes,
            "nodes": nodes_info,
        })
    return results

def check_world():
    world = bpy.context.scene.world
    if not world or not world.use_nodes:
        return {"has_world": False}
    nodes = world.node_tree.nodes
    node_list = []
    for n in nodes:
        entry = {"name": n.name, "type": n.type}
        if n.type == 'TEX_ENVIRONMENT':
            entry["image"] = n.image.name if n.image else None
        if n.type == 'MAPPING':
            rot = n.inputs['Rotation'].default_value
            entry["rotation"] = [round(r, 4) for r in rot]
        node_list.append(entry)
    return {"has_world": True, "name": world.name, "nodes": node_list}

def check_render():
    scene = bpy.context.scene
    r = scene.render
    return {
        "engine": scene.render.engine,
        "resolution_x": r.resolution_x,
        "resolution_y": r.resolution_y,
        "resolution_percentage": r.resolution_percentage,
        "cycles_samples": scene.cycles.samples if scene.render.engine == 'CYCLES' else None,
        "cycles_denoising": scene.cycles.use_denoising if scene.render.engine == 'CYCLES' else None,
        "output_path": r.filepath,
        "file_format": r.image_settings.file_format,
        "color_mode": r.image_settings.color_mode,
        "color_depth": r.image_settings.color_depth,
    }

def check_collections():
    result = {}
    for col in bpy.data.collections:
        result[col.name] = {
            "objects": [o.name for o in col.objects],
            "hide_render": col.hide_render,
            "hide_viewport": col.hide_viewport,
        }
    return result

def check_camera():
    cam_obj = bpy.data.objects.get("Camera")
    if not cam_obj or cam_obj.type != 'CAMERA':
        return {"exists": False}
    cam = cam_obj.data
    return {
        "exists": True,
        "location": list(cam_obj.location),
        "rotation_euler": [round(r, 4) for r in cam_obj.rotation_euler],
        "lens_mm": cam.lens,
        "sensor_width": cam.sensor_width,
        "clip_start": cam.clip_start,
        "clip_end": cam.clip_end,
        "camera_type": cam.type,
    }

# ==========================================
# 流水線關鍵物件清單
# ==========================================
CRITICAL_OBJECTS = [
    "Cardboard_Box",
    "Puncture_Decal",
    "Stain_Decal",
    "Ground",
    "Camera",
]

DECAL_EXPECTED_NODES = ["Principled BSDF", "Material Output"]

# ==========================================
# 主掃描邏輯
# ==========================================
def run_health_check():
    spec = {}

    # 1. 渲染設定
    spec["render_settings"] = check_render()

    # 2. 相機
    spec["camera"] = check_camera()

    # 3. 世界 / HDRI
    spec["world"] = check_world()

    # 4. 場景 Collections
    spec["collections"] = check_collections()

    # 5. 關鍵物件
    spec["objects"] = {}
    for name in CRITICAL_OBJECTS:
        spec["objects"][name] = check_obj(name)
        spec["objects"][name]["material_slots"] = check_all_materials(name)

    # 6. Cardboard_Box 的子物件
    box_obj = bpy.data.objects.get("Cardboard_Box")
    if box_obj:
        children_spec = {}
        for child in box_obj.children:
            children_spec[child.name] = {
                "type": child.type,
                "hide_render": child.hide_render,
                "hide_viewport": child.hide_viewport,
                "modifiers": [{"name": m.name, "type": m.type} for m in child.modifiers],
                "material_slots": check_all_materials(child.name),
            }
        spec["cardboard_box_children"] = children_spec

    # 7. 所有場景物件一覽
    spec["all_scene_objects"] = {}
    for obj in bpy.context.scene.objects:
        spec["all_scene_objects"][obj.name] = {
            "type": obj.type,
            "hide_render": obj.hide_render,
            "hide_viewport": obj.hide_viewport,
            "parent": obj.parent.name if obj.parent else None,
            "collections": [c.name for c in obj.users_collection],
        }

    return spec

# ==========================================
# 產生 Markdown 報告
# ==========================================
def generate_md(spec):
    lines = []
    lines.append("# Blender Scene Health Check Report\n")
    lines.append(f"> 自動生成。請勿手動修改。\n")

    # --- 渲染設定 ---
    lines.append("## 渲染設定\n")
    r = spec["render_settings"]
    lines.append(f"| 項目 | 值 |")
    lines.append(f"|------|----|")
    lines.append(f"| Engine | `{r['engine']}` |")
    lines.append(f"| 解析度 | `{r['resolution_x']} x {r['resolution_y']}` @ `{r['resolution_percentage']}%` |")
    lines.append(f"| Cycles Samples | `{r['cycles_samples']}` |")
    lines.append(f"| Cycles Denoising | `{r['cycles_denoising']}` |")
    lines.append(f"| 輸出格式 | `{r['file_format']}` / Color: `{r['color_mode']}` / Depth: `{r['color_depth']}` |")
    lines.append(f"| 預設輸出路徑 | `{r['output_path']}` |")
    lines.append("")

    # --- 相機 ---
    lines.append("## 相機 (Camera)\n")
    c = spec["camera"]
    if c["exists"]:
        lines.append(f"| 項目 | 值 |")
        lines.append(f"|------|----|")
        lines.append(f"| Location | `{[round(v,3) for v in c['location']]}` |")
        lines.append(f"| Rotation | `{c['rotation_euler']}` |")
        lines.append(f"| Lens | `{c['lens_mm']} mm` |")
        lines.append(f"| Type | `{c['camera_type']}` |")
    else:
        lines.append("**⚠️ Camera 物件不存在！**")
    lines.append("")

    # --- World ---
    lines.append("## World / HDRI\n")
    w = spec["world"]
    if w["has_world"]:
        lines.append(f"World: `{w['name']}`\n")
        lines.append("| Node Name | Type | 備註 |")
        lines.append("|-----------|------|------|")
        for n in w["nodes"]:
            note = ""
            if n["type"] == "TEX_ENVIRONMENT":
                note = f"目前圖片: `{n.get('image', 'None')}`"
            if n["type"] == "MAPPING":
                note = f"Rotation: `{n.get('rotation', [])}`"
            lines.append(f"| `{n['name']}` | `{n['type']}` | {note} |")
    else:
        lines.append("**⚠️ World 或 World Nodes 不存在！**")
    lines.append("")

    # --- Collections ---
    lines.append("## Collections\n")
    for col_name, col_data in spec["collections"].items():
        lines.append(f"### `{col_name}`")
        lines.append(f"- hide_render: `{col_data['hide_render']}` / hide_viewport: `{col_data['hide_viewport']}`")
        lines.append(f"- 物件: {', '.join([f'`{o}`' for o in col_data['objects']]) or '(空)'}")
    lines.append("")

    # --- 關鍵物件 ---
    lines.append("## 關鍵物件規格\n")
    for name, data in spec["objects"].items():
        status = "✅" if data["exists"] else "❌ 不存在"
        lines.append(f"### {status} `{name}`")
        if not data["exists"]:
            lines.append("")
            continue
        lines.append(f"| 項目 | 值 |")
        lines.append(f"|------|----|")
        lines.append(f"| Type | `{data['type']}` |")
        lines.append(f"| Location | `{[round(v,3) for v in data['location']]}` |")
        lines.append(f"| Scale | `{[round(v,3) for v in data['scale']]}` |")
        lines.append(f"| Dimensions (World) | `{data['dimensions_world']}` m |")
        lines.append(f"| hide_render | `{data['hide_render']}` |")
        lines.append(f"| hide_viewport | `{data['hide_viewport']}` |")
        lines.append(f"| Parent | `{data['parent']}` |")
        lines.append(f"| Children | {', '.join([f'`{c}`' for c in data['children']]) or '(無)'} |")
        lines.append(f"| Collections | {', '.join([f'`{c}`' for c in data['collections']]) or '(無)'} |")

        if data["modifiers"]:
            lines.append(f"\n**Modifiers:**")
            for m in data["modifiers"]:
                lines.append(f"- `{m['name']}` ({m['type']})")

        if data["material_slots"]:
            lines.append(f"\n**Material Slots:**")
            for slot in data["material_slots"]:
                lines.append(f"- Slot `{slot.get('material_name', '(空)')}` — use_nodes: `{slot.get('use_nodes', False)}`")
                if slot.get("nodes"):
                    node_names = [f"`{n['name']}({n['type']})`" for n in slot["nodes"]]
                    lines.append(f"  - Nodes: {', '.join(node_names)}")
        lines.append("")

    # --- Cardboard_Box 子物件 ---
    if "cardboard_box_children" in spec:
        lines.append("## Cardboard_Box 子物件\n")
        for child_name, child_data in spec["cardboard_box_children"].items():
            lines.append(f"### `{child_name}` ({child_data['type']})")
            lines.append(f"- hide_render: `{child_data['hide_render']}` / hide_viewport: `{child_data['hide_viewport']}`")
            if child_data["modifiers"]:
                mods = ", ".join([f"`{m['name']}({m['type']})`" for m in child_data["modifiers"]])
                lines.append(f"- Modifiers: {mods}")
            if child_data["material_slots"]:
                for slot in child_data["material_slots"]:
                    mat_name = slot.get('material_name', '(空)')
                    lines.append(f"- Material: `{mat_name}`")
                    if slot.get("nodes"):
                        img_nodes = [n for n in slot["nodes"] if n["type"] == "TEX_IMAGE"]
                        for img_n in img_nodes:
                            lines.append(f"  - TEX_IMAGE `{img_n['name']}` → `{img_n.get('image', 'None')}`")
        lines.append("")

    # --- 全部物件一覽 ---
    lines.append("## 場景所有物件一覽\n")
    lines.append("| 物件名稱 | Type | hide_render | Parent | Collections |")
    lines.append("|----------|------|-------------|--------|-------------|")
    for obj_name, obj_data in sorted(spec["all_scene_objects"].items()):
        cols = ", ".join(obj_data["collections"])
        lines.append(f"| `{obj_name}` | `{obj_data['type']}` | `{obj_data['hide_render']}` | `{obj_data['parent'] or '-'}` | {cols} |")
    lines.append("")

    # --- 診斷摘要 ---
    lines.append("## 診斷摘要\n")
    issues = []
    for name in CRITICAL_OBJECTS:
        if not spec["objects"][name]["exists"]:
            issues.append(f"❌ `{name}` 物件不存在")
    if not spec["world"]["has_world"]:
        issues.append("❌ World / HDRI 節點設定缺失")
    if spec["render_settings"]["engine"] != "CYCLES":
        issues.append(f"⚠️ 渲染引擎為 `{spec['render_settings']['engine']}`，流水線預期使用 `CYCLES`")

    mapping_exists = any(n["name"] == "Mapping" for n in spec["world"].get("nodes", []))
    env_exists = any(n["type"] == "TEX_ENVIRONMENT" for n in spec["world"].get("nodes", []))
    if not mapping_exists:
        issues.append("⚠️ World 中找不到 `Mapping` 節點（HDRI 旋轉無法控制）")
    if not env_exists:
        issues.append("⚠️ World 中找不到 `Environment Texture` 節點")

    if not issues:
        lines.append("✅ 所有關鍵規格正常，場景可供流水線使用。")
    else:
        for issue in issues:
            lines.append(f"- {issue}")
    lines.append("")

    return "\n".join(lines)

# ==========================================
# 執行並輸出
# ==========================================
print("\n" + "="*50)
print("🔍 Blender Scene Health Check 開始...")
print("="*50 + "\n")

spec = run_health_check()

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(spec, f, indent=2, ensure_ascii=False, default=str)
print(f"✅ JSON 規格已輸出: {OUTPUT_JSON}")

md_content = generate_md(spec)
with open(OUTPUT_MD, "w", encoding="utf-8") as f:
    f.write(md_content)
print(f"✅ MD 報告已輸出: {OUTPUT_MD}")

print("\n" + "="*50)
print("🔍 健檢完成！請查看 scene_spec.md")
print("="*50 + "\n")
