"""
02_blender_render.py
Usage: blender -b <blend_file> --python 02_blender_render.py

Full Blender synthetic data rendering script (invoked by 03_render_operator.py).
Each frame produces three render passes:
  - 06_Raw_Output/images/{frame_id}.png                  Main colour image
  - 06_Raw_Output/masks/{frame_id}_mask_0_The_Box.png    Cardboard box mask
  - 06_Raw_Output/masks/{frame_id}_mask_{i}_{class}.png  Defect mask (if any)
"""

import bpy
import math
import random
import os
import json
import glob
from mathutils import Vector

# ==========================================
# 1. 路徑設定
# ==========================================
project_root    = r"D:\CardboardBox_detect"
CONFIG_DIR      = os.path.join(project_root, "06_Raw_Output", "configs")
OUTPUT_IMG_DIR  = os.path.join(project_root, "06_Raw_Output", "images")
OUTPUT_MASK_DIR = os.path.join(project_root, "06_Raw_Output", "masks")
HDRI_DIR        = os.path.join(project_root, "01_Assets", "HDRIs")
GROUND_DIR      = os.path.join(project_root, "01_Assets", "Ground")
DECALS_DIR      = os.path.join(project_root, "01_Assets", "decals", "defects")

for path in [OUTPUT_IMG_DIR, OUTPUT_MASK_DIR]:
    os.makedirs(path, exist_ok=True)

# 紙箱世界尺寸 (由 scene_spec.md 確認)
L_X, W_Y, H_Z = 0.303, 0.265, 0.210

# ==========================================
# 2. 工具函式 (移植自 hsd_pipeline_mvp_v15.py)
# ==========================================

def duplicate_with_children(obj):
    """複製物件及所有子物件，並修復 Shrinkwrap modifier target"""
    obs = []
    def make_copy(o, parent=None):
        new_obj = o.copy()
        if o.data:
            new_obj.data = o.data.copy()
        bpy.context.collection.objects.link(new_obj)
        obs.append(new_obj)
        if parent:
            new_obj.parent = parent
            new_obj.matrix_parent_inverse = o.matrix_parent_inverse.copy()
        for child in o.children:
            make_copy(child, new_obj)
        return new_obj
    root_copy = make_copy(obj)
    for p in obs:
        p.hide_render = False
        p.hide_viewport = False
        for mod in p.modifiers:
            if mod.type == 'SHRINKWRAP' and mod.target == obj:
                mod.target = root_copy
    return root_copy, obs


def apply_dynamic_ground(ground_obj, ground_config):
    """動態替換地面 PBR 貼圖與 UV 設定"""
    if not ground_obj or not ground_obj.active_material:
        return
    mat = ground_obj.active_material
    nodes = mat.node_tree.nodes
    mapping_node = nodes.get("Node_Mapping")
    if mapping_node:
        scale = ground_config["uv_scale"]
        mapping_node.inputs['Scale'].default_value = (scale, scale, scale)
        mapping_node.inputs['Rotation'].default_value[2] = math.radians(ground_config["uv_rotation_z"])
        mapping_node.inputs['Location'].default_value[0] = ground_config.get(
            "uv_location_x", random.uniform(-100, 100))
        mapping_node.inputs['Location'].default_value[1] = ground_config.get(
            "uv_location_y", random.uniform(-100, 100))
    target_pbr_dir = os.path.join(GROUND_DIR, ground_config["pbr_folder"])
    if not os.path.exists(target_pbr_dir):
        return
    texture_mapping = {
        "Tex_Color":     "*Color.jpg",
        "Tex_Roughness": "*Roughness.jpg",
        "Tex_Normal":    "*NormalDX.jpg",
    }
    for node_name, pattern in texture_mapping.items():
        if node_name in nodes:
            matched = glob.glob(os.path.join(target_pbr_dir, pattern))
            if matched:
                img_path = matched[0]
                img_name = os.path.basename(img_path)
                if img_name not in bpy.data.images:
                    new_img = bpy.data.images.load(img_path)
                else:
                    new_img = bpy.data.images[img_name]
                nodes[node_name].image = new_img
                if node_name != "Tex_Color":
                    new_img.colorspace_settings.name = 'Non-Color'


def apply_dynamic_decal(obj_copy, obj_name):
    """動態替換 Decal 貼圖 (遞迴搜尋子資料夾)"""
    mat = obj_copy.active_material
    if not mat or not mat.use_nodes:
        return
    if not os.path.exists(DECALS_DIR):
        print(f"⚠️ Decal 資料夾不存在: {DECALS_DIR}")
        return
    keyword = obj_name.split("_")[0].lower()   # "Stain_Decal" → "stain"
    all_pngs = glob.glob(os.path.join(DECALS_DIR, "**", "*.png"), recursive=True)
    matched = [f for f in all_pngs if keyword in os.path.basename(f).lower()]
    if not matched:
        print(f"⚠️ 找不到 '{keyword}' Decal，略過貼圖替換。")
        return
    chosen = random.choice(matched)
    img_name = os.path.basename(chosen)
    if img_name not in bpy.data.images:
        new_img = bpy.data.images.load(chosen)
    else:
        new_img = bpy.data.images[img_name]
    # Puncture decal：強制 Non-Color（深色破口在 shader 計算時不受 sRGB gamma 扭曲）
    if keyword == "puncture":
        new_img.colorspace_settings.name = 'Non-Color'
    for node in mat.node_tree.nodes:
        if node.type == 'TEX_IMAGE':
            node.image = new_img
            break


def uv_to_local_coords(face, u, v, decal_scale):
    """將 UV(-1~1) 轉換為箱體表面局部座標 (Rule B 使用)"""
    decal_radius = (0.1500 * decal_scale) / 2.0
    safe_x = max(0, (L_X / 2.0) - decal_radius - 0.01)
    safe_y = max(0, (W_Y / 2.0) - decal_radius - 0.01)
    safe_z = max(0, (H_Z / 2.0) - decal_radius - 0.01)
    margin = 0.015
    x_b, y_b, z_b = L_X / 2.0, W_Y / 2.0, H_Z / 2.0
    if face == 'TOP':    return Vector((u * safe_x, v * safe_y,  z_b + margin))
    if face == 'BOTTOM': return Vector((u * safe_x, v * safe_y, -z_b - margin))
    if face == 'FRONT':  return Vector((u * safe_x, -y_b - margin, v * safe_z))
    if face == 'BACK':   return Vector((u * safe_x,  y_b + margin, v * safe_z))
    if face == 'LEFT':   return Vector((-x_b - margin, u * safe_y, v * safe_z))
    if face == 'RIGHT':  return Vector(( x_b + margin, u * safe_y, v * safe_z))
    return Vector((0, 0, z_b + margin))


def apply_face_rotation(obj, face, z_rot_degrees):
    """依面朝向設定物件旋轉 (Rule B 使用)"""
    obj.rotation_mode = 'ZYX'
    r = math.radians(z_rot_degrees)
    if face == 'TOP':    obj.rotation_euler = (0,           0, r)
    elif face == 'BOTTOM': obj.rotation_euler = (math.pi,    0, r)
    elif face == 'FRONT':  obj.rotation_euler = ( math.pi/2,  0, r)
    elif face == 'BACK':   obj.rotation_euler = (-math.pi/2,  0, r)
    elif face == 'LEFT':   obj.rotation_euler = (0, -math.pi/2, r)
    elif face == 'RIGHT':  obj.rotation_euler = (0,  math.pi/2, r)


def set_camera_spherical(cam, target_loc, radius, azimuth_deg, elevation_deg, jitter):
    """用球座標設定相機位置並讓相機朝向目標"""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cx = target_loc.x + radius * math.cos(el) * math.cos(az)
    cy = target_loc.y + radius * math.cos(el) * math.sin(az)
    cz = target_loc.z + radius * math.sin(el)
    cam.location = (cx, cy, cz)
    direction = (Vector(target_loc) + Vector(jitter)) - cam.location
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


def make_emission_mat(name, color=(1, 1, 1, 1)):
    """建立純色 Emission 材質，用於 Mask 渲染"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    out  = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
    emit = mat.node_tree.nodes.new('ShaderNodeEmission')
    emit.inputs['Color'].default_value    = color
    emit.inputs['Strength'].default_value = 1.0
    mat.node_tree.links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


def set_all_slots(obj, mat):
    """將物件所有材質槽設為同一材質"""
    for slot in obj.material_slots:
        slot.material = mat


def setup_alpha_preserved_mask(defect_obj):
    """根據 Decal 材質的 Alpha 通道建立 Emission Mask (移植並修復自 v15)"""
    mat = defect_obj.active_material
    if not mat or not mat.use_nodes:
        return
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if not bsdf:
        return
    if "Emission Color" not in bsdf.inputs:
        return
    bsdf.inputs["Emission Color"].default_value = (1, 1, 1, 1)
    alpha_socket = bsdf.inputs.get("Alpha")
    tree = mat.node_tree
    geom_node = tree.nodes.new('ShaderNodeNewGeometry')
    dot_node  = tree.nodes.new('ShaderNodeVectorMath')
    dot_node.operation = 'DOT_PRODUCT'
    tree.links.new(geom_node.outputs['Normal'],   dot_node.inputs[0])
    tree.links.new(geom_node.outputs['Incoming'], dot_node.inputs[1])
    abs_node = tree.nodes.new('ShaderNodeMath')
    abs_node.operation = 'ABSOLUTE'
    tree.links.new(dot_node.outputs['Value'], abs_node.inputs[0])
    if alpha_socket and alpha_socket.is_linked:
        source_alpha = alpha_socket.links[0].from_socket
        mul_node = tree.nodes.new('ShaderNodeMath')
        mul_node.operation = 'MULTIPLY'
        tree.links.new(source_alpha,           mul_node.inputs[0])
        tree.links.new(abs_node.outputs[0],    mul_node.inputs[1])
        tree.links.new(mul_node.outputs[0],    bsdf.inputs["Emission Strength"])
    else:
        tree.links.new(abs_node.outputs[0], bsdf.inputs["Emission Strength"])


def force_purge_unused_data():
    for _ in range(4):
        bpy.ops.outliner.orphans_purge(
            do_local_ids=True, do_linked_ids=True, do_recursive=True)


# ==========================================
# 3. 主執行迴圈
# ==========================================

def run_pipeline():
    scene = bpy.context.scene
    cam          = bpy.data.objects.get("Camera")
    original_box = bpy.data.objects.get("Cardboard_Box")

    if not cam or not original_box:
        print("❌ 找不到 Camera 或 Cardboard_Box，請確認 Blender 場景！")
        return

    scene.render.engine = 'CYCLES'
    scene.render.image_settings.file_format  = 'PNG'
    scene.render.image_settings.color_mode   = 'RGBA'
    scene.render.image_settings.color_depth  = '8'
    # 640×640 直接對齊 YOLO 輸入尺寸，省去後處理 resize，同時大幅縮短渲染時間
    scene.render.resolution_x          = 640
    scene.render.resolution_y          = 640
    scene.render.resolution_percentage = 100

    # ==========================================
    # GPU 加速設定（RTX 4050 OptiX）
    # 背景模式 (-b) 下 Blender 不會自動啟用 GPU，必須明確設定
    # ==========================================
    cycles_prefs = bpy.context.preferences.addons['cycles'].preferences
    # 優先嘗試 OptiX（RTX 專屬，比 CUDA 快 20-40%）；失敗則 fallback 到 CUDA
    for device_type in ('OPTIX', 'CUDA'):
        try:
            cycles_prefs.compute_device_type = device_type
            cycles_prefs.get_devices()
            enabled = [d for d in cycles_prefs.devices if d.type != 'CPU']
            if enabled:
                for d in cycles_prefs.devices:
                    d.use = (d.type != 'CPU')   # 只啟用 GPU，停用 CPU 裝置
                scene.cycles.device = 'GPU'
                print(f"  ✅ GPU 算圖已啟用 ({device_type})：{[d.name for d in enabled]}")
                break
        except Exception as e:
            print(f"  ⚠️ {device_type} 不可用，嘗試下一個... ({e})")
    else:
        scene.cycles.device = 'CPU'
        print("  ⚠️ 未找到可用 GPU，fallback 到 CPU 算圖")

    json_files = sorted(glob.glob(os.path.join(CONFIG_DIR, "*.json")))
    if not json_files:
        print(f"❌ 找不到 JSON 劇本！路徑: {CONFIG_DIR}")
        return

    print(f"\n🟢 找到 {len(json_files)} 個劇本，開始渲染...")

    # --- 記錄原始狀態 ---
    orig_cam_loc  = cam.location.copy()
    orig_cam_rot  = cam.rotation_euler.copy()
    world_tree    = scene.world.node_tree
    mapping_node  = world_tree.nodes.get("Mapping")
    env_node      = world_tree.nodes.get("Environment Texture")
    orig_hdri_rot = mapping_node.inputs['Rotation'].default_value[2] if mapping_node else 0.0

    original_states = {}
    for obj in scene.objects:
        original_states[obj.name] = {
            "hide_render":   obj.hide_render,
            "hide_viewport": obj.hide_viewport,
        }
        if obj.name not in ["Camera", "Ground"] and "Light" not in obj.name:
            obj.hide_render, obj.hide_viewport = True, True

    try:
        for json_path in json_files:
            with open(json_path, 'r') as f:
                config = json.load(f)

            frame_id = config["frame_id"]          # str: "train_0000"
            category = config.get("category", "")

            # --- 斷點續傳 ---
            if os.path.exists(os.path.join(OUTPUT_IMG_DIR, f"{frame_id}.png")):
                print(f"⏩ {frame_id}.png 已存在，跳過...")
                continue

            print(f"\n--- 執行劇本: {frame_id} ({category}) ---")

            objects_to_delete = []
            temp_mats         = []
            active_defects    = []

            # ==========================================
            # A. 複製紙箱，落地校正
            # ==========================================
            box_copy, all_parts = duplicate_with_children(original_box)
            objects_to_delete.extend(all_parts)

            loc_xy = config["box"].get("location_xy", [0.0, 0.0])
            rot_z  = config["box"].get("rotation_z", 0.0)
            box_copy.location = (loc_xy[0], loc_xy[1], 0)
            box_copy.rotation_euler = (0, 0, rot_z)
            bpy.context.view_layer.update()
            lowest_z = min(
                [(box_copy.matrix_world @ Vector(c)).z for c in box_copy.bound_box])
            box_copy.location.z -= lowest_z
            bpy.context.view_layer.update()

            # ==========================================
            # B. 部署 Decals
            # ==========================================
            # Rule B: 面定位式 (Puncture)
            for obj_data in config.get("objects", []):
                if obj_data["rule"] != "B":
                    continue
                orig_obj = bpy.data.objects.get(obj_data["name"])
                if not orig_obj:
                    continue
                obj_copy = orig_obj.copy()
                obj_copy.data = orig_obj.data.copy()
                bpy.context.collection.objects.link(obj_copy)
                objects_to_delete.append(obj_copy)
                obj_copy.hide_render = False
                if obj_copy.active_material:
                    mat_copy = obj_copy.active_material.copy()
                    obj_copy.active_material = mat_copy
                    temp_mats.append(mat_copy)
                    apply_dynamic_decal(obj_copy, obj_data["name"])
                s = obj_data["scale"]
                obj_copy.parent   = box_copy
                obj_copy.location = uv_to_local_coords(
                    obj_data["face"], obj_data["u"], obj_data["v"], s)
                apply_face_rotation(obj_copy, obj_data["face"], obj_data.get("rotation", 0))
                obj_copy.scale = (s, s, s)
                mod = obj_copy.modifiers.new(name="Wrap", type='SHRINKWRAP')
                mod.target       = box_copy
                mod.wrap_method  = 'NEAREST_SURFACEPOINT'
                mod.offset       = 0.0002 + (obj_data["z_index"] * 0.0001)
                if obj_data["type"] == "defect":
                    active_defects.append({"obj": obj_copy, "class_name": obj_data["name"]})

            # Rule A: 投影式 (Stain)
            for obj_data in config.get("objects", []):
                if obj_data["rule"] != "A":
                    continue
                orig_obj = bpy.data.objects.get(obj_data["name"])
                if not orig_obj:
                    continue
                empty_pivot = bpy.data.objects.new(f"_Pivot_{obj_data['name']}", None)
                bpy.context.collection.objects.link(empty_pivot)
                empty_pivot.location      = box_copy.location
                empty_pivot.rotation_euler = obj_data["empty_rotation"]
                objects_to_delete.append(empty_pivot)

                obj_copy = orig_obj.copy()
                obj_copy.data = orig_obj.data.copy()
                bpy.context.collection.objects.link(obj_copy)
                objects_to_delete.append(obj_copy)
                obj_copy.hide_render = False
                if obj_copy.active_material:
                    mat_copy = obj_copy.active_material.copy()
                    obj_copy.active_material = mat_copy
                    temp_mats.append(mat_copy)
                    apply_dynamic_decal(obj_copy, obj_data["name"])
                obj_copy.parent   = empty_pivot
                obj_copy.location = (0, 0, 0.25)
                s = obj_data["scale"]
                obj_copy.scale         = (s, s, s)
                obj_copy.rotation_euler = (0, 0, math.radians(obj_data.get("rotation", 0)))
                mod = obj_copy.modifiers.new(name="Wrap", type='SHRINKWRAP')
                mod.target              = box_copy
                mod.wrap_method         = 'PROJECT'
                mod.use_project_z       = True
                mod.use_negative_direction = True
                mod.offset              = 0.0002 + (obj_data["z_index"] * 0.0001)
                if obj_data["type"] == "defect":
                    active_defects.append({"obj": obj_copy, "class_name": obj_data["name"]})

            # ==========================================
            # C. 相機、HDRI、地面
            # ==========================================
            set_camera_spherical(
                cam, box_copy.location,
                config["camera"]["radius"],
                config["camera"]["azimuth"],
                config["camera"]["elevation"],
                config["camera"]["target_jitter"],
            )

            ground_obj = bpy.data.objects.get("Ground")

            if env_node and mapping_node and os.path.exists(HDRI_DIR):
                hdri_files = [f for f in os.listdir(HDRI_DIR) if f.endswith(".exr")]
                if hdri_files:
                    chosen_hdri = random.choice(hdri_files)
                    hdri_path   = os.path.join(HDRI_DIR, chosen_hdri)
                    if chosen_hdri not in bpy.data.images:
                        bpy.data.images.load(hdri_path)
                    env_node.image = bpy.data.images[chosen_hdri]
                mapping_node.inputs['Rotation'].default_value[2] = math.radians(
                    config["environment"]["hdri_rotation_z"])

            if ground_obj and "ground" in config["environment"]:
                apply_dynamic_ground(ground_obj, config["environment"]["ground"])

            # 世界光強度下限保障（避免全黑 HDRI 產生過暗場景）
            world_bg_main = scene.world.node_tree.nodes.get("Background")
            orig_main_bg_strength = world_bg_main.inputs[1].default_value if world_bg_main else 1.0
            bg_strength_mult = config["environment"].get("bg_strength", 1.0)
            if world_bg_main:
                world_bg_main.inputs[1].default_value = orig_main_bg_strength * bg_strength_mult

            # ==========================================
            # PASS 1: 主圖 (彩色，含 Denoising)
            # ==========================================
            scene.cycles.use_denoising = True
            scene.cycles.samples       = 128   # 升級2：GPU 加速後提升樣本數，降低高光噪點
            scene.render.filepath      = os.path.join(OUTPUT_IMG_DIR, f"{frame_id}.png")
            bpy.ops.render.render(write_still=True)
            print(f"  ✅ PASS1 主圖: {frame_id}.png")

            # ==========================================
            # PASS 2 & 3 共用: 關世界背景光、藏地面
            # ==========================================
            world_bg = scene.world.node_tree.nodes.get("Background")
            if world_bg:
                world_bg.inputs[1].default_value = 0.0
            if ground_obj:
                ground_obj.hide_render = True
            scene.cycles.use_denoising = False
            scene.cycles.samples       = 8

            # ==========================================
            # PASS 2: 紙箱 Mask (白箱，藏 Decals)
            # ==========================================
            for d in active_defects:
                d["obj"].hide_render = True

            white_mat = make_emission_mat("_TMP_White", (1, 1, 1, 1))
            temp_mats.append(white_mat)
            for part in all_parts:
                if part.type == 'MESH':
                    set_all_slots(part, white_mat)

            scene.render.filepath = os.path.join(
                OUTPUT_MASK_DIR, f"{frame_id}_mask_0_The_Box.png")
            bpy.ops.render.render(write_still=True)
            print(f"  ✅ PASS2 紙箱 Mask: {frame_id}_mask_0_The_Box.png")

            # ==========================================
            # PASS 3: 瑕疵 Masks (黑箱，逐一 Decal 發光)
            # ==========================================
            if active_defects:
                for d in active_defects:
                    d["obj"].hide_render = False
                # 膠帶不屬於瑕疵，隱藏
                for obj in objects_to_delete:
                    if "Tape" in obj.name:
                        obj.hide_render = True

                black_mat = make_emission_mat("_TMP_Black", (0, 0, 0, 1))
                temp_mats.append(black_mat)
                for part in all_parts:
                    if part.type == 'MESH':
                        set_all_slots(part, black_mat)

                # 記錄原始（帶貼圖）材質
                for d in active_defects:
                    d["orig_mat"] = d["obj"].active_material

                for i, target_defect in enumerate(active_defects):
                    # 所有 Decal 先換黑，主角換回原本並設 Emission
                    for d in active_defects:
                        d["obj"].active_material = black_mat
                    target_obj = target_defect["obj"]
                    target_obj.active_material = target_defect["orig_mat"].copy()
                    temp_mats.append(target_obj.active_material)
                    setup_alpha_preserved_mask(target_obj)

                    mask_name = f"{frame_id}_mask_{i}_{target_defect['class_name']}.png"
                    scene.render.filepath = os.path.join(OUTPUT_MASK_DIR, mask_name)
                    bpy.ops.render.render(write_still=True)
                    print(f"  ✅ PASS3[{i}] 瑕疵 Mask: {mask_name}")

            # ==========================================
            # 清理本幀暫時物件
            # ==========================================
            if world_bg:
                # 還原到 frame 開始前的真實原值（不是乘過 bg_strength 的值）
                world_bg.inputs[1].default_value = orig_main_bg_strength
            if ground_obj:
                ground_obj.hide_render = False

            for obj in objects_to_delete:
                bpy.data.objects.remove(obj, do_unlink=True)
            # 材質孤兒由 finally 的 force_purge 統一清理

            print(f"  🗑️  {frame_id} 暫時物件已清理。")

    finally:
        # --- 還原母體場景狀態 ---
        for obj_name, states in original_states.items():
            if obj_name in bpy.data.objects:
                bpy.data.objects[obj_name].hide_render   = states["hide_render"]
                bpy.data.objects[obj_name].hide_viewport = states["hide_viewport"]
        cam.location      = orig_cam_loc
        cam.rotation_euler = orig_cam_rot
        if mapping_node:
            mapping_node.inputs['Rotation'].default_value[2] = orig_hdri_rot
        bpy.context.view_layer.update()
        force_purge_unused_data()
        print("\n🔄 已還原母體狀態，深度記憶體清理完成。")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("🎬 [02_blender_render.py] 啟動算圖流水線...")
    print("=" * 50 + "\n")
    run_pipeline()
