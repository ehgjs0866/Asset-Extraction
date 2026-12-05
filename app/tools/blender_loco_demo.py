"""Blender 데모: 이동 궤적 + 발 고정 에셋(_loco.glb)을 바둑판 바닥 위에서 따라가며 렌더.

바둑판 바닥이 있어야 발이 미끄러지는지 눈으로 보인다. 카메라는 몸통 루트 뼈를 옆에서 따라간다.

사용 (Windows, 프로젝트 루트):
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --python app/tools/blender_loco_demo.py -- ^
      --glb app/output/baseline/dog_run_01/asset/run2_lr2e-5_s1.5_loco.glb --out app/output/baseline/dog_run_01/blender_loco [--frames 240]
"""
import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = set(bpy.data.objects) - before
    arm = next(o for o in new if o.type == "ARMATURE")
    mesh = next(o for o in new if o.type == "MESH" and o.parent == arm)
    for o in new:
        if o not in (arm, mesh):
            o.hide_render = o.hide_viewport = True
    return arm, mesh


def mat_color(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = 0.65
    return m


def mat_checker(scale):
    m = bpy.data.materials.new("checker")
    m.use_nodes = True
    nt = m.node_tree
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = scale
    chk.inputs["Color1"].default_value = (0.42, 0.44, 0.47, 1)
    chk.inputs["Color2"].default_value = (0.28, 0.3, 0.33, 1)
    nt.links.new(chk.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--res", type=int, nargs=2, default=[1280, 720])
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    arm, mesh = import_glb(args.glb)
    mesh.data.materials.clear()
    mesh.data.materials.append(mat_color("animal", (0.79, 0.6, 0.42)))
    act = arm.animation_data.action
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
    n = (f1 - f0 + 1) if args.frames <= 0 else min(args.frames, f1 - f0 + 1)
    scene.frame_start, scene.frame_end = f0, f0 + n - 1

    # 궤적 범위와 바닥 높이 (모든 프레임의 메시 최저점)
    root = arm.pose.bones["j00"]
    xs, ys, zmin = [], [], 1e9
    for f in range(f0, f0 + n, 4):
        scene.frame_set(f)
        p = arm.matrix_world @ root.head
        xs.append(p.x)
        ys.append(p.y)
        dg = bpy.context.evaluated_depsgraph_get()
        me = mesh.evaluated_get(dg)
        zmin = min(zmin, min((me.matrix_world @ v.co).z for v in me.data.vertices))
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    size = max(max(xs) - min(xs), max(ys) - min(ys)) + 8
    bpy.ops.mesh.primitive_plane_add(size=size, location=(cx, cy, zmin - 0.003))
    floor = bpy.context.object
    floor.data.materials.append(mat_checker(size / 0.5))  # 칸 크기 약 0.5

    # 카메라: 루트 뼈를 일정 거리에서 따라감 (위치만 따라가고 방향은 고정 → 바닥이 흘러가는 게 보임)
    target = bpy.data.objects.new("follow", None)
    scene.collection.objects.link(target)
    c = target.constraints.new("COPY_LOCATION")
    c.target, c.subtarget = arm, "j00"
    c.use_z = False
    target.location.z = zmin + 0.28 * max(mesh.dimensions)
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    cam.parent = target
    ext = max(mesh.dimensions)  # 몸 크기에 맞춰 카메라 거리 조절 (개 약 1.4 기준 거리 4.2)
    cam.location = (0.0, -3.0 * ext, 1.15 * ext)
    cam.data.lens = 35
    tr = cam.constraints.new("TRACK_TO")
    tr.target, tr.track_axis, tr.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = cam

    bpy.ops.object.light_add(type="SUN", rotation=(0.8, 0.15, 0.5))
    bpy.context.object.data.energy = 3.5
    w = bpy.data.worlds.new("World")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.055, 0.065, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    scene.world = w
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = args.res
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_overwrite = False  # 중단 후 다시 돌리면 이미 그린 프레임은 건너뜀
    scene.render.use_placeholder = True
    scene.frame_set(f0)
    bpy.ops.wm.save_as_mainfile(filepath=str((out / "loco_demo.blend").resolve()))
    scene.render.filepath = str((out / "frames" / "f_").resolve())
    bpy.ops.render.render(animation=True)
    print("[loco] rendered", n, "frames →", out / "frames")


if __name__ == "__main__":
    main()
