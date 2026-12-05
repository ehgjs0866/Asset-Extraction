"""Blender 데모: 추출한 에셋 확인 + BVH 모션을 체형이 다른 캐릭터에 리타겟팅.

장면: 왼쪽 = 영상에서 뽑은 원래 에셋(GLB, 메시·뼈대·애니메이션), 오른쪽 = 다른 체형 GLB(예: 고양이)에
       원래 영상의 BVH 모션을 옮겨 입힌 결과. .blend 파일과 PNG 프레임(→ mp4)을 저장한다.
리타겟팅: 뼈 이름이 같은(SMAL 35관절) 두 리그에서, 원본 뼈의 "쉬는 자세 대비 월드 회전 변화"를 대상 뼈의
          쉬는 자세에 곱해 프레임마다 키를 찍는다. 뼈 길이가 달라도 되고 뼈 roll 차이에 영향을 받지 않는다.
검증: --check 를 주면 같은 체형(원래 GLB 복사본)에 BVH를 리타겟팅해 GLB 자체 애니메이션과 관절 위치 차이를 출력.

사용 (Windows, 프로젝트 루트에서):
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --python app/tools/blender_retarget_demo.py -- ^
      --src app/output/baseline/dog_run_01/asset/run2_lr2e-5_s1.5 ^
      --body app/output/baseline/cat_walk_01/asset/run2_lr2e-5_s1.5.glb ^
      --out app/output/baseline/dog_run_01/blender [--frames 240] [--no_render] [--check]
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = set(bpy.data.objects) - before
    arm = next(o for o in new if o.type == "ARMATURE")
    mesh = next(o for o in new if o.type == "MESH" and o.parent == arm)
    for o in new:  # glTF 임포터가 뼈 표시용으로 만드는 도형 숨김
        if o not in (arm, mesh):
            o.hide_render = o.hide_viewport = True
    return arm, mesh


def import_bvh(path):
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(filepath=str(path), global_scale=0.01, rotate_mode="NATIVE")  # cm → m
    arm = next(iter(set(bpy.data.objects) - before))
    arm.hide_render = True
    return arm


def ordered_bones(arm):
    return sorted(arm.data.bones, key=lambda b: len(b.parent_recursive))


def retarget(src, tgt, frames, src_offset):
    """src(BVH 리그)의 모션을 tgt 리그에 키프레임으로 굽는다. tgt 프레임 f ← src 프레임 f + src_offset."""
    names = [b.name for b in ordered_bones(tgt) if b.name in src.data.bones]
    src_rest = {n: (src.matrix_world @ src.data.bones[n].matrix_local).to_3x3().normalized() for n in names}
    tgt_rest = {n: tgt.data.bones[n].matrix_local for n in names}  # 아마추어 공간
    tgt_rot = tgt.matrix_world.to_3x3().normalized()
    if tgt.animation_data:
        tgt.animation_data_clear()
    for pb in tgt.pose.bones:
        pb.rotation_mode = "QUATERNION"
    scene = bpy.context.scene
    for f in frames:
        scene.frame_set(f + src_offset)
        pose = {}
        for n in names:
            b = tgt.data.bones[n]
            ws = (src.matrix_world @ src.pose.bones[n].matrix).to_3x3().normalized()
            delta = ws @ src_rest[n].inverted()                             # 월드 회전 변화
            rot = tgt_rot.inverted() @ delta @ tgt_rot @ tgt_rest[n].to_3x3()  # 대상 아마추어 공간 회전
            if b.parent and b.parent.name in pose:
                rel = b.parent.matrix_local.inverted() @ b.matrix_local
                head = (pose[b.parent.name] @ rel).translation
                parent_pose = pose[b.parent.name]
            else:  # 루트: 제자리
                rel = b.matrix_local
                head = b.matrix_local.translation
                parent_pose = Matrix.Identity(4)
            m = Matrix.LocRotScale(head, rot.to_quaternion(), Vector((1, 1, 1)))
            pose[n] = m
            basis = rel.inverted() @ parent_pose.inverted() @ m
            pb = tgt.pose.bones[n]
            pb.rotation_quaternion = basis.to_quaternion()
            pb.location = basis.translation
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if not b.parent:
                pb.keyframe_insert("location", frame=f)


def joint_positions(arm, frame):
    bpy.context.scene.frame_set(frame)
    return {pb.name: arm.matrix_world @ pb.head for pb in arm.pose.bones}


def material(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.65
    return m


def setup_scene(objs, res):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.055, 0.065, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    scene.world = world
    # 모든 메시의 전체 프레임 범위 대신 첫 프레임 바닥 높이 기준
    zmin = min((o.matrix_world @ Vector(c)).z for o in objs for c in o.bound_box)
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, zmin - 0.005))
    floor = bpy.context.object
    floor.data.materials.append(material("floor", (0.32, 0.34, 0.37)))
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(10), math.radians(30)))
    bpy.context.object.data.energy = 3.5
    bpy.ops.object.camera_add(location=(1.6, -6.8, 2.1))
    cam = bpy.context.object
    cam.data.lens = 40
    target = bpy.data.objects.new("cam_target", None)
    scene.collection.objects.link(target)
    target.location = (0, 0, zmin + 0.35)
    c = cam.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = cam


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="원본 에셋 경로(확장자 없이): .glb와 .bvh를 함께 쓴다")
    ap.add_argument("--body", required=True, help="모션을 입힐 다른 체형 GLB")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=0, help="렌더할 프레임 수 (0이면 전체)")
    ap.add_argument("--res", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--no_render", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    src_glb, src_mesh = import_glb(args.src + ".glb")
    src_bvh = import_bvh(args.src + ".bvh")
    act = src_glb.animation_data.action
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
    bvh0 = int(src_bvh.animation_data.action.frame_range[0])
    offset = bvh0 - f0  # BVH 임포터는 1프레임부터, GLB는 0프레임부터
    n = (f1 - f0 + 1) if args.frames <= 0 else min(args.frames, f1 - f0 + 1)
    frames = range(f0, f0 + n)
    print(f"[demo] GLB frames {f0}-{f1}, BVH starts {bvh0}, using {n} frames")

    if args.check:
        chk, chk_mesh = import_glb(args.src + ".glb")
        chk_mesh.hide_render = True
        retarget(src_bvh, chk, frames, offset)
        err, motion = 0.0, 0.0
        ref = joint_positions(src_glb, f0)
        for f in list(frames)[:: max(1, n // 20)]:
            a, b = joint_positions(src_glb, f), joint_positions(chk, f)
            err = max(err, max((a[k] - b[k]).length for k in a))
            motion = max(motion, max((a[k] - ref[k]).length for k in a))
        print(f"[demo] check: BVH 리타겟 vs GLB 원본 애니메이션, 최대 관절 위치 차이 {err * 1000:.2f} mm "
              f"(같은 구간 관절 이동 최대 {motion * 1000:.0f} mm)")
        bpy.data.objects.remove(chk_mesh)
        bpy.data.objects.remove(chk)

    body, body_mesh = import_glb(args.body)
    retarget(src_bvh, body, frames, offset)
    src_glb.location.x = -1.1
    body.location.x = 1.1
    src_mesh.data.materials.clear()
    src_mesh.data.materials.append(material("source", (0.79, 0.6, 0.42)))
    body_mesh.data.materials.clear()
    body_mesh.data.materials.append(material("retarget", (0.55, 0.65, 0.8)))

    bpy.context.scene.frame_start, bpy.context.scene.frame_end = f0, f0 + n - 1
    bpy.context.scene.frame_set(f0)
    setup_scene([src_mesh, body_mesh], args.res)
    bpy.ops.wm.save_as_mainfile(filepath=str((out / "retarget_demo.blend").resolve()))
    print("[demo] saved", out / "retarget_demo.blend")
    if not args.no_render:
        bpy.context.scene.render.filepath = str((out / "frames" / "f_").resolve())
        bpy.ops.render.render(animation=True)
        print("[demo] rendered", n, "frames →", out / "frames")


if __name__ == "__main__":
    main()
