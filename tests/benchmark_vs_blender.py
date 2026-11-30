import csv
import os
import site
import sys
import time
import bpy
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
USER_SITE = site.getusersitepackages()
if os.path.isdir(USER_SITE) and USER_SITE not in sys.path:
    sys.path.insert(0, USER_SITE)

from core.smoothing import smooth_pin_locked_curve


def get_fcurves(obj):
    """Handles both Blender 5.0 channelbags and Blender 4.2 action.fcurves."""
    ad = obj.animation_data
    if not ad or not ad.action:
        return []
    action = ad.action
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    from bpy_extras import anim_utils
    bag = anim_utils.action_get_channelbag_for_slot(action, ad.action_slot)
    return list(bag.fcurves) if bag else []


def read_curve(fc):
    n = len(fc.keyframe_points)
    co = np.empty(n * 2, dtype=np.float64)
    fc.keyframe_points.foreach_get("co", co)
    pinned = np.array(
        [kp.type == "EXTREME" for kp in fc.keyframe_points], dtype=bool
    )
    return co[0::2].copy(), co[1::2].copy(), pinned


def write_curve(fc, frames, values):
    co = np.empty(len(frames) * 2, dtype=np.float64)
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.update()


def rms_jerk(values):
    if len(values) < 4:
        return 0.0
    return float(np.sqrt(np.mean(np.diff(values, n=3) ** 2)))


def run_graph_op(op_fn):
    window = bpy.context.window_manager.windows[0]
    area = window.screen.areas[0]
    old_type = area.type
    area.type = "GRAPH_EDITOR"
    region = next(r for r in area.regions if r.type == "WINDOW")
    try:
        with bpy.context.temp_override(window=window, area=area, region=region):
            op_fn()
    finally:
        area.type = old_type


def benchmark_method(label, fcurves, original_snapshot, apply_fn, repeats=5):
    elapsed_times = []
    shake_drops_by_run, loc_drifts, rot_drifts = [], [], []

    for _ in range(repeats):
        for fc, (frames, vals, _) in zip(fcurves, original_snapshot):
            write_curve(fc, frames, vals)
            fc.select = True
            for kp in fc.keyframe_points:
                kp.select_control_point = True
                kp.select_left_handle = True
                kp.select_right_handle = True

        t0 = time.perf_counter()
        apply_fn()
        elapsed_times.append((time.perf_counter() - t0) * 1000.0)

        shake_drops, loc_drift_m, rot_drift_rad = [], [], []
        for fc, (frames, orig_vals, pinned) in zip(fcurves, original_snapshot):
            _, new_vals, _ = read_curve(fc)
            raw_j, new_j = rms_jerk(orig_vals), rms_jerk(new_vals)
            if raw_j > 1e-8:
                shake_drops.append(((raw_j - new_j) / raw_j) * 100.0)
            if pinned.any():
                drift = float(np.max(np.abs(new_vals[pinned] - orig_vals[pinned])))
                if "location" in fc.data_path:
                    loc_drift_m.append(drift)
                elif "rotation" in fc.data_path:
                    rot_drift_rad.append(drift)
        if shake_drops:
            shake_drops_by_run.append(float(np.mean(shake_drops)))
        loc_drifts.extend(loc_drift_m)
        rot_drifts.extend(rot_drift_rad)

    return {
        "Method": label,
        "Mean_Shake_Drop_Pct": round(
            float(np.mean(shake_drops_by_run)) if shake_drops_by_run else 0.0, 2
        ),
        "Max_Loc_Component_Drift_m": round(max(loc_drifts, default=0.0), 6),
        "Max_Rot_Component_Drift_rad": round(max(rot_drifts, default=0.0), 6),
        "Runtime_ms": round(float(np.median(elapsed_times)), 2),
        "Runs": repeats,
    }


def create_synthetic_rig(frame_count=120):
    from mathutils import Euler

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.armature_add()
    arm = bpy.context.object
    arm.name = "Animate4U_BenchmarkRig"
    bone = arm.pose.bones[0]
    bone.rotation_mode = "XYZ"
    rng = np.random.default_rng(42)

    for frame in range(1, frame_count + 1):
        t = frame / 8.0
        bone.location = (
            0.4 * np.sin(t) + rng.normal(0.0, 0.025),
            0.2 * np.cos(t * 0.7) + rng.normal(0.0, 0.025),
            0.1 * np.sin(t * 0.4) + rng.normal(0.0, 0.025),
        )
        rotation = Euler(
            (
                0.25 * np.sin(t * 0.8) + rng.normal(0.0, 0.02),
                0.2 * np.cos(t * 0.5) + rng.normal(0.0, 0.02),
                0.15 * np.sin(t * 0.3) + rng.normal(0.0, 0.02),
            )
        )
        bone.rotation_euler = rotation
        bone.keyframe_insert(data_path="location", frame=frame)
        bone.keyframe_insert(data_path="rotation_euler", frame=frame)

    pin_frames = {1, 30, 60, 90, frame_count}
    for fc in get_fcurves(arm):
        for kp in fc.keyframe_points:
            if round(kp.co.x) in pin_frames:
                kp.type = "EXTREME"
    return arm


def main():
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    source = "Loaded Blender project"
    if arm is None:
        arm = create_synthetic_rig()
        source = "Synthetic 120-frame armature"
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    for bone in arm.pose.bones:
        bone.select = True

    fcurves = [
        fc for fc in get_fcurves(arm)
        if not fc.lock and ("location" in fc.data_path or "rotation" in fc.data_path)
    ]
    snapshot = [read_curve(fc) for fc in fcurves]

    def run_animate4u():
        for fc, (frames, orig_vals, pinned) in zip(fcurves, snapshot):
            if len(frames) >= 3:
                cleaned = smooth_pin_locked_curve(
                    frames,
                    orig_vals,
                    np.flatnonzero(pinned).tolist(),
                    slider_alpha=1.0,
                )
                write_curve(fc, frames, cleaned)

    rows = [
        benchmark_method("Blender Legacy Smooth", fcurves, snapshot, lambda: run_graph_op(bpy.ops.graph.smooth)),
        benchmark_method(
            "Blender Gaussian Smooth",
            fcurves,
            snapshot,
            lambda: run_graph_op(lambda: bpy.ops.graph.gaussian_smooth(factor=1.0, sigma=2.0)),
        ),
        benchmark_method(
            "Animate4U (Savitzky-Golay + natural cubic)",
            fcurves,
            snapshot,
            lambda: run_graph_op(run_animate4u),
        ),
    ]
    for row in rows:
        row["Blender_Version"] = bpy.app.version_string
        row["Input"] = source

    out_dir = os.path.join(PROJECT_ROOT, "tests", "results")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(r)
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()