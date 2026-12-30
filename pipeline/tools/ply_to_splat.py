"""Convert a trained 3D Gaussian splat .ply (Brush / 3DGS layout) into the antimatter15 .splat format
used by Splatacama, moving it into the viewer's frame on the way.

The input .ply is assumed to be in a metric East-North-Up frame (COLMAP model_aligner --alignment_type enu).
The viewer frame (see GSplatViewer.tsx) is: y points down (cameraUp [0, -1, 0]), ground plane is x-z,
the subject sits at the origin, and the scene is multiplied by 10 at load time.

.splat record, 32 bytes per splat:
  float32 x, y, z | float32 scale_x, scale_y, scale_z (linear) | uint8 r, g, b, a | uint8 quat w, x, y, z
"""
import argparse
import json

import numpy as np
from plyfile import PlyData

SH_C0 = 0.28209479177387814


def quat_mul(a, b):
    """Hamilton product, arrays of (w, x, y, z)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def rotmat_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("out")
    ap.add_argument("--center", type=float, nargs=3, required=True, help="subject center in ENU meters")
    ap.add_argument("--diameter", type=float, required=True, help="subject diameter in meters")
    ap.add_argument("--target-diameter", type=float, default=0.8,
                    help="subject diameter in .splat units (the viewer multiplies by 10)")
    ap.add_argument("--crop-radius", type=float, default=25.0, help="keep splats within this many meters (horizontal)")
    ap.add_argument("--crop-height", type=float, default=15.0, help="keep splats within this many meters above/below center")
    ap.add_argument("--heading", type=float, default=0.0, help="extra rotation about the vertical axis, degrees")
    ap.add_argument("--min-alpha", type=float, default=0.02)
    ap.add_argument("--max-size", type=float, default=None,
                    help="drop splats whose longest axis exceeds this many meters (removes streaks in poorly seen areas)")
    ap.add_argument("--max-splats", type=int, default=1_500_000)
    args = ap.parse_args()

    v = PlyData.read(args.ply)["vertex"].data
    pos = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float64)
    log_scale = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], -1).astype(np.float64)
    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], -1).astype(np.float64)  # w, x, y, z
    dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], -1).astype(np.float64)
    alpha = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))

    rel = pos - np.array(args.center)
    keep = (np.hypot(rel[:, 0], rel[:, 1]) < args.crop_radius) & (np.abs(rel[:, 2]) < args.crop_height) & (alpha > args.min_alpha)
    if args.max_size is not None:
        keep &= np.exp(log_scale).max(1) < args.max_size
    rel, log_scale, rot, dc, alpha = rel[keep], log_scale[keep], rot[keep], dc[keep], alpha[keep]

    # ENU (east, north, up) -> viewer (x = east, y = -up, z = north), then optional turn about the up axis.
    enu_to_view = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    h = np.radians(args.heading)
    turn = np.array([[np.cos(h), 0, np.sin(h)], [0, 1, 0], [-np.sin(h), 0, np.cos(h)]])
    R = turn @ enu_to_view
    k = args.target_diameter / args.diameter

    out_pos = (rel @ R.T) * k
    out_scale = np.exp(log_scale) * k
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    out_rot = quat_mul(np.broadcast_to(rotmat_to_quat(R), rot.shape), rot)
    out_rot /= np.linalg.norm(out_rot, axis=1, keepdims=True)

    rgb = np.clip(0.5 + SH_C0 * dc, 0, 1)

    # Same importance order as antimatter15's converter: big, opaque splats first.
    importance = -np.exp(log_scale.sum(1)) * alpha
    order = np.argsort(importance)[: args.max_splats]

    n = len(order)
    buf = np.zeros(n, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    buf["pos"] = out_pos[order]
    buf["scale"] = out_scale[order]
    buf["rgba"][:, :3] = (rgb[order] * 255).round()
    buf["rgba"][:, 3] = (alpha[order] * 255).round()
    buf["rot"] = np.clip(out_rot[order] * 128 + 128, 0, 255).astype(np.uint8)
    buf.tofile(args.out)

    print(json.dumps({"input_splats": int(len(v)), "kept_after_crop": int(keep.sum()), "written": n,
                      "bytes": n * 32, "meters_to_units": k}))


if __name__ == "__main__":
    main()
