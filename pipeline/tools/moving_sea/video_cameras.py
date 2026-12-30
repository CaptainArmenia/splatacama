"""video_cameras.py <video> <folder> [--only-plane]          where each frame of a drone's video was taken from, and the plane of the beach, in metres

The foam and the waves of the moving sea were measured on that plane (video_waves.py, foam_tile.py): in a video from the air a wave comes closer, turns and shrinks, laid flat it only does what waves do. <folder>/video.json says what to take, in seconds of the video:
  parts      stretches of it: a letter, the first second, how many seconds, how many frames a second
  straight   from, to: the drone flies level and evenly. Its telemetry gives the speed there, and that the scale
  along      from, to: the way it flies there is the plane's x
  beach      from, to: the sand lies in the middle of the picture. Its points make the plane; the water moves and has none
  stills     seconds to keep in full size, for the foam
  waves      which way the waves run, in degrees from x
Then ffmpeg takes out frames 1600 pixels wide (fr/), the stills (full/) and the telemetry (tele.srt); COLMAP finds the cameras (one lens, each frame matched with the 12 after it, all solved at once: 115 frames in a few minutes); and the scale and the plane go to solved.npz and plane.npz.
flat.jpg: some frames laid flat. From one to the next the beach must lie still, while the waves move. --only-plane: the first two steps are done.
"""
import argparse, json, os, re, subprocess
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from video_lib import Video

ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("folder"); ap.add_argument("--only-plane", action="store_true"); a = ap.parse_args(); d = os.path.abspath(a.folder); S = json.load(open(d + "/video.json")); run = lambda *c: subprocess.run([str(q) for q in c], check=True, stdout=subprocess.DEVNULL)
if not a.only_plane:
    os.makedirs(d + "/fr", exist_ok=True); os.makedirs(d + "/full", exist_ok=True); cut = ["ffmpeg", "-v", "error", "-y"]; run(*cut, "-i", a.video, "-map", "0:s:0", "-f", "srt", d + "/tele.srt")
    for name, first, seconds, a_second in S["parts"]: run(*cut, "-ss", first, "-t", seconds, "-i", a.video, "-vf", f"fps={a_second},scale=1600:-1", "-q:v", 2, f"{d}/fr/{name}_%03d.jpg")
    for t in S["stills"]: run(*cut, "-ss", t, "-i", a.video, "-frames:v", 1, "-q:v", 2, f"{d}/full/f_{t}.jpg")
    db = d + "/db.db"; os.path.exists(db) and os.remove(db); os.makedirs(d + "/sp", exist_ok=True); run("colmap", "feature_extractor", "--database_path", db, "--image_path", d + "/fr", "--ImageReader.single_camera", 1, "--ImageReader.camera_model", "OPENCV", "--SiftExtraction.max_num_features", 5000, "--FeatureExtraction.max_image_size", 1600)
    run("colmap", "sequential_matcher", "--database_path", db, "--SequentialPairing.overlap", 12); run("colmap", "global_mapper", "--database_path", db, "--image_path", d + "/fr", "--output_path", d + "/sp"); run("colmap", "model_converter", "--input_path", d + "/sp/0", "--output_path", d + "/sp/0", "--output_type", "TXT")

text = lambda name: [l for l in open(f"{d}/sp/0/{name}.txt") if not l.startswith("#")]; parts = {name: (first, a_second) for name, first, _, a_second in S["parts"]}; cams = {}
for l in text("images")[::2]:
    q = l.split(); w, x, y, z = map(float, q[1:5]); t = np.array(list(map(float, q[5:8]))); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]); cams[q[9]] = R, -R.T @ t
second = lambda n: parts[n[0]][0] + (int(n[2:5]) - 1) / parts[n[0]][1]; names = sorted(cams, key=second); T = np.array([second(n) for n in names]); C = np.array([cams[n][1] for n in names]); pace = np.linalg.norm(np.diff(C, axis=0), axis=1) / np.diff(T)
said = np.array([float(q) for q in re.findall(r"H\.S ([\d.]+)m/s", open(d + "/tele.srt").read())]); said = np.interp(T[:-1], np.arange(len(said)) + .5, said); m = (T[:-1] > S["straight"][0]) & (T[:-1] < S["straight"][1]); scale = np.median(said[m] / pace[m]); spread = np.percentile(said[m] / pace[m] / scale, [10, 90])
P = np.array([[float(v) for v in l.split()[1:4]] for l in text("points3D")]); lens = np.round([float(v) for v in text("cameras")[0].split()[4:8]], 2); np.savez(d + "/solved.npz", names=names, T=T, C=C, R=np.array([cams[n][0] for n in names]), scale=scale, P=P, lens=lens); print(f"{len(names)} frames placed; the scale from the drone's speed, from frame to frame between {spread[0]:.2f} and {spread[1]:.2f} of it")

v = Video(d); wide, high = 2 * lens[2:]; sand = np.zeros(len(v.points), bool)
for k in np.where((T > S["beach"][0]) & (T < S["beach"][1]))[0][::3]:
    A = (v.points - v.C[k]) @ v.R[k].T; ok = A[:, 2] > 1; z = np.maximum(A[:, 2], .1); x = np.where(ok, lens[0] * A[:, 0] / z + lens[2], -1); y = np.where(ok, lens[1] * A[:, 1] / z + lens[3], -1); sand |= ok & (x > wide / 8) & (x < wide * 15 / 16) & (y > high * 11 / 30) & (y < high) & (A[:, 2] < 150)
Q = v.points[sand]; rng = np.random.default_rng(0); best = 0, None          # the plane most of them lie within 35 cm of
for _ in range(3000):
    q = Q[rng.choice(len(Q), 3, replace=False)]; n = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(n)
    if l >= 1: on = np.abs((Q - q[0]) @ (n / l)) < .35; best = max(best, (on.sum(), on), key=lambda b: b[0])
on = best[1]; c0 = Q[on].mean(0); n = np.linalg.svd(Q[on] - c0, full_matrices=False)[2][2]; n *= np.sign((v.C.mean(0) - c0) @ n); w = v.C[(T > S["along"][0]) & (T < S["along"][1])]; x = w[-1] - w[0]; x -= n * (x @ n); x /= np.linalg.norm(x); np.savez(d + "/plane.npz", c0=c0, n=n, x=x, y=np.cross(n, x))
print(f"{100 * on.mean():.0f} % of the beach's {len(Q)} points lie on its plane; the drone was {((v.C - c0) @ n).min():.0f} to {((v.C - c0) @ n).max():.0f} m over it"); v = Video(d); X, Y = np.meshgrid(np.arange(-150, 130, .4) + .2, np.arange(160, -60, -.4) - .2); ks = [v.nearest(t) for t in (38, 40, 42, 44, 46, 48, 50, 52, 54, 75, 77, 79)]
with ThreadPoolExecutor(6) as ex: ims = list(ex.map(lambda k: v.flat(k, X, Y), ks))
for im, k in zip(ims, ks): cv2.putText(im, f"{T[k]:.1f} s", (8, 26), 0, .8, (0, 255, 255), 2)
cv2.imwrite(d + "/flat.jpg", np.concatenate([np.concatenate(ims[i:i + 4], 1) for i in (0, 4, 8)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
