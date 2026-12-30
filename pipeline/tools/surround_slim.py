"""Surroundings from the photos: a finished scene's measurements packed, to save disk. np.load reads them as before.

usage: python tools/surround_slim.py <dir> [--drop]
Re-saves every .npz in <dir> compressed (a tenth to a half of the size). --drop also deletes what only the steps before
`grain` read: the photos' measured depths (stereo_full), their points and the model's depths. After that, a run of
surround_all.sh for this scene has to start at stereo.
"""
import os, shutil, sys, zipfile
import numpy as np


def save(path, **arrays):
    """np.savez, packed fast."""
    part = path + ".part"          # (its own name only once it is whole: a run that was stopped used to leave half a file, and the tools ask only whether it is there)
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, m in arrays.items():
            with z.open(k + ".npy", "w", force_zip64=True) as f: np.lib.format.write_array(f, np.asanyarray(m))
    os.replace(part, path)


def shorter(d, bits=13):
    """Depths to one part in 8000 (12 cm at a kilometre), which packs to little more than half: the measuring is not better than that."""
    m, e = np.frexp(d); return np.ldexp(np.round(m * 2 ** bits) / 2 ** bits, e).astype(np.float32)


if __name__ == "__main__":
    d = sys.argv[1]; size = lambda: sum(os.path.getsize(os.path.join(p, f)) for p, _, fs in os.walk(d) for f in fs) / 1e6; was = size(); assert os.path.exists(os.path.join(d, "cameras.npz")), f"{d} is no scene's folder"
    if "--drop" in sys.argv:
        shutil.rmtree(os.path.join(d, "stereo_full"), ignore_errors=True)
        for f in ("points.npz", "model_depth.npz"):
            if os.path.exists(os.path.join(d, f)): os.remove(os.path.join(d, f))
    deep = os.path.join(d, "stereo_full"); files = sorted(os.listdir(d)) + ([os.path.join("stereo_full", f) for f in sorted(os.listdir(deep))] if os.path.isdir(deep) else [])
    for f in files:
        p = os.path.join(d, f)
        if not f.endswith(".npz") or os.path.getsize(p) < 2e6: continue
        with zipfile.ZipFile(p) as z:
            if all(i.compress_type != zipfile.ZIP_STORED for i in z.infolist()): continue
        t = os.stat(p); q = dict(np.load(p, allow_pickle=True)); save(p + ".new", **q)
        with np.load(p + ".new", allow_pickle=True) as n: assert set(n.files) == set(q) and all(np.array_equal(n[k], q[k], equal_nan=q[k].dtype.kind == "f") for k in q), p
        os.replace(p + ".new", p); os.utime(p, (t.st_atime, t.st_mtime))          # (surround_stacks.py goes by the times)
    print(f"{d}: {was:.0f} MB -> {size():.0f} MB")
