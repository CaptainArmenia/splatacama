"""from_inside.py <scene> <out.jpg> <a.splat> <b.splat> ...     eight views outward from inside the visitors' circle, splats alone on magenta: is what a check calls torn or thin really visible to anybody?
A visitor's camera never leaves its circle (visitor.limits: `around`), and on the page it looks at something near the middle. The comparison with the photos (near_better.py, worse.jpg) looks from where the drone was, from outside too, so it also lists the back sides of walls that no visitor can see:
the thinning takes most there, on purpose. At Las Pircas (29 Dec 2026) it showed a corral and a wall in rags, 17 to 24 m from the middle, and a scan said 3.7% of the ring outside the circle was badly off; from these eight places the thinned file could not be told from the whole one.
Whole file first, thinned one second. Two pictures: <out>_0.jpg (north round to south), <out>_1.jpg (south round to north). GROUND=<height of the ground near the middle> if it isn't about 0; Z=<pixels wide each>. Processor only, 30 seconds, about 4 GB for eight million splats."""
import math, os, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")); sys.path.insert(0, "tools"); import cv2, visitor
if len(sys.argv) < 4: sys.exit(__doc__)
s, out, files = sys.argv[1], os.path.splitext(sys.argv[2])[0], sys.argv[3:]; L = visitor.limits(s); g = float(os.environ.get("GROUND", "0")); far = min(L["target"] - .1, L["around"] - 1); near = max(far - 3, .5); V = []
for k in range(8): a = math.radians(22.5 + 45 * k); x, y = math.sin(a), math.cos(a); V.append(f" {near * x:.2f},{near * y:.2f},{g + 2.4:.2f}>{far * x:.2f},{far * y:.2f},{g + .9:.2f}@0.1,0.15,0.9,0.85")
subprocess.run([sys.executable, "near/far/cpu.py", s, out + "_all.jpg", *V, "--", *files], check=True, env={**os.environ, "Z": os.environ.get("Z", "900")}); I = cv2.imread(out + "_all.jpg"); h = I.shape[0] // 8
for q in range(2): cv2.imwrite(f"{out}_{q}.jpg", I[q * 4 * h:(q + 1) * 4 * h], [1, 86])
os.remove(out + "_all.jpg"); print(f"-> {out}_0.jpg, {out}_1.jpg: " + " | ".join(os.path.basename(f) for f in files))
