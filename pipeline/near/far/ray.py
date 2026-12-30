"""ray.py "<e,n,u>e,n,u" x y [W H]   where on the ground a pixel of a page picture (1600 x 900) lies, for heights from -6 to 2 m"""
import sys, numpy as np
s, x, y = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); W, H = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (1600, 900)
E, T = [np.array([float(v) for v in p.split(',')]) for p in s.strip().split('>')]
f = T - E; f /= np.linalg.norm(f); r = np.cross(f, [0,0,1]); r /= np.linalg.norm(r); u = np.cross(r, f); k = H/2/np.tan(np.radians(25))
d = f*k + r*(x-W/2) - u*(y-H/2)
for z in (-6,-4,-2,0,2): t = (z-E[2])/d[2]; print(z, np.round(E+d*t, 1))
