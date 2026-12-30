"""aims.py <scene> <first> <last>   what the middle of each photo looks at: camera, place, distance (from stereo_full)"""
import sys; sys.path.insert(0,'tools'); import numpy as np
from shore_lib import Shore
s,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); E=Shore(s)
for i in range(a,b+1):
    c=E.C[i]; t=f'{i:3d} {E.names[i][4:8]} camera e {c[0]:6.1f} n {c[1]:6.1f} u {c[2]:5.1f}'
    if i in E.have:
        d=np.load(f'{E.D}/stereo_full/{E.names[i]}.npz')['depth']; h,w=d.shape; q=d[h//2-40:h//2+40,w//2-40:w//2+40]; q=q[q>0]
        if len(q): z=np.median(q); p=E.R[i][2]*z+c; t+=f' -> e {p[0]:6.1f} n {p[1]:6.1f} u {p[2]:5.1f}, {z:.1f} m'
    print(t)
