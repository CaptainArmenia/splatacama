# high.sh <version> [light]: live beside new, towards the repaired cliff, from higher places and from the sides
T=tools/cliff_photos; W=near/pirca2-05/cliff/work; O=near/pirca2-05/cliff/look; mkdir -p ~/datasets/pircas-work/$O; cd ~/datasets/pircas-work; N=$1; x=$2; V=(" -20.9,-8.7,24.0>-6.5,20.0,17.5" " -8.7,-20.9,21.1>2.0,11.0,14.5" " -22.6,0.0,12.4>-9.0,29.0,9.5" " -22.5,6.5,3.6>-8.0,38.0,3.6" " 1.5,-22.8,9.6>9.0,10.0,7.5" " -14.5,17.5,3.4>3.0,48.0,3.6")
export LIGHT=$x COLS=1 SCALE=1 SIZE=1600x900 QUERY=${Q:-blur=plain} WAIT=4; for v in v4 $N; do [ $v = v4 ] && [ -f $O/h_v4$x.png ] && continue; VER=$v SPLAT=$v bash tools/lookp.sh pirca2-05 $O/h_$v$x.png "${V[@]}" 2>&1 | tail -1 | cut -c1-100; done
tools/uvp.sh - <<P
import cv2, numpy as np
a,b=[cv2.imread('$O/h_'+n+'$x.png') for n in ('v4','$N')]; n=6; h=a.shape[0]//n; O=[]
for i in range(n): O.append(np.hstack([q[i*h:(i+1)*h][120:720,300:1300] for q in (a,b)]))
cv2.imwrite('$O/h1$x.jpg',np.vstack(O[:3]),[1,90]); cv2.imwrite('$O/h2$x.jpg',np.vstack(O[3:]),[1,90]); print(a.shape,b.shape)
P
