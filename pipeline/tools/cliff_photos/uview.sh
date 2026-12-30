# uview.sh <land version> <splat version> <out name>: the view in question and a zoom on the cliff
T=tools/cliff_photos; W=near/pirca2-05/cliff/work; O=near/pirca2-05/cliff/look; mkdir -p ~/datasets/pircas-work/$O; cd ~/datasets/pircas-work
VER=$1 SPLAT=$2 COLS=1 SCALE=1 SIZE=1901x945 QUERY='blur=plain&lod=6000000' bash tools/lookp.sh pirca2-05 $O/user_$3.png " -22.02,-1.0,4.53>-13.99,4.64,2.61" >/dev/null 2>&1
VER=$1 SPLAT=$2 COLS=1 SCALE=1 SIZE=3200x1800 QUERY='blur=plain&lod=6000000' bash tools/lookp.sh pirca2-05 $O/gz_$3.png " -22.02,-1.0,4.53>-17.02,7.66,5.03" >/dev/null 2>&1
tools/uvp.sh - <<P
import cv2
p=cv2.imread('$O/gz_$3.png'); H,W=p.shape[:2]; c=p[H//2-330:H//2+300,W//2-760:W//2+420]; cv2.imwrite('$O/gz_$3.jpg',cv2.resize(c,None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC),[1,92]); print(p.shape)
P
