"""sheet.py <scene> <out.jpg>   every photo small, with its number, the camera's place (metres from the centre, height) and where it looks"""
import sys, os; sys.path.insert(0,'tools'); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
s,out=sys.argv[1:3]; c=np.load(f'env2/{s}/cameras.npz',allow_pickle=True); R,C=c['R'].astype(float),c['C'].astype(float); P=str(c['photos'])
def one(i):
    im=cv2.imread(os.path.join(P,str(c['names'][i])),cv2.IMREAD_REDUCED_COLOR_8); h=150; im=cv2.resize(im,(200,h),interpolation=cv2.INTER_AREA); b=np.degrees(np.arctan2(R[i][2][0],R[i][2][1]))%360; t=f"{i} r{np.hypot(*C[i][:2]):.0f} u{C[i][2]:.0f} b{b:.0f} p{np.degrees(np.arcsin(R[i][2][2])):.0f}"
    cv2.putText(im,t,(3,12),0,.4,(0,0,0),3); cv2.putText(im,t,(3,12),0,.4,(255,255,255),1); return im
with ThreadPoolExecutor(8) as ex: T=list(ex.map(one,range(len(C))))
n=10; T+=[np.zeros_like(T[0])]*(-len(T)%n); cv2.imwrite(out,np.vstack([np.hstack(T[k:k+n]) for k in range(0,len(T),n)]),[1,85]); print(len(C), str(c['F']), c['size'][0])
