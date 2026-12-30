"""ours.py <scene> <seeds.npz> <out.jpg> <photo,...>   what shore_views.py counts as the rocks (as is), open (blue) and other (dark red)"""
import sys; sys.path.insert(0,'tools'); import cv2, numpy as np, shore_views; from shore_lib import Shore
s,f,out,ph=sys.argv[1:]; E=Shore(s); P=np.ascontiguousarray(np.load(f)['p'].astype(np.float64)); T=[]
for i in map(int,ph.split(',')):
    o=shore_views.ours(E,i,P,E.depths([i])[i]); im=E.photo(i); im[o==2]=(im[o==2]*.35+np.array([255,160,0])*.65).astype(np.uint8); im[o==0]=(im[o==0]*.35+np.array([20,0,110])*.65).astype(np.uint8); T.append(cv2.resize(im,(960,714),interpolation=cv2.INTER_AREA))
n=len(T); cv2.imwrite(out,np.vstack([np.hstack(T[k:k+2]) for k in range(0,n-n%2,2)]),[1,88])
