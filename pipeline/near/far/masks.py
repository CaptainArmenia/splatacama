import sys, os; sys.path.insert(0,'tools'); import cv2, numpy as np
s,out,*ids=sys.argv[1:]; D=f'env2/{s}'; c=np.load(f'{D}/cameras.npz',allow_pickle=True); R,C=c['R'].astype(float),c['C'].astype(float); F,W,H=float(c['F']),int(c['W']),int(c['H']); O=np.load(f'{D}/open.npz')['open']; S=np.load(f'{D}/surface.npz'); sea=float(S['sea']); lean=S['lean']; print('sea',sea,'lean',lean,'codes',np.unique(O[::9]), 'W,H,F',W,H,F)
T=[]
for i in map(int,ids):
    n=str(c['names'][i]); im=cv2.imread(os.path.join(str(c['photos']),n)); fx,fy,ox,oy,k1,k2,p1,p2=c['orig'][i]; X,Y=np.meshgrid((np.arange(W)+.5-W/2)/F,(np.arange(H)+.5-H/2)/F); r2=X*X+Y*Y; rad=1+k1*r2+k2*r2*r2; u=fx*(X*rad+2*p1*X*Y+p2*(r2+2*X*X))+ox; v=fy*(Y*rad+p1*(r2+2*Y*Y)+2*p2*X*Y)+oy; im=cv2.remap(cv2.GaussianBlur(im,(0,0),.8),(u-.5).astype(np.float32),(v-.5).astype(np.float32),cv2.INTER_LINEAR)
    d=np.load(f'{D}/stereo_full/{n}.npz')['depth']; ray=np.stack([X,Y,np.ones_like(X)],-1)@R[i]; ts=np.where(ray[...,2]<-1e-4,(sea-C[i][2])/np.minimum(ray[...,2],-1e-4),1e5); hgt=np.where(d>0,C[i][2]+ray[...,2]*d-sea,np.nan)
    o=cv2.resize(O[i],(W,H),interpolation=cv2.INTER_NEAREST); a=im.copy(); col={1:(255,0,255),2:(255,160,0),3:(0,255,255)}
    for k,cc in col.items(): m=o==k; a[m]=(a[m]*.4+np.array(cc)*.6).astype(np.uint8)
    h=np.clip((np.nan_to_num(hgt,nan=-9)+2)/12,0,1); q=cv2.applyColorMap((h*255).astype(np.uint8),cv2.COLORMAP_TURBO); q[np.isnan(hgt)]=0; q[(np.abs(hgt)<.5)]=(255,255,255)
    T.append(np.hstack([im,a,q])[:int(H*.62)])
f=np.vstack(T); k=2700/f.shape[1]; cv2.imwrite(out,cv2.resize(f,None,fx=k,fy=k,interpolation=cv2.INTER_AREA),[1,88])
