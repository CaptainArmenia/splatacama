"""Where the satellite shows dark ground on the hills behind (rocks, bushes) and how dark, and where the near slope of the scene is as dark: both as shares of the sand's brightness"""
from hsurf import *
q=np.load('env2/pirca2-11-c3/sat2.npz'); C=q['rgb'].astype(np.float32); half=float(q['half']); st=float(q['step']); lum=C@np.array([.25,.5,.25],np.float32); del C
from scipy.ndimage import gaussian_filter, percentile_filter, maximum_filter
def sat_maps():          # metres east, north -> darkness (stops under the sand around) on a 1 m grid of +-450 m
    c=int(half/st); w=450; L=np.log2(np.maximum(lum[c-w:c+w,c-w:c+w],1)); g=gaussian_filter(L,1.2); sm=cv2.resize(g,None,fx=.2,fy=.2,interpolation=cv2.INTER_AREA); sand=percentile_filter(sm,75,size=13); sand=cv2.resize(gaussian_filter(sand,3),(2*w,2*w),interpolation=cv2.INTER_LINEAR); return L,sand,sand-g,w
def pick(F,w,e,n): return cv2.remap(F.astype(np.float32),(np.asarray(e,np.float32)+w-.5).reshape(1,-1),(w-np.asarray(n,np.float32)-.5).reshape(1,-1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(np.shape(e))
if __name__=='__main__':
    L,sand,dark,w=sat_maps(); land=at(*np.meshgrid(np.arange(-w,w)+.5,w-np.arange(2*w)-.5),Ww)<.5; z=np.clip(dark/1.2,0,1); z[~land]=0; v=(z*255).astype(np.uint8); v=cv2.cvtColor(v,cv2.COLOR_GRAY2BGR)
    for r in (100,200,300): cv2.circle(v,(w,w),r,(0,255,255),1)
    for b in range(0,360,30): t=np.radians(b); cv2.line(v,(w,w),(int(w+450*np.sin(t)),int(w-450*np.cos(t))),(0,120,255),1)
    cv2.imwrite(S+'hdark.jpg',cv2.resize(v[300:],None,fx=1.8,fy=1.8,interpolation=cv2.INTER_CUBIC),[1,90]); print('dark 50/75/90/97 %',np.percentile(dark[land],(50,75,90,97)).round(2)); np.savez(S+'hdark.npz',dark=dark,sand=sand,L=L,w=w)
