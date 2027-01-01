"""The near hillside as a stock of ground: its splats with their height over its own smooth ground, how rocky each spot is, where there is enough of it -> hsrc.npz"""
import sys; sys.path[:0]=['tools']; import numpy as np, cv2, visitor as V
from scipy.ndimage import gaussian_filter, distance_transform_edt, label
S=__import__('os').environ.get('FAR_COAST','near/pirca2-11/far_coast')+'/'; E0,E1,N0,N1=-80.,90.,-95.,0.; PX=.5
# the hillside above the cliff, in the sun (read off plan_src.jpg)
ZONE=np.array([[-68,-16],[-60,-15],[-46,-16],[-36,-18],[-27,-22],[-20,-14],[-12,-13],[0,-10],[12,-8],[30,-7],[34,-14],[38,-12],[62,-13],[76,-16],[78,-21],[60,-32],[34,-38],[28,-50],[32,-66],[28,-92],[10,-92],[8,-74],[-20,-74],[-35,-68],[-34,-52],[-46,-52],[-62,-42],[-72,-36]],float)
def grid(): w,h=int((E1-E0)/PX),int((N1-N0)/PX); return w,h
if __name__=='__main__':
    m=V.load('pirca2-11-c3','env2/app/pirca2-11_land_v7.splat'); p=m['enu']; w,h=grid(); ix=((p[:,0]-E0)/PX).astype(int); iy=((N1-p[:,1])/PX).astype(int); poly=np.zeros((h,w),np.uint8); cv2.fillPoly(poly,[np.round(np.stack([(ZONE[:,0]-E0)/PX,(N1-ZONE[:,1])/PX],1)).astype(np.int32)],1)
    k=(ix>=0)&(ix<w)&(iy>=0)&(iy<h); k[k]=poly[iy[k],ix[k]]>0; k&=(m['opacity']>.05)&(m['sig'].max(1)<2.5); idx=np.flatnonzero(k); print('splats in the zone',len(idx),'area',poly.sum()*PX*PX,'m2')
    # low surface: the tenth part of what lies in each square metre, then a cloth drawn tight under it
    q=p[idx]; good=m['opacity'][idx]>.4; gx,gy=(q[:,0]-E0).astype(int),(N1-q[:,1]).astype(int); W1,H1=int(E1-E0),int(N1-N0); cell=gy*W1+gx; o=np.lexsort((q[:,2],cell)); o=o[good[o]]; cs=cell[o]; st=np.flatnonzero(np.r_[True,np.diff(cs)>0]); cnt=np.diff(np.r_[st,len(cs)]); low=np.full(H1*W1,np.nan); low[cs[st]]=q[o[st+np.minimum((cnt*.15).astype(int),cnt-1)],2]; low[cs[st][cnt<6]]=np.nan; low=low.reshape(H1,W1)
    bad=~np.isfinite(low); _,(a,b_)=distance_transform_edt(bad,return_indices=True); g0=low[a,b_]; s=gaussian_filter(g0,5)
    for i in range(80): s=gaussian_filter(np.minimum(g0,s+.25),3.5)
    G=s-.05; yy,xx=(N1-q[:,1])-.5,(q[:,0]-E0)-.5; base=cv2.remap(G.astype(np.float32),xx.astype(np.float32).reshape(-1,1)[:30000],yy.astype(np.float32).reshape(-1,1)[:30000],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]
    base=np.concatenate([cv2.remap(G.astype(np.float32),xx[i:i+30000].astype(np.float32).reshape(-1,1),yy[i:i+30000].astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for i in range(0,len(q),30000)]); up=q[:,2]-base; print('over the ground, 1/10/50/90/99 %:',np.percentile(up,(1,10,50,90,99)).round(2))
    sl=np.hypot(*np.gradient(G)); print('slope of its ground 10/50/90 %:',np.percentile(np.degrees(np.arctan(sl[poly[::2,::2][:H1,:W1]>0])),(10,50,90)).round(1))
    np.savez(S+'hsrc.npz',idx=idx,up=up.astype(np.float32),G=G.astype(np.float32),low=low.astype(np.float32),poly=poly)
    c=np.zeros(H1*W1); np.add.at(c,cell,1); c=c.reshape(H1,W1); ok=poly[::2,::2][:H1,:W1]>0
    def pic(z,lo,hi,t): u=cv2.applyColorMap((np.clip((np.nan_to_num(z,nan=lo)-lo)/(hi-lo),0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO); u[~ok]=0; u=cv2.resize(u,None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST); cv2.putText(u,f'{t} {lo}..{hi}',(5,18),0,.6,(255,255,255),1); return u
    cv2.imwrite(S+'hsrc.jpg',np.vstack([np.hstack([pic(G,8,45,'ground'),pic(low-G,-1,4,'low surface over it')]),np.hstack([pic(c,0,200,'splats a square metre'),pic(np.degrees(np.arctan(sl)),0,45,'slope')])]),[1,88])
