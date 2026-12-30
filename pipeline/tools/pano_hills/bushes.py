# the bushes the drone measured, each with all its splats, cut out of the scene: what stands on ground that no photo shows is made of these.   bushes.py <hill dir> <scene's whole file without the hill>   (after top.py). LOOK at bushes.jpg: a rock among them? Its number goes into NOT
import sys; sys.path.insert(0,sys.argv[1]); from top import *
S,src=sys.argv[1:3]; NOT=set(map(int,filter(None,(sys.argv[3] if len(sys.argv)>3 else '').split(',')))); t0=time.time(); z=np.load(S+'/top.npz'); im,a,h=z['im'].astype(np.float32),z['a']/255.,z['z'].astype(np.float32); H,W=a.shape; q=4; on=a>.6
# the ground: lowest height round about, on a grid of 12 cm, after the slope's broad shape is taken off
hs=np.where(on,h,np.nan); hq=np.nanmedian(hs[:H//q*q,:W//q*q].reshape(H//q,q,W//q,q).transpose(0,2,1,3).reshape(H//q,W//q,-1),-1); ok=np.isfinite(hq); i_=distance_transform_edt(~ok,return_distances=False,return_indices=True); hf=hq[i_[0],i_[1]]; base=gaussian_filter(hf,22); d=hf-base; low=gaussian_filter(minimum_filter(median_filter(d,3),size=9),4)+base; low=cv2.resize(low.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR); up=np.where(on,h-low,0)
lum=im.mean(-1); gr=(im[...,1]-(im[...,0]+im[...,2])/2)/np.maximum(lum,1); s_=lambda v,s:cv2.GaussianBlur(v.astype(np.float32),(0,0),s); G,Lu,U=s_(gr,1.2),s_(lum,1.2),s_(up,1.6)
# the sand right beside: the brighter part of what lies within a metre and a half
q8=8; lq=np.where(on,lum,np.nan)[:H//q8*q8,:W//q8*q8].reshape(H//q8,q8,W//q8,q8).transpose(0,2,1,3).reshape(H//q8,W//q8,-1); lq=np.nanmedian(lq,-1); lq=np.where(np.isfinite(lq),lq,0); from scipy.ndimage import percentile_filter; loc=cv2.resize(gaussian_filter(percentile_filter(lq,70,size=13),2).astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
xx=X0+(np.arange(W)+.5)*PX; yy=Y1-(np.arange(H)+.5)*PX; area_=((xx>-47)&(xx<-11.5)&(yy[:,None]>27.5)&(yy[:,None]<44.5))|((xx>-3)&(xx<19.5)&(yy[:,None]>13)&(yy[:,None]<41))|((xx>24)&(xx<54)&(yy[:,None]>-34)&(yy[:,None]<-6))
m=on&area_&(((G>.13)&(Lu<.93*loc))|(Lu<.66*loc)); m=binary_opening(m,np.ones((4,4))); m=binary_closing(m,np.ones((3,3))); lab,n=label(m); bx=find_objects(lab); X=lambda c:X0+(c+.5)*PX; Y=lambda r:Y1-(r+.5)*PX
print(f'ground and mask {time.time()-t0:.0f} s; {n} pieces')
g=visitor.load('pirca2-09-b',src); e=g['enu']; col=((e[:,0]-X0)/PX).astype(int); row=((Y1-e[:,1])/PX).astype(int); ins=(col>=0)&(col<W)&(row>=0)&(row<H)&(g['opacity']>.05); zl=np.full(len(e),1e9); zl[ins]=low[row[ins],col[ins]]; top_=np.zeros(len(e)); top_[ins]=e[ins,2]-zl[ins]; big=g['sig'].max(1)
order=np.flatnonzero(ins&(top_>.0)&(top_<2.5)&(big<.45)); keys=(row[order]//32)*4096+(col[order]//32); o2=np.argsort(keys,kind='stable'); order=order[o2]; keys=keys[o2]
def of(r0,r1,c0,c1):
    o=[]
    for r in range(r0//32,r1//32+1): a_,b_=np.searchsorted(keys,(r*4096+c0//32,r*4096+c1//32+1)); o.append(order[a_:b_])
    return np.concatenate(o) if o else np.zeros(0,int)
L=[]; rows=[]; off=[0]
for k,b in enumerate(bx):
    if b is None or (k+1) in NOT: continue
    M=lab[b]==k+1; area=M.sum()*PX*PX
    if area<.05 or area>9: continue
    r0,r1,c0,c1=b[0].start,b[0].stop,b[1].start,b[1].stop; x_,y_=X((c0+c1)/2),Y((r0+r1)/2); R=np.hypot(x_,y_)
    if min(r0,c0)<12 or r1>H-12 or c1>W-12: continue
    ys,xs=np.nonzero(M); w1=2*np.sqrt(area/np.pi); long_=max(r1-r0,c1-c0)*PX; hi=np.percentile(up[b][M],95); g_=np.median(gr[b][M]); l_=np.median(lum[b][M]); hull=cv2.contourArea(cv2.convexHull(np.stack([xs,ys],1).astype(np.int32))); solid=M.sum()/max(hull,1); mean_=im[b][M].mean(0); ev=np.linalg.eigvalsh(np.cov(np.stack([xs,ys]).astype(float))+np.eye(2)*.1); slim=np.sqrt(ev[1]/ev[0])
    if slim>2.1 or solid<.62 or hi<.07 or g_<-.012 or mean_[2]>mean_[0]*1.03: continue          # (a crack, a shadow, a smear; stones are grey or bluish)
    p=8; Mp=np.pad(M,p); D=cv2.dilate(Mp.astype(np.uint8),np.ones((9,9),np.uint8))>0; own=np.pad((lab[b]>0)&~M,p); D&=~own; idx=of(r0-p,r1+p,c0-p,c1+p); rr,cc=row[idx]-(r0-p),col[idx]-(c0-p); inside=(rr>=0)&(cc>=0)&(rr<D.shape[0])&(cc<D.shape[1]); idx=idx[inside]; rr,cc=rr[inside],cc[inside]; core=Mp[rr,cc]; keep=D[rr,cc]&((core&(top_[idx]>.01))|(top_[idx]>.05)); idx=idx[keep]
    c_=g['b'][idx,24:27].astype(float); sandy=(c_.mean(1)>.85*loc[row[idx],col[idx]])&((c_[:,1]-(c_[:,0]+c_[:,2])/2)/np.maximum(c_.mean(1),1)<.03)&(top_[idx]<.12); idx=idx[~sandy]
    if len(idx)<14: continue
    foot=np.array([X(c0+xs.mean()),Y(r0+ys.mean()),np.median(low[b][M])]); L.append((foot[0],foot[1],foot[2],w1,hi,*np.median(im[b][M],0),long_,R,len(idx),k+1)); rows.append(idx); off.append(off[-1]+len(idx))
L=np.array(L); rows=np.concatenate(rows); np.savez(S+'/bushes.npz',L=L,off=np.array(off),b=g['b'][rows],enu=e[rows],cov6=g['cov6'][rows],op=g['opacity'][rows]); w=L[:,3]; print(f'{len(L)} bushes, {len(rows):,} splats; across {np.percentile(w,[5,25,50,75,95]).round(2)} m, high {np.percentile(L[:,4],[5,50,95]).round(2)} m, splats each {np.percentile(L[:,10],[5,50,95]).round()}; {time.time()-t0:.0f} s')
o=im[...,::-1].astype(np.uint8).copy(); 
for q_ in L: cv2.circle(o,(int((q_[0]-X0)/PX),int((Y1-q_[1])/PX)),int(q_[3]/2/PX)+7,(0,0,255),2)
cv2.imwrite(S+'/bushes_map.jpg',cv2.resize(o[300:2300],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),[1,90])
# a sheet of them, by size: from above and from the side, on the sand's colour
pick=np.argsort(w)[np.linspace(0,len(w)-1,96).astype(int)] if len(w)>96 else np.argsort(w); T=np.full((8*150,12*150*1,3),(150,165,175),np.uint8)
for i,k in enumerate(pick):
    s=slice(off[k],off[k+1]); en=e[rows[s]]-L[k,:3]; gg=dict(enu=np.ascontiguousarray(en),cov6=np.ascontiguousarray(g['cov6'][rows[s]]),opacity=g['opacity'][rows[s]],rgb=g['rgb'][rows[s]]); half=max(L[k,8]*.75,.4); eye=np.array([0,-3.*half*2,2.2*half*2]); Rc,tc,fl,cx,cy=visitor.camera(eye,[0,0,L[k,4]*.4],150,150,fov=2*math.degrees(math.atan(half/np.linalg.norm(eye)))); I,Tm,_,_,_,_=visitor.draw(gg['enu'],gg['cov6'],gg['opacity'],gg['rgb'],np.ones(len(en),bool),Rc,tc,fl,cx,cy,150,150,.3,.01); I=I+Tm[...,None]*np.array([175,165,150]); y,x=i//12*150,i%12*150; T[y:y+150,x:x+150]=I.clip(0,255)[...,::-1]; cv2.putText(T,f'{int(L[k,11])} {w[k]:.2f}m',(x+3,y+12),0,.38,(255,255,255),1)
cv2.imwrite(S+'/bushes.jpg',T,[1,90])
