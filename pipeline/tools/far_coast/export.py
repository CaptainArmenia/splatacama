"""The five layers as one picture (colours above, how opaque below) and one small file of distances -> coast.webp, coast.bin"""
from cut import *; import json, sys, os; from scipy.ndimage import minimum_filter1d
V0=[-.78,5.76,8.37]; R0=np.load(S+'r0.npy'); NEAR_,FAR_=40.,30000.; PAD=12; yy=np.arange(H)[:,None]
def get(n): q=np.load(S+f'c_{n}.npz'); return q['A'].astype(np.float32),q['a'].astype(np.float32)
Dm={n:np.load(S+f'l_{n}.npz')['D'].astype(np.float32) for n in('M','F2','F1')}; Dm['S']=np.full((H,W),25000,np.float32); Dm['E']=np.full((H,W),9300,np.float32)
# the headland's foot down to where the page's sea ends (the 360 photo has it a tenth of a degree high)
A,a=get('M'); wl=np.load(S+'line_M.npz')['wl']; c=np.round(B/360*1024).astype(int)%1024; r=R0[c]; ok=np.isfinite(r); r=np.interp(np.arange(W),np.flatnonzero(ok),r[ok]); own=-np.degrees(np.arctan2(8.37+4.0+r**2/(2*6371000*1.15),r))-.01; dl=np.clip(wl-gaussian_filter1d(np.minimum(own,wl),20),0,.25)*(1-edge(B,-7,-2)); T_=.35; top=wl+T_; src=np.where(e<top[None],wl[None]+(e-(wl-dl)[None])*(T_/(T_+dl))[None],e); sx=np.broadcast_to(np.arange(W,dtype=np.float32)[None],(H,W)).copy(); sy=((BOX[3]-src)*40-.5).astype(np.float32); print('foot lowered by',[(v,round(float(dl[X(v)]),3)) for v in (-26,-20,-15,-10,-6,-3)])
k=(b<-1.9)[...,None]; A=np.where(k,cv2.remap(A,sx,sy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE),A); a=np.where(k[...,0],cv2.remap(a,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),a); Dm['M']=np.where(k[...,0],cv2.remap(Dm['M'],sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),Dm['M']); M_=(np.clip(A,0,1),np.clip(a,0,1))
def feet(n,A,a,b0,b1,more=.03):          # a layer's foot goes on down to the page's waterline and a little under it
    r=np.interp(np.arange(W),np.flatnonzero(np.isfinite(R0[c])),R0[c][np.isfinite(R0[c])]); own=-np.degrees(np.arctan2(8.37+4.0+r**2/(2*6371000*1.15),r)); own=gaussian_filter1d(minimum_filter1d(own,49),16)-more; out=a.copy(); Q_=A.copy(); mm=[]; todo=[]; ms=[]
    for x in range(X(b0),X(b1)):
        y=np.flatnonzero(a[:,x]>.6)
        if len(y)==0: continue
        y=y[-1]; to=int(round((BOX[3]-own[x])*40)); mm.append(to-y)
        if 0<to-y<34: todo.append((x,y,to)); ms.append(np.log(np.maximum(A[y-3:y+1,x],.004)).mean(0))
    ms=np.array(ms); fine=ms-gaussian_filter1d(ms,30,axis=0); bro=gaussian_filter1d(ms,30,axis=0)          # even along the shore: a column's own colour would make stripes
    for i,(x,y,to) in enumerate(todo): u=np.arange(1,to-y+2)[:,None]; fr=(BOX[3]-own[x])*40+.5-np.arange(y-1,to+2); out[y-1:to+2,x]=np.clip(fr,0,1); Q_[y+1:to+2,x]=np.exp(bro[i][None]+fine[i][None]*np.exp(-u/2.5))
    print(n,'foot short by (rows) 10/50/90%',np.percentile(mm,(10,50,90)).round(1).tolist()); return Q_,out
UP_=.3
def raised(n,a):          # distances of what would lie at sea level or under it: where the line of sight is still that much over it
    up=np.where(e<-.02,(8.37+4.0-UP_)/np.maximum(np.tan(np.radians(-e)),1e-6),np.inf); return np.minimum(Dm[n],np.where(Dm[n]<7000,up,np.inf)).astype(np.float32)
for n_ in ('M','F2','F1'): Dm[n_]=raised(n_,None)
M_=feet('M',*M_,-26.,14.6); M_=feet('M',*M_,29.4,51.); F2_=feet('F2',*get('F2'),15.,32.); F1_=feet('F1',*get('F1'),53.,69.)
LAY=[('S',26.5,37.,.5,.25,.5),('S',70.5,97.,.5,.25,.5),('E',-79.,-59.5,.5,.2,1),('M',-26.5,34.,.5,.1,1),('M',34.,94.,.5,.1,1),('F2',14.,33.,.5,.1,1),('F1',50.,95.5,.5,.1,1)]          # back to front: name, from, to, a cell's width and height, size in the picture
parts=[]
for n,b0,b1,cb,ce,k in LAY:
    A,a=dict(M=M_,F2=F2_,F1=F1_)[n] if n in('M','F2','F1') else get(n); s=slice(max(0,X(b0)),min(W,int(round((b1+84)*40)))); on=np.flatnonzero((a[:,s]>.02).any(1)); h1=min(BOX[3]-.05,np.ceil((BOX[3]-on[0]/40+.03)/ce)*ce); h0=np.floor((BOX[3]-(on[-1]+1)/40-.03)/ce)*ce; h0=max(h0,BOX[2]+.05); nr=int(round((h1-h0)/ce)); h0=h1-nr*ce; nc=int(round((b1-b0)/cb)); x0=int(round((b0+84)*40)); y0=int(round((BOX[3]-h1)*40)); w_,h_=int(round((b1-b0)*40)),int(round((h1-h0)*40)); pad=PAD*int(round(1/k)); yi=np.clip(np.arange(y0-pad,y0+h_+pad),0,H-1); xi=np.clip(np.arange(x0-pad,x0+w_+pad),0,W-1); P,q=A[yi][:,xi],a[yi][:,xi]
    if k!=1: P,q=(cv2.resize(z,None,fx=k,fy=k,interpolation=cv2.INTER_AREA) for z in (P,q))
    bv,ev=np.meshgrid(b0+np.arange(nc+1)*cb,h1-np.arange(nr+1)*ce); D=cv2.remap(Dm[n],((bv+84)*40-.5).astype(np.float32),((BOX[3]-ev)*40-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    cell=np.zeros((nr,nc),bool); al=a>.012
    for i in range(nr):
        for j in range(nc): cell[i,j]=al[max(0,y0+int(i*ce*40)-2):y0+int((i+1)*ce*40)+2,max(0,x0+int(j*cb*40)-2):x0+int((j+1)*cb*40)+2].any()
    used=np.zeros((nr+1,nc+1),bool); used[:-1,:-1]|=cell; used[1:,:-1]|=cell; used[:-1,1:]|=cell; used[1:,1:]|=cell
    parts.append(dict(n=n,P=P,a=q,b=(b0,b1),h=(h1,h0),nc=nc,nr=nr,D=D,used=used,pad=PAD)); print(n,(b0,b1),(round(float(h0),2),round(float(h1),2)),P.shape,'points',int(used.sum()),'of',used.size,'D',D[used].min().round(),D[used].max().round())
# the hills behind, seen from the highest place a visitor reaches (hlay.py): a farther sheet and a nearer one, in pieces, each as high as it has to be
hz=np.load(S+'hills.npz'); HB0,HB1,HE0,HE1,HP_=[float(v) for v in hz['box']]; HK=float(os.environ.get('HK','.75'))
for sh,PIECES_ in (('far',((198,222),(222,246),(246,268))),('near',((88.5,108),(108,126),(126,144),(144,162),(162,180),(180,198),(198,216),(216,236),(236,256),(256,275)))):
    HA=lin(np.clip(hz['A_'+sh].astype(np.float32)[...,::-1],0,255)/255.); Ha=hz['a_'+sh].copy(); HD=hz['D_'+sh].copy(); hh,hw=Ha.shape; hb=HB0+(np.arange(hw)+.5)/HP_; he=HE1-(np.arange(hh)[:,None]+.5)/HP_; HA=bleed(HA,hz['true_'+sh].astype(np.float32))
    if sh=='far': Ha*=np.clip((hb-198)/2.,0,1)[None]*np.clip((268-hb)/2.,0,1)[None]
    else: Ha*=np.clip((hb-88.5)/2.5,0,1)[None]*np.clip((274.6-hb)/1.6,0,1)[None]; behind=np.clip((hb-141.)/3.,0,1)*np.clip((199.-hb)/3.,0,1); Ha*=1-behind[None]*np.clip((hz['crest_near'][None]-he-3.1)/.6,0,1)
    good=Ha>.5; ys=np.arange(hh)[:,None]; top_=np.where(good.any(0),good.argmax(0),0); bot_=np.where(good.any(0),hh-1-good[::-1].argmax(0),hh-1); HD=np.where(ys<top_[None]+6,np.take_along_axis(HD,np.minimum(top_+6,hh-1)[None],0),HD); HD=np.where(ys>bot_[None],np.take_along_axis(HD,bot_[None],0),HD); HD=np.where(good.any(0)[None],HD,0); near_=distance_transform_edt(~(HD>30),return_indices=True)[1]; HD=HD[near_[0],near_[1]]
    for b0,b1 in PIECES_:
        cb,ce=.5,.2; x0,x1=int(round((b0-HB0)*HP_)),int(round((b1-HB0)*HP_)); on=np.flatnonzero((Ha[:,x0:x1]>.02).any(1)); h1=min(HE1-.01,HE1-on[0]/HP_+.08); nr=int(np.ceil((h1-(HE1-(on[-1]+1)/HP_-.03))/ce)); h0=h1-nr*ce
        while h0<HE0+.01: nr-=1; h0=h1-nr*ce
        nc=int(round((b1-b0)/cb)); y0=(HE1-h1)*HP_; w_,h_=int(round((b1-b0)*HP_)),int(round(nr*ce*HP_)); pad=int(round(PAD/HK)); mx,my=np.meshgrid(np.arange(x0-pad,x0+w_+pad).clip(0,hw-1).astype(np.float32),(y0+np.arange(-pad,h_+pad)).clip(0,hh-1).astype(np.float32)); P=cv2.remap(HA.astype(np.float32),mx,my,cv2.INTER_LINEAR); q=cv2.remap(Ha.astype(np.float32),mx,my,cv2.INTER_LINEAR); W2,H2=int(round(w_*HK))+2*PAD,int(round(h_*HK))+2*PAD; P,q=(cv2.resize(z,(W2,H2),interpolation=cv2.INTER_AREA) for z in (P,q))
        bv,ev=np.meshgrid(b0+np.arange(nc+1)*cb,h1-np.arange(nr+1)*ce); D=cv2.remap(HD,((bv-HB0)*HP_-.5).astype(np.float32),((HE1-ev)*HP_-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); cell=np.zeros((nr,nc),bool)
        for i in range(nr):
            for j in range(nc): cell[i,j]=(Ha[max(0,int(y0+i*ce*HP_)-2):int(y0+(i+1)*ce*HP_)+3,max(0,x0+int(j*cb*HP_)-2):x0+int((j+1)*cb*HP_)+2]>.012).any()
        used=np.zeros((nr+1,nc+1),bool); used[:-1,:-1]|=cell; used[1:,:-1]|=cell; used[:-1,1:]|=cell; used[1:,1:]|=cell; parts.append(dict(n='H'+sh,P=P,a=q,b=(b0,b1),h=(float(h1),float(h0)),nc=nc,nr=nr,D=D,used=used,pad=PAD,place=[0.,10.,22.])); print('H'+sh,(b0,b1),(round(float(h0),2),round(float(h1),2)),P.shape,'points',int(used.sum()),'of',used.size,'D',D[used].min().round(),D[used].max().round())
# shelves
WIDE=max(p['P'].shape[1] for p in parts); WIDE=int(np.ceil(WIDE/16)*16); order=sorted(range(len(parts)),key=lambda i:-parts[i]['P'].shape[0]); shelf=[]
for i in order:
    h_,w_=parts[i]['P'].shape[:2]
    for s in shelf:
        if s[2]+w_<=WIDE and h_<=s[1]: parts[i]['at']=(s[2],s[0]); s[2]+=w_; break
    else: y=sum(s[1] for s in shelf); parts[i]['at']=(0,y); shelf.append([y,h_,w_])
HIGH=int(np.ceil(sum(s[1] for s in shelf)/16)*16); C=np.zeros((HIGH,WIDE,3),np.float32); K_=np.zeros((HIGH,WIDE),np.float32); print('picture',WIDE,2*HIGH)
for p in parts: x,y=p['at']; h_,w_=p['P'].shape[:2]; C[y:y+h_,x:x+w_]=p['P']; K_[y:y+h_,x:x+w_]=p['a']
pic=np.vstack([enc(np.clip(C,0,1)),np.repeat(enc(np.clip(K_,0,1))[...,None],3,2)]); pic=(pic*255+.5).astype(np.uint8); cv2.imwrite(S+'coast.png',pic); cv2.imwrite(S+'coast.webp',pic,[cv2.IMWRITE_WEBP_QUALITY,int(sys.argv[1]) if len(sys.argv)>1 else 88])
SM=.6; both=np.dstack([np.clip(C,0,1),np.clip(K_,0,1)]).astype(np.float32); sw,sh_=int(round(WIDE*SM/16)*16),int(round(HIGH*SM/16)*16); q=cv2.resize(both,(sw,sh_),interpolation=cv2.INTER_AREA); small=np.vstack([enc(q[...,:3]),np.repeat(enc(q[...,3])[...,None],3,2)]); cv2.imwrite(S+'coast_small.webp',(small*255+.5).astype(np.uint8),[cv2.IMWRITE_WEBP_QUALITY,int(sys.argv[1]) if len(sys.argv)>1 else 88]); print('small',small.shape,os.path.getsize(S+'coast_small.webp'))
head=dict(place=V0,near=NEAR_,far=FAR_,layers=[dict(columns=p['nc'],rows=p['nr'],bearings=list(map(float,p['b'])),heights=[round(float(v),4) for v in p['h']],picture=[round((p['at'][0]+p['pad'])/WIDE,6),round((p['at'][1]+p['pad'])/HIGH,6),round((p['at'][0]+p['P'].shape[1]-p['pad'])/WIDE,6),round((p['at'][1]+p['P'].shape[0]-p['pad'])/HIGH,6)],**({'place':p['place']} if 'place' in p else {})) for p in parts]); j=json.dumps(head,separators=(',',':')).encode(); j+=b' '*((-len(j)-4)%4)
num=np.concatenate([np.where(p['used'],1+np.round(65534*np.log(np.clip(p['D'],NEAR_,FAR_)/NEAR_)/np.log(FAR_/NEAR_)),0).astype(np.uint16).ravel() for p in parts]); open(S+'coast.bin','wb').write(np.uint32(len(j)).tobytes()+j+num.tobytes()); import os; print('bytes',os.path.getsize(S+'coast.webp'),os.path.getsize(S+'coast.bin'),'points',len(num)); print(j.decode()[:900])
