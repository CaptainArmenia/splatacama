"""The hills behind the scene, seen by no photo: their measured relief covered with pieces of the near slope (ground, stones, bushes), with the scene's own rocks where the satellite shows dark outcrops; drawn from the highest place
a visitor reaches -> hills.npz (A colour, a opacity, D metres, by bearing and height from VH). INVENTED: which stone lies where, the rocks' shapes. KNOWN: the relief, where rocks and bare ground are, what such ground looks like here"""
import sys; sys.path[:0]=['tools']; from hsurf import *; import visitor as V, time
from hrocks import ROCK
from scipy.ndimage import gaussian_filter, gaussian_filter1d, minimum_filter1d, maximum_filter, label
HB=(86.,276.,-7.,13.5); HP=40; HW,HH=int((HB[1]-HB[0])*HP),int((HB[3]-HB[2])*HP); rng=np.random.default_rng(5); t0=time.time()
q=np.load(S+'hdark.npz'); dark,sand,w_=q['dark'],q['sand'],int(q['w']); pick=lambda F,e,n: cv2.remap(F.astype(np.float32),(np.asarray(e,np.float32).ravel()+w_-.5).reshape(-1,1)[:],(w_-np.asarray(n,np.float32).ravel()-.5).reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0].reshape(np.shape(e)) if np.size(e)<32000 else np.concatenate([pick(F,np.ravel(e)[i:i+30000],np.ravel(n)[i:i+30000]) for i in range(0,np.size(e),30000)]).reshape(np.shape(e))
# from where on the ground is nobody's photo: by bearing from the scene's middle
RS=np.array([[84,165],[90,140],[95,108],[100,86],[106,80],[112,75],[118,65],[124,60],[130,56],[136,54],[142,52],[150,50],[160,54],[170,60],[180,62],[190,58],[198,60],[204,66],[210,64],[216,64],[222,76],[228,92],[232,90],[236,82],[240,76],[246,71],[252,69],[258,64],[264,68],[270,78],[276,76],[280,90]],float)
start=lambda e,n: np.interp(np.degrees(np.arctan2(e,n))%360,RS[:,0],RS[:,1])
def turn(p,t): c,s=np.cos(t),np.sin(t); return np.stack([p[...,0]*c-p[...,1]*s,p[...,0]*s+p[...,1]*c],-1)
def cov_turn(c6,t,s):
    c,z=np.cos(t),np.sin(t); a,b,d,e,f,g=c6.T; return s*s*np.stack([c*c*a-2*c*z*b+z*z*e,c*z*(a-e)+(c*c-z*z)*b,c*d-z*f,z*z*a+2*c*z*b+c*c*e,z*d+c*f,g],1)
m=V.load('pirca2-11-c3','env2/app/pirca2-11_land_v7.splat'); z=np.load(S+'hsrc.npz'); idx,up,G,low=z['idx'],z['up'],z['G'],z['low']; P0=m['enu'][idx]; C0=m['cov6'][idx]; O0=m['opacity'][idx]; K0=m['rgb'][idx]
H1,W1=low.shape; cx=np.arange(W1)-80+.5; cy=0-np.arange(H1)-.5; cell=(0-P0[:,1]).astype(int).clip(0,H1-1)*W1+(P0[:,0]+80).astype(int).clip(0,W1-1); cnt=np.bincount(cell,minlength=H1*W1).reshape(H1,W1); okc=(cnt>12)&(np.nan_to_num(low-G,nan=9)<.9)&(np.nan_to_num(low-G,nan=-9)>-.9); share=gaussian_filter(okc.astype(float),4.0); XX,YY=np.meshgrid(cx,cy)
hz=np.load(S+'hground.npz'); bad=cv2.resize(cv2.GaussianBlur(hz['bad'].astype(np.float32),(0,0),40),(W1,H1),interpolation=cv2.INTER_AREA)>.06; lg=np.log2(cv2.GaussianBlur(hz['above'].astype(np.float32),(0,0),3).mean(-1)+2); dk=np.clip(np.percentile(lg[:560,100:1560],70)-lg,0,2.5); dk=cv2.resize(cv2.GaussianBlur(dk,(0,0),45),(W1,H1),interpolation=cv2.INTER_AREA)
RR=np.hypot(XX,YY); home=(share>.74)&~bad&~((XX>-24)&(XX<-2)&(YY>-22))&~((XX>-28)&(XX<36)&(RR>21)&(RR<46)); hy,hx=np.nonzero(home); rk=np.argsort(np.argsort(dk[hy,hx]))/len(hy); print('places to take ground from:',len(hy),'west/middle/east',[int(((cx[hx]>a)&(cx[hx]<b)).sum()) for a,b in ((-99,-26),(-26,34),(34,99))])
fine=(up<1.1)&(m['sig'][idx].max(1)<.9); base=np.median(K0[fine&(O0>.5)&(up<.3)&(np.ptp(K0,axis=1)<60)],0); print('ground colour',base.round())
# cells of the quilt over the hills
SP=15.; cells=[]
for e in np.arange(-430,430,SP):
    for n in np.arange(-430,120,SP*.87): cells.append((e+(SP/2 if int(round(n/(SP*.87)))%2 else 0),n))
cells=np.array(cells)+rng.uniform(-3.5,3.5,(len(cells),2)); b_=np.degrees(np.arctan2(cells[:,0],cells[:,1]))%360; r_=np.hypot(*cells.T); k=(b_>82)&(b_<280)&(r_>start(cells[:,0],cells[:,1])-22)&(r_<415)&(at(cells[:,0],cells[:,1],Ww)<.6); cells=cells[k]; b_,r_=b_[k],r_[k]; print('cells',len(cells))
# which cells can be seen from VH (the hills' own relief alone, rocks of up to 3 m on it)
bb=np.arange(HB[0],HB[1],.5); rr=np.exp(np.linspace(np.log(40),np.log(430),420)); se=VH[0]+rr[None]*np.sin(np.radians(bb))[:,None]; sn=VH[1]+rr[None]*np.cos(np.radians(bb))[:,None]; an=np.degrees(np.arctan2(at(se,sn)-VH[2],rr[None])); own=np.hypot(se,sn)>start(se,sn)-6; an_=np.where(own,an,-99); top=np.maximum.accumulate(an_,1); vis=(np.degrees(np.arctan2(at(se,sn)+3-VH[2],rr[None]))>top)&own
from scipy.spatial import cKDTree
seen=np.zeros(len(cells),bool); d,i=cKDTree(cells).query(np.stack([se[vis],sn[vis]],1)); seen[np.unique(i)]=True; print('of them in view',int(seen.sum()))
tree=cKDTree(cells); choice=[]; cd=pick(gaussian_filter(np.nan_to_num(dark).clip(0,1.5),5.),cells[:,0],cells[:,1]); cr=np.empty(len(cells)); cr[np.argsort(cd)]=np.linspace(0,1,len(cells)); took=np.zeros(len(hy))          # as rocky as the satellite says: the same place in the order from bare to dark
for j in range(len(cells)):
    side=np.where(cx[hx]<-26,1. if b_[j]>200 else .55,np.where(cx[hx]>34,.3 if b_[j]>200 else .6,1.)); w=np.exp(-((rk-cr[j]*.94)/.09)**2)*side*np.exp(-took*1.2)+1e-9; i=rng.choice(len(hy),p=w/w.sum()); took[np.hypot(hx-hx[i],hy-hy[i])<5]+=.5; eye=(b_[j]+180)%360; eye=eye-360 if eye>180 else eye; choice.append((cx[hx[i]]+rng.uniform(-.5,.5),cy[hy[i]]+rng.uniform(-.5,.5),np.radians(rng.uniform(-20,20)-.35*np.clip(eye,-90,90)),rng.uniform(.8,1.2)))
ST=cKDTree(P0[:,:2]); parts=[]
def put(i,c,t,s,to,c6,o,k_,u): p=turn(P0[i,:2]-c,t)*s+to; return p,cov_turn(c6,t,s),o,k_,u*s
tone=lambda e,n: 2.**(.55*(pick(sand,e,n)-np.median(sand[300:700,200:700]))).clip(-.5,.5)
for j in np.flatnonzero(seen):
    c0,c1,t,s=choice[j]; i=np.array(ST.query_ball_point([c0,c1],14./s)); i=i[fine[i]]; p=turn(P0[i,:2]-[c0,c1],t)*s+cells[j]; wob=np.stack([np.sin(p[:,0]*.9+p[:,1]*.37)+np.sin(p[:,1]*1.7),np.sin(p[:,1]*.83-p[:,0]*.41)+np.sin(p[:,0]*1.9)],1)*.9; _,own_=tree.query(p+wob); k=own_==j; i,p=i[k],p[k]; u=up[i]*s; parts.append((np.column_stack([p,at(p[:,0],p[:,1])+u]),cov_turn(C0[i],t,s),O0[i],K0[i]*tone(p[:,0],p[:,1])[:,None]))
print('ground pieces: splats',sum(len(q[0]) for q in parts),round(time.time()-t0),'s')
# rocks: the scene's own, one or more on every dark patch
def rock(n):
    e,nn,a,b,t=ROCK[n]; c,s=np.cos(np.radians(t)),np.sin(np.radians(t)); d=m['enu'][:,:2]-[e,nn]; u=(d[:,0]*c+d[:,1]*s)/a; v=(-d[:,0]*s+d[:,1]*c)/b; r=np.hypot(u,v); k=np.flatnonzero((r<1.1)&(m['opacity']>.05)&(m['sig'].max(1)<1.2)); gy,gx=(0-m['enu'][k,1]-.5).astype(np.float32),(m['enu'][k,0]+80-.5).astype(np.float32); h=m['enu'][k,2]-np.concatenate([cv2.remap(G,gx[i:i+30000].reshape(-1,1),gy[i:i+30000].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for i in range(0,len(k),30000)]); f=(h>np.where(r[k]>.8,.5,-.3)); k,h=k[f],h[f]; return dict(p=m['enu'][k,:2]-[e,nn],h=h,c6=m['cov6'][k],o=m['opacity'][k],k=m['rgb'][k],size=2*max(a,b)*.8,high=np.percentile(h,97))
use=['brown','block','crest_e','crest_m','crest_w','grey_w','small']; part={'crest_e':.55,'crest_m':.6,'crest_w':.6,'grey_w':.55}; stock={n:rock(n) for n in use}; print({n:(len(q['p']),round(q['size'],1),round(float(q['high']),1)) for n,q in stock.items()})
sm=gaussian_filter(np.nan_to_num(dark),1.6); pk=(sm==maximum_filter(sm,size=9))&(sm>.3); py,px=np.nonzero(pk); pe,pn=px-w_+.5,w_-py-.5; b2=np.degrees(np.arctan2(pe,pn))%360; r2=np.hypot(pe,pn); sv=sm[py,px]; k=(b2>84)&(b2<278)&(r2>start(pe,pn)+4)&(r2<400)&(at(pe,pn,Ww)<.3)&(at(pe,pn)>-1); pe,pn,b2,r2,sv=(q[k] for q in (pe,pn,b2,r2,sv)); near=cKDTree(np.stack([se[vis],sn[vis]],1)).query(np.stack([pe,pn],1))[0]<7; pe,pn,b2,r2,sv=(q[near] for q in (pe,pn,b2,r2,sv)); print('dark patches with a rock',len(pe)); rocks=[]; used=[]
for j in np.argsort(r2):
    want=float(np.clip(2.2+5.5*(sv[j]-.3),2.2,7.5)*rng.uniform(.8,1.2)); w=np.array([.6,.8,1.,1.,1.2,.8,.35]); w=w*np.array([.12 if any(u_[0]==n and np.hypot(u_[1]-pe[j],u_[2]-pn[j])<45 for u_ in used) else 1. for n in use]); n=use[int(rng.choice(len(use),p=w/w.sum()))]; used.append((n,pe[j],pn[j])); q=stock[n]; f=part.get(n,1.); cut=np.ones(len(q['p']),bool); mid=np.zeros(2)
    if f<1:          # a part of a big one, never the same
        o_=ROCK[n]; L=(1-f)*.8; mid=turn(np.array([rng.uniform(-L,L)*o_[2],rng.uniform(-L,L)*o_[3]*.6]),np.radians(o_[4])); d=turn(q['p']-mid,-np.radians(o_[4])); ang=np.arctan2(d[:,1],d[:,0]); rad=np.hypot(d[:,0]/(o_[2]*f),d[:,1]/(o_[3]*max(f,.75)))/(1+.14*np.sin(3*ang+rng.uniform(0,6))+.07*np.sin(7*ang+rng.uniform(0,6))); cut=rad<1
    hh_=q['h'][cut]; hh_=hh_*(1-np.clip((rad[cut]-.45)/.5,0,1)**1.6*.93) if f<1 else hh_; high=float(np.percentile(hh_,96)); s_=want/(q['size']*f); s_=min(s_,1.15,3.1/high); eye=(b2[j]+180)%360; eye=eye-360 if eye>180 else eye; t=-np.radians(np.clip(eye,-95,95)*.72+rng.uniform(-16,16)); lit=np.interp(b2[j],[95,140,180,215,250,275],[1.2,1.1,1.,.92,.74,.7])*rng.uniform(.93,1.08); P_2=turn(q['p'][cut]-mid,t)*s_+[pe[j],pn[j]]; zc=at(P_2[:,0],P_2[:,1]); rocks.append((np.column_stack([P_2,zc+hh_*s_-.12]),cov_turn(q['c6'][cut],t,s_),q['o'][cut],np.clip(q['k'][cut]*lit,0,255)))
print('rocks: splats',sum(len(q[0]) for q in rocks)); parts+=rocks
# under it all: the painted ground of the same pieces, met by each pixel's line of sight
hg=np.clip(np.load(S+'hground.npz')['above'].astype(np.float32)[...,::-1].copy(),0,255)
bb=HB[0]+(np.arange(HW)+.5)/HP; ee=HB[3]-(np.arange(HH)+.5)/HP; rr=np.exp(np.linspace(np.log(38),np.log(430),900)); se=VH[0]+rr[None]*np.sin(np.radians(bb))[:,None]; sn=VH[1]+rr[None]*np.cos(np.radians(bb))[:,None]; an=np.degrees(np.arctan2(at(se,sn)-VH[2],rr[None])); hyp=np.hypot(se,sn); land_=(at(se,sn,Ww)<.6)&(hyp<412); wob=lambda p:np.stack([np.sin(p[:,0]*.9+p[:,1]*.37)+np.sin(p[:,1]*1.7),np.sin(p[:,1]*.83-p[:,0]*.41)+np.sin(p[:,0]*1.9)],1)*.9
# a ridge with farther ground behind it: two sheets, or the gap between them would stretch like rubber when the eye moves
SPLIT=np.array([[190,90],[196,90],[199,88],[201.5,150],[203,172],[205,180],[208,176],[214,178],[247,180],[250,177],[253,172],[256,160],[259,151],[280,151]],float); split=lambda e,n: np.interp(np.degrees(np.arctan2(e,n))%360,SPLIT[:,0],SPLIT[:,1])
E_=np.concatenate([q[0] for q in parts]); C6=np.concatenate([q[1] for q in parts]); OP=np.concatenate([q[2] for q in parts]); RGB=np.concatenate([q[3] for q in parts]); del parts,rocks; be_=np.degrees(np.arctan2(E_[:,0]-VH[0],E_[:,1]-VH[1]))%360; re_=np.hypot(E_[:,0],E_[:,1]); print('all splats',len(E_),round(time.time()-t0),'s'); SEC=10.
def sheet(name,from_,to_,b_lo,b_hi):          # what lies between two distances alone: from_ and to_ by place
    own=(hyp>from_(se,sn)-3)&(hyp<to_(se,sn))&land_; up_=np.maximum.accumulate(np.where(own,an,-99),1); D0=np.zeros((HH,HW),np.float32); x0_,x1_=int((b_lo-HB[0])*HP),int((b_hi-HB[0])*HP)
    for x in range(x0_,x1_):
        i=np.searchsorted(up_[x],ee,side='left'); ok=(i<len(rr))&(i>0); i=i.clip(1,len(rr)-1); a1,a0=up_[x][i],up_[x][i-1]; f=np.where(a0>-90,(ee-a0)/np.maximum(a1-a0,1e-6),1.).clip(0,1); D0[:,x]=np.where(ok,rr[i-1]+(rr[i]-rr[i-1])*f,0)
    have=D0>0; yy,xx=np.nonzero(have); d_=D0[yy,xx]; ge=VH[0]+d_*np.sin(np.radians(bb[xx])); gn=VH[1]+d_*np.cos(np.radians(bb[xx])); pg=np.stack([ge,gn],1); _,ow=tree.query(pg+wob(pg)); cc=np.array(choice)[ow]; sp=(pg-cells[ow])/cc[:,3:4]; c_,s_=np.cos(-cc[:,2]),np.sin(-cc[:,2]); sp=np.stack([sp[:,0]*c_-sp[:,1]*s_,sp[:,0]*s_+sp[:,1]*c_],1)+cc[:,:2]
    gcol=np.concatenate([cv2.remap(hg,((sp[i:i+30000,0]+80)/.1-.5).astype(np.float32).reshape(-1,1),((0-sp[i:i+30000,1])/.1-.5).astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for i in range(0,len(sp),30000)]); GC=np.zeros((HH,HW,3),np.float32); GC[yy,xx]=gcol*tone(ge,gn)[:,None]
    mine=(re_>from_(E_[:,0],E_[:,1])-4)&(re_<to_(E_[:,0],E_[:,1])); A=np.zeros((HH,HW,3),np.float32); al=np.zeros((HH,HW),np.float32); Dp=np.zeros((HH,HW),np.float32)
    for b0 in np.arange(HB[0],HB[1],SEC):
        if b0+SEC<b_lo or b0>b_hi: continue
        mid=b0+SEC/2; i=np.flatnonzero(mine&(np.abs(be_-mid)<SEC/2+2.5))
        if not len(i): continue
        W_,H_=760,1060; el=(HB[2]+HB[3])/2; f=46*57.2958; d=np.array([np.cos(np.radians(el))*np.sin(np.radians(mid)),np.cos(np.radians(el))*np.cos(np.radians(mid)),np.sin(np.radians(el))]); Rc,tc,_,_,_=V.camera(VH,VH+d*100,W_,H_); q=V.draw(np.ascontiguousarray(E_[i]),np.ascontiguousarray(C6[i]),OP[i],np.ascontiguousarray(RGB[i]),np.ones(len(i),bool),Rc,tc,f,W_/2,H_/2,W_,H_,1e9,1e9); im,T,dep=q[0],q[1],q[2]
        x0=int(round((b0-HB[0])*HP)); nx=int(SEC*HP); bg,eg=np.meshgrid(np.radians(b0+(np.arange(nx)+.5)/HP),np.radians(HB[3]-(np.arange(HH)+.5)/HP)); v=np.stack([np.cos(eg)*np.sin(bg),np.cos(eg)*np.cos(bg),np.sin(eg)],-1)@Rc.T; u_=(f*v[...,0]/v[...,2]+W_/2-.5).astype(np.float32); v_=(f*v[...,1]/v[...,2]+H_/2-.5).astype(np.float32); A[:,x0:x0+nx]=cv2.remap(im,u_,v_,cv2.INTER_LINEAR); al[:,x0:x0+nx]=1-cv2.remap(T,u_,v_,cv2.INTER_LINEAR,borderValue=1.); Dp[:,x0:x0+nx]=cv2.remap(dep,u_,v_,cv2.INTER_LINEAR)
    A=A+GC*((1-al)*have)[...,None]; full=np.where(have,1.,al); pe_,pn_=VH[0]+D0*np.sin(np.radians(bb))[None],VH[1]+D0*np.cos(np.radians(bb))[None]; st_=from_(pe_,pn_); fade=np.clip((np.hypot(pe_,pn_)/np.maximum(st_,1)-1.)/(.12 if name!='far' else .05),0,1); fade=fade*fade*(3-2*fade); ft=np.where(have.any(0),HH-1-have[::-1].argmax(0),0).astype(float); lo_=gaussian_filter1d(minimum_filter1d(ft,31),14); soft=np.clip((lo_[None]-np.arange(HH)[:,None])/(.3*HP),0,1)
    if name!='far': fade=np.minimum(fade,soft*soft*(3-2*soft))
    D=np.where(have,D0,Dp/np.maximum(al,1e-3)); crest=up_[:,-1]; sharp=np.clip((al-.25)/.45,0,1); sharp=sharp*sharp*(3-2*sharp); a_=np.where(have,fade,np.where(ee[:,None]>crest[None],sharp,0)); C=A/np.maximum(full,1e-3)[...,None]; print(name,'drawn',round(time.time()-t0),'s, pixels',int((a_>.05).sum()))
    return dict(A=C.astype(np.float16),a=a_.astype(np.float32),D=D.astype(np.float32),true=have|(al>.3),crest=crest.astype(np.float32))
far_=sheet('far',lambda e,n:split(e,n)*.93,lambda e,n:0*e+412.,197,268); near_=sheet('near',start,lambda e,n:np.where((np.degrees(np.arctan2(e,n))%360>196)&(np.degrees(np.arctan2(e,n))%360<268),split(e,n),412.),HB[0],HB[1])
np.savez(S+'hills.npz',box=np.array([*HB,HP]),**{f'{k}_{n}':v for n,q in (('far',far_),('near',near_)) for k,v in q.items()}); sky=np.array([225,205,180.]); v=np.broadcast_to(sky,(HH,HW,3)).astype(np.float32)
for n,q in (('far',far_),('near',near_)): v=q['A'][...,::-1]*q['a'][...,None]+v*(1-q['a'][...,None]); cv2.imwrite(S+f'hills_{n}.png',np.clip(q['A'][...,::-1]*q['a'][...,None]+sky*(1-q['a'][...,None]),0,255).astype(np.uint8))
cv2.imwrite(S+'hills.png',np.clip(v,0,255).astype(np.uint8))
