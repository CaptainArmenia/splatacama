"""The left part (headland, table mountain, middle shore) from the cloudy 360 photo in sunlight, its missing half degree closed -> into s_M (s_MM.npz)"""
from compose import *; from scipy.ndimage import gaussian_filter1d
Z=np.load(S+'s_P.npz'); SM,KM=(lambda z:(z['A'].astype(np.float32),z['K']))(np.load(S+'s_M.npz')); DM=LD['M']
def lut(x,y,qs=(0.3,1,2,5,10,20,30,40,50,60,70,80,90,95,98,99.3)):          # colours matched by rank, per channel
    lx,ly=np.log(np.maximum(x,.004)),np.log(np.maximum(y,.004)); return [(np.maximum.accumulate(np.percentile(lx[:,i],qs)+np.arange(len(qs))*1e-5),np.percentile(ly[:,i],qs)) for i in range(3)]
def use(q,Lq):
    l=np.log(np.maximum(q,.004)); return np.exp(np.dstack([np.interp(l[...,i],*Lq[i])+np.minimum(l[...,i]-Lq[i][0][0],0)+np.maximum(l[...,i]-Lq[i][0][-1],0) for i in range(3)])).astype(np.float32)
R2,K2=Z['R_T2L'].astype(np.float32),Z['K_T2L']; k=K2&KM&(b>2.6)&(b<14)&(e<.5)&(e>-.62)&~water(SM)&~water(R2)&(R2.mean(-1)<.6); near=lut(R2[k],SM[k]); print('near',[(np.exp(a[[2,8,14]]).round(3).tolist(),np.exp(c_[[2,8,14]]).round(3).tolist()) for a,c_ in near])
RU,KU=Z['R_T2U'].astype(np.float32),Z['K_T2U']; rid=(b>20.5)&(b<25.8)&(e<np.interp(b,[20,22,26],[1.72,1.9,1.95]))&(e>1.55); x,y=RU[rid&KU],SM[rid&KM]; g=(np.percentile(y,96,axis=0)-np.percentile(y,4,axis=0))/(np.percentile(x,96,axis=0)-np.percentile(x,4,axis=0)); CON=1.25; g=g*CON; h=np.median(y,0)-g*np.median(x,0); print('far: y = h + g x',h.round(3),g.round(2))
rc=np.median(x,0)/(np.median(x,0)@np.array([.2,.6,.2]))
def far(q): l=q@np.array([.2,.6,.2],np.float32); y=h+g*(.5*q+.5*l[...,None]*rc); c0=np.array([.58,.55,.58]); return np.where(y>c0,c0+.1*np.tanh((y-c0)/.2),np.maximum(y,.01)).astype(np.float32)
ROCKS=([-9.1,-8.6,-7.9,-7.2,-6.8,-6.2,-5.4,-4,-3],[-.27,-.2,-.05,.03,.22,.18,.08,.08,.1])          # the near shore's rocks go on to the left of where the elevation data ends it: their top
DM=np.where((b>-9.1)&(b<-3.2)&(e<np.interp(b,*ROCKS)),1500.,DM); DM=np.where((b>-12)&(b<-2),np.exp(cv2.GaussianBlur(np.log(DM).astype(np.float32),(0,0),1.2)),DM)
def calm(q):          # shaded rock in the cloudy photo is grey: less of the blue that the sunlit photos' shadows have
    l=q@np.array([.2,.6,.2],np.float32); k=.4+.6*np.clip(l/.16,0,1); return l[...,None]+(q-l[...,None])*k[...,None]
w=np.clip((np.log(DM)-np.log(1500))/(np.log(2900)-np.log(1500)),0,1); w=(w*w*(3-2*w))[...,None].astype(np.float32); sun=lambda q:calm(use(q,near))*(1-w)+far(q)*w
lowK=K2&(e<np.interp(b,[-20,19],[.03,1.05])+0); el=np.array([BOX[3]-(np.flatnonzero(K2[:,x])[0])/40. if K2[:,x].any() else np.nan for x in range(W)]); eu=np.array([BOX[3]-(np.flatnonzero(KU[:,x])[-1]+1)/40. if KU[:,x].any() else np.nan for x in range(W)]); print('gap from, to',[(v,round(float(el[X(v)]),2),round(float(eu[X(v)]),2)) for v in (-18,-12,-6,0,6,12,18)])
T1,K1=Z['R_T1'].astype(np.float32),Z['K_T1']
# the middle piece is darker at its edge: made even with the piece beside it over the seam
s=(slice(Y(.75),Y(.5)),); a1=T1[Y(.95):Y(.72),X(-20.6):X(-19.9)].reshape(-1,3); a2=RU[Y(.95):Y(.72),X(-19.2):X(-18.5)].reshape(-1,3); r=np.median(a1,0)/np.median(a2,0); print('seam at the headland: ratio',r.round(2)); ease=np.exp(-((b+19.3).clip(0)/5.)**2)[...,None]; gain2=1+(r-1)*ease
LOW=sun(R2*gain2); UP=sun(RU*gain2); ONE=sun(T1)
# lower part: the photo 0269 where it looks (its upper edge: a straight line)
t9=np.interp(b[0],[2.5,14,17.5,18.6],[.56,.66,.68,.69]); k9=(b>2.1)&(e<t9[None])&KM; ww=(edge(b,2.3,3.4)*k9)[...,None]; LOW=LOW*(1-ww)+SM*ww; lt=np.where(b[0]>2.9,np.maximum(t9,np.where(b[0]<3.4,0,t9)),np.minimum(el,9))-.03; lt=gaussian_filter1d(np.where(np.isfinite(lt),lt,.7),12); eu2=np.where(np.isfinite(eu),eu,1.55)+.04
T_=lambda A,y0,y1:np.stack([np.exp(np.log(np.maximum(A[int(y0[x]):int(y1[x])+1,x],.01)).mean(0)) for x in range(W)])          # a row's mean colour, just beside the gap
yl=(BOX[3]-lt)*40; yu=(BOX[3]-eu2)*40; rl=gaussian_filter1d(np.log(T_(LOW,np.clip(yl,0,H-9),np.clip(yl+5,0,H-3))),22,axis=0); ru=gaussian_filter1d(np.log(T_(UP,np.clip(yu-5,0,H-9),np.clip(yu,0,H-3))),22,axis=0)
f=np.clip((e-lt)/np.maximum(eu2-lt,.05),0,1); f=(f*f*(3-2*f))[...,None]; base=rl[None]*(1-f)+ru[None]*f; foot=np.log(np.maximum(ONE[:,X(-24):X(-20.4)],.01)).mean(1); foot=gaussian_filter1d(foot,2,axis=0)[:,None]; tb=((1-edge(b,-10.5,-8.2))*(1-edge(e,.0,.6)))[...,None]; base=base*(1-tb)+foot*tb
def quilt(srcs,w=1.1,seed=3):          # the fine structure of real ground: pieces at random places of the box, laid side by side with soft joins (no mirror, no pattern)
    qs=[]
    for src,(b0,b1,e0,e1),k_ in srcs: q=np.log(np.maximum(src[Y(e1):Y(e0),X(b0):X(b1)],.01)); q=q-cv2.GaussianBlur(q,(0,0),sigmaX=16,sigmaY=7); q=cv2.resize(q,None,fx=k_,fy=k_,interpolation=cv2.INTER_AREA); q=cv2.resize(q,(q.shape[1],34),interpolation=cv2.INTER_LINEAR); q=q/q.std()*.13; qs.append(q)
    h_=min(q.shape[0] for q in qs); q=np.concatenate([q[:h_] for q in qs],1); w_=q.shape[1]; n=int(w*40); st=n*2//3; out=np.zeros((h_,W+2*n,3),np.float32); ws=np.zeros((1,W+2*n,1),np.float32); r=np.random.default_rng(seed); win=np.minimum(1,np.minimum(np.arange(n)+1,n-np.arange(n))/(n/3.))[None,:,None].astype(np.float32); last=-99
    for x in range(0,W+n,st):
        for _ in range(9):
            o=int(r.integers(0,w_-n)); 
            if abs(o-last)>n*.7: break
        last=o; out[:,x:x+n]+=q[:,o:o+n]*win; ws[:,x:x+n]+=win**2
    return (out/np.sqrt(np.maximum(ws,1e-4)))[:,n//2:n//2+W]
g1=quilt([(SM,(26.3,30.7,.93,1.57),1.),(SM,(36.5,49.5,.3,1.62),.62),(SM,(51,65,.95,2.),.66)],w=1.3); g2=quilt([(ONE,(-23.9,-20.1,.02,.72),1.)],w=1.2,seed=5); yy,xx=np.mgrid[0:H,0:W]; row=lambda g_:np.clip((yy-(BOX[3]-(lt+eu2)[None]/2)*40+g_.shape[0]/2).astype(int),0,g_.shape[0]-1); G1=g1[row(g1),xx]; G2=g2[row(g2),xx]
t_=edge(b,-9.5,-6.5)[...,None]; fill=np.exp(base+G2*(1-t_)+G1*t_).astype(np.float32)
ml=edge(e,np.where(b[0]<-9.5,-.13,lt-.02),np.where(b[0]<-9.5,-.09,lt+.07))[...,None]; mu=edge(e,eu2-.07,eu2+.02)[...,None]; mix2=LOW*(1-ml)+fill*ml; mix2=mix2*(1-mu)+UP*mu; ok=(b>-19.9)&(b<19.9)
t1=edge(b,-19.72,-19.3)[...,None]; L=np.where((b>-19.2)[...,None],mix2,ONE*(1-t1)+mix2*t1); kn=(ok&(b>-19.3))|(K1&(b<-19.2))
# into the sunlit strip: from 18.3 on the video rules
wv=(edge(b,18.45,19.7)*KM)[...,None]; wv=np.where((b>19.7)[...,None],1,wv); F=np.nan_to_num(L)*(1-wv)+SM*wv; np.savez(S+'s_MM.npz',A=F.astype(np.float16),K=kn|KM,lt=lt,eu=eu2); np.savez(S+'raw_left.npz',U=RU.astype(np.float16),O=T1.astype(np.float16),Lw=R2.astype(np.float16))
