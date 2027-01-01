"""The painted far land behind the new layers goes down: flat on the sea at their foot, then under it -> a new _land.bin; nothing else in it changes"""
from mesh import *; import sys, json
S=__import__('os').environ.get('FAR_COAST','near/pirca2-11/far_coast')+'/'; V0=np.array([-.78,5.76,8.37]); ramp=lambda x,a,c:np.clip((x-a)/(c-a),0,1)
def first(m,c,b):          # the row from which this bearing's far land is the layers': after the last wide water, or 300 m and more out
    w,d=m['water'][:,c],m['d'][:,c]
    if -81<b<-58: k=np.flatnonzero(~w&(d>8000)&(d<11500)); return k[0] if len(k) else None
    cut=np.flatnonzero(np.diff(w.astype(int)))+1; s=[q for q in np.split(np.arange(len(w)),cut) if d[q[-1]]>240]; runs=[q for q in s if w[q[0]] and (d[q[-1]]/d[q[0]]>1.3 or d[q[-1]]-d[q[0]]>60) and d[q[0]]<3000 and d[q[-1]]<6500]
    if b<50:          # the nearest real land over there, not a flat speck in the water
        L_=[q for q in s if not w[q[0]] and d[q[0]]>500 and m['z'][q,c].max()>-2.5]
        if L_: return L_[0][0]
    if b<70.5 and runs: return runs[-1][-1]+1
    if 66<=b<71.5 and (w&(d>240)&(d<420)).any(): return int(np.flatnonzero(w&(d>240)&(d<420))[-1]+1)
    if b>=66: return int(np.searchsorted(d,300+60*ramp(b,68,80)+6))
    return None
def bearing(d,c):          # of a vertex, from the strips' own place
    t=c/COLS*2*np.pi; return np.degrees(np.arctan2(d*np.sin(t)-V0[0],d*np.cos(t)-V0[1]))
if __name__=='__main__':
    m=load('env2/app/pirca2-11_land_v3_land.bin'); z=m['z'].copy(); d,w=m['d'],m['water']; seaz=lambda r:-4.0-r**2/(2*6371000*1.15); R0=np.full(COLS,np.nan); out=[]
    wz=np.where(w&(d>20000)&(d<40000),m['z'],np.nan); print('far water against the curve:',np.nanmedian(wz-seaz(d)).round(1))
    for c in range(COLS):
        b=(c/COLS*360+180)%360-180
        if not (-81<b<-58 or -28<b<97): continue
        k=first(m,c,b)
        if k is None: continue
        r=d[k:,c]; bb=bearing(r,c); R0[c]=r[0]; land=~w[k:,c]; isle=b<-50
        if isle: new=seaz(r)-4.; f=(bb>-80.5)&(bb<-58.5)&(r<12500); f=f.astype(float)
        elif b<70.5: W=max(60.,.15*r[0]); again=(w[k:,c]&(r<20000)&(r>r[0]*1.05)).sum()>=2 and b<-8; new=seaz(r)-np.minimum(1.5+(r-r[0])*.02,4. if again else 60.); f=ramp(bb,-27.5,-27.)
        else: new=m['z'][k,c]-np.maximum(r-r[0],0)*.22-.3; f=1-ramp(bb,92.0,93.5)
        t=z[k:,c]; up=~land&(t>seaz(r)+.2)&(b<70.5); z[k:,c]=np.where((land|up)&(t>new),t+(new-t)*f,t)
    # at the far beach's end, old humps of wet sand in front of the new one
    q=open('moving_sea/pirca2-11/pirca2-11_sea_v1.bin','rb').read(); n_=int(np.frombuffer(q,np.uint32,2)[1]); nv_=int(np.frombuffer(q,np.uint32,1,8+n_)[0]); pl_=np.frombuffer(q,np.uint16,nv_*2,20+n_).reshape(-1,2); own=np.zeros(z.shape,bool); own[pl_[:,0].astype(int),pl_[:,1].astype(int)%COLS]=True; bc=(np.arange(COLS)/COLS*360+180)%360-180; hump=(bc[None]>68.7)&(bc[None]<72.3)&(d>256)&(d<352)&(z>-3.95)&(z<-.4)&~own&~w; z=np.where(hump,-4.3-(d-256)*.02,z); print('humps',int(hump.sum()))
    raw,ch=put(m,z); open(S+'land_v4.bin','wb').write(raw); m2=load(S+'land_v4.bin'); print('changed',int(ch.sum()),'of',ch.size,'; water changed',int((ch&w).sum()),'; nearest',float(d[ch].min()),'m; rows',np.flatnonzero(ch.any(1))[[0,-1]]); np.save(S+'r0.npy',R0)
    # the moving sea's own points
    q=open('moving_sea/pirca2-11/pirca2-11_sea_v1.bin','rb').read(); mark,n=np.frombuffer(q,np.uint32,2); at=8+n; nv,no,ns=np.frombuffer(q,np.uint32,3,at); at+=12; pl=np.frombuffer(q,np.uint16,nv*2,at).reshape(-1,2); at+=nv*(4+12+4+4+4); tri=np.frombuffer(q,np.uint16,(no+ns)*3,at).reshape(-1,3); rc=(pl[:,0].astype(int),pl[:,1].astype(int)%COLS); hit=ch[rc]; print('sea points',nv,'changed among them',int(hit.sum()),'farthest sea point',float(d[rc].max()),'farthest shore triangle',float(d[rc][tri[no:]].max()))
    if hit.any(): h=np.flatnonzero(hit); print('  ',[(round(float(d[rc[0][i],rc[1][i]])),round(float(((rc[1][i]/COLS*360+180)%360)-180),1),bool(w[rc[0][i],rc[1][i]]),round(float(m['z'][rc[0][i],rc[1][i]]),1)) for i in h[::max(1,len(h)//24)]])
    print('r0:',[(b,None if not np.isfinite(R0[int(round(b/360*COLS))%COLS]) else round(float(R0[int(round(b/360*COLS))%COLS]))) for b in (-78,-70,-62,-26,-24,-20,-14,-8,-4,0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,70,72,76,80,90)])
