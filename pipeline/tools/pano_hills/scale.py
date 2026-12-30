# which rule puts the depth model's numbers to metres best? each piece tied only to the first scene's measured rock (as it must be); judged on the crest that the second scene measured, and on the measured rock's upper 6 degrees, hidden
import sys; sys.path.insert(0,sys.argv[1]); import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import lift
from lift import *; from tielib import crest,top

Tq=np.load(S+'/tie.npz')['q']; ce,cr,cb=crest(Tq); y=np.log(np.maximum(MZ,1e-3)); have=(MZ>0)&~sky; tp=np.where((MZ>0).any(0),(MZ>0).argmax(0),-1); rows=np.arange(H2)[:,None]; hid=(rows<tp[None]+6*ppd2)&(tp[None]>=0)
def rule(kind,x_,y_):          # x: log of the model's number along the ray; returns the function
    w=np.ones(len(x_)); X=np.exp(x_)
    if kind=='power': A=np.stack([x_,np.ones(len(x_))],1); f=lambda c,A:A@c; g=lambda x:np.stack([x,np.ones(x.shape)],-1)
    if kind=='line': A=np.stack([X,np.ones(len(x_))],1)
    if kind=='inverse': A=np.stack([1/X,np.ones(len(x_))],1)
    if kind=='factor': c=np.median(y_-x_); return lambda x:x+c,(1,c)
    tg={'power':y_,'line':np.exp(y_),'inverse':np.exp(-y_)}[kind]; rel={'power':np.ones(len(y_)),'line':np.exp(-y_),'inverse':np.exp(y_)}[kind]
    for _ in range(25): c=np.linalg.lstsq(A*(w*rel)[:,None],tg*w*rel,rcond=None)[0]; d=np.abs(tg-A@c)*rel; w=1/np.sqrt(np.maximum(d,.02))
    if kind=='power': return lambda x:c[0]*x+c[1],c
    if kind=='line': return lambda x:np.log(np.maximum(c[0]*np.exp(x)+c[1],3)),c
    return lambda x:-np.log(np.maximum(c[0]*np.exp(-x)+c[1],1/2000)),c
for kind in ('factor','power','line','inverse'):
    for sel in ('w','n','wn'):
        num=np.zeros((H2,W2)); den=num.copy(); num2=num.copy(); den2=num.copy(); C_=[]
        for n in R:
            if n[0] not in sel: continue
            r=R[n]; m=have&(r['w']>.05); m2=m&~hid
            if m.sum()<400 or m2.sum()<400: continue
            f,c=rule(kind,r['x'][m],y[m]); f2,_=rule(kind,r['x'][m2],y[m2]); C_.append(c); ok=r['w']>0; v=np.nan_to_num(r['x'])
            num+=np.where(ok,f(v)*r['w'],0); den+=r['w']; num2+=np.where(ok,f2(v)*r['w'],0); den2+=r['w']
        p=np.where(den>0,num/np.maximum(den,1e-9),np.nan); p2=np.where(den2>0,num2/np.maximum(den2,1e-9),np.nan); d=(p2-y)[have&hid&(b>95)&(b<205)]; q=[]
        for bb,ee,rr in zip(cb,ce,cr):
            t=top[int(bb*ppd2)]
            if np.isfinite(ee) and abs(ee-t)<.5 and (bb<156): x=int(bb*ppd2); yy=int((e1-t+.6)*ppd2); q.append((bb,np.exp(np.nanmedian(p[yy-2:yy+4,x-1:x+2]))/ (rr/np.cos(np.radians(ee)))))
        q=np.array(q); s_=[f'{np.median(q[(q[:,0]>=a)&(q[:,0]<c),1]):.2f}' if ((q[:,0]>=a)&(q[:,0]<c)).any() else '-' for a,c in ((128,135),(135,143),(143,150),(150,156))]; print(f'{kind:8s} {sel:3s} hidden rock off by {np.median(d)*100:+.1f}% (half within {np.median(np.abs(d))*100:.1f}%, nine of ten {np.percentile(np.abs(d),90)*100:.0f}%) | at the crest, share of the true distance, by bearing 128/135/143/150: {" ".join(s_)}')
