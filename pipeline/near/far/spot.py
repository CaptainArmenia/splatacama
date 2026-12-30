"""OPEN=1 spot.py <scene> <e,n,u> <half size m> <out.jpg> [most] [names,to,leave]   one place in every photo that has it in its picture, full size, nearest first: cross on the place, name, distance, and what the measured depth says there (in front of it, at it, or past it)"""
import sys, os; sys.path.insert(0,'tools'); import numpy as np, cv2; from concurrent.futures import ThreadPoolExecutor; from shore_lib import Shore
s,p,h,out=sys.argv[1:5]; n=int(sys.argv[5]) if len(sys.argv)>5 else 12; no=set((sys.argv[6] if len(sys.argv)>6 else '').split(',')); E=Shore(s); p=np.array([float(x) for x in p.split(',')]); h=float(h); L=[]
for i,nm in enumerate(E.names):
    x=(p-E.C[i])@E.R[i].T
    if x[2]<3 or nm[4:8] in no: continue
    u,v=x[0]/x[2]*E.F+E.W/2,x[1]/x[2]*E.F+E.H/2
    if 8<u<E.W-8 and 8<v<E.H-8: L.append((x[2],i,u,v))
if os.environ.get('OPEN'):          # OPEN=1: only the photos in which nothing measured stands before it
    def free(q):
        d,i,u,v=q; z=E.depths([i])[i][int(v),int(u)] if i in E.have else 0; return not (E.mask(i)[int(v),int(u)]==0 and 0<z<d*.96-.3)
    with ThreadPoolExecutor(6) as ex: L=[q for q,f in zip(L,ex.map(free,L)) if f]
L=sorted(L)[:n]
def one(q):
    d,i,u,v=q; fx,fy,ox,oy,k1,k2,p1,p2=E.c['orig'][i]; im=cv2.imread(os.path.join(str(E.c['photos']),E.names[i])); r=h/d; g=(np.arange(400)+.5)/200-1; X,Y=np.meshgrid((u-E.W/2)/E.F+g*r,(v-E.H/2)/E.F+g*r); r2=X*X+Y*Y; rad=1+k1*r2+k2*r2*r2; U=fx*(X*rad+2*p1*X*Y+p2*(r2+2*X*X))+ox; V=fy*(Y*rad+p1*(r2+2*Y*Y)+2*p2*X*Y)+oy; c=cv2.remap(im,(U-.5).astype(np.float32),(V-.5).astype(np.float32),cv2.INTER_AREA if False else cv2.INTER_LINEAR); t='no depth'
    if i in E.have:
        z=E.depths([i])[i][int(v),int(u)]; m=E.mask(i)[int(v),int(u)]; t={1:'sky',2:'water'}.get(int(m),'no depth' if z<=0 else 'at it' if abs(z-d)<.02*d else f'{z-d:+.1f} m')
    cv2.drawMarker(c,(200,200),(0,0,255),cv2.MARKER_CROSS,22,1); a=E.C[i]
    for k,l in enumerate((f'{E.names[i][4:8]} {d:.0f} m {t}',f'from {a[0]:.0f},{a[1]:.0f},{a[2]:.0f}')): cv2.putText(c,l,(6,20+20*k),0,.55,(0,0,0),4); cv2.putText(c,l,(6,20+20*k),0,.55,(255,255,255),1)
    return c
with ThreadPoolExecutor(4) as ex: C=list(ex.map(one,L))
C+=[np.zeros((400,400,3),np.uint8)]*(-len(C)%6); cv2.imwrite(out,np.vstack([np.hstack(C[k:k+6]) for k in range(0,len(C),6)]),[1,88]); print(len(L),'photos')
