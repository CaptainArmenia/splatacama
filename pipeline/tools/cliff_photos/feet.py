"""feet.py <work> <mono dir> <name> <known points .npz> <out .npz> [sea level]   adds the places where rocks meet the open sea: there the distance follows from the height above the water"""
import sys; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *
W0,M,n,wf,out=sys.argv[1:6]; SEA=float(sys.argv[6]) if len(sys.argv)>6 else -3.0; z=np.load(f'{M}/{n}.npz'); R,C,f,ok=z['R'],z['C'],float(z['f']),z['ok']; im=cv2.imread(f'{M}/{n}.png'); h,w=ok.shape; D=dirs(R,f,w,h); wet=water(None,n,D,im)&ok; nl,lab,st,_=cv2.connectedComponentsWithStats(wet.astype(np.uint8),connectivity=4); big=np.isin(lab,[i for i in range(1,nl) if st[i,4]>2500]); rock=ok&~wet; el=np.degrees(np.arcsin(D[...,2])); P=[]; px=[]
for x in range(2,w-2):
    r,b=rock[:,x],big[:,x]; y=np.flatnonzero(r[:-1]&~r[1:])          # last rock pixel above water
    for q in y:
        if q<8 or q>h-8 or el[q,x]>-1.2: continue
        if r[q-6:q+1].all() and b[q+2:q+6].all(): d=D[q+1,x]; t=(SEA-C[2])/d[2]; P.append(C+d*t); px.append((x,q))
P=np.array(P); r=np.linalg.norm(P-C,axis=1); print(f'{len(P)} feet; distances',np.percentile(r,[2,25,50,75,98]).round(0)); N=C-P; N/=np.linalg.norm(N,axis=1,keepdims=True)
v=np.load(wf); q=dict(p=np.concatenate([v['p'],np.repeat(P,4,0)]).astype(np.float32),n=np.concatenate([v['n'],np.repeat(N,4,0)]).astype(np.float32),firm=np.r_[v['firm'],np.ones(4*len(P),bool)]); np.savez(out,**q)
o=im.copy(); o[wet]=(o[wet]*.6+[90,40,0]).clip(0,255); [cv2.circle(o,p,1,(0,0,255),-1) for p in px]; cv2.imwrite(out.replace('.npz','.jpg'),o)
