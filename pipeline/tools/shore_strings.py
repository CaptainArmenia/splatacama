"""shore_strings.py <scene>=<version> ...   strings and flat sheets of evenly coloured splats over the water, longest lonely one first: filler that closed a surf rock's hidden side along one line of sight. 10 s a scene, under 1 GB
Ordinary dark rocks are listed too: look at each from 20 m up on the page before believing it. "of it alone" = metres of it with nothing else within 60 cm. The horn at Pircas de Amaro (live v4) shows as 8.2 m alone, .9 m wide. Pircas de Amaro, 28 Dec 2026."""
import sys, json, math; import os; os.chdir(os.path.dirname(os.path.abspath(__file__))+'/..'); sys.path.insert(0,'tools'); import numpy as np, visitor
from shore_lib import Land
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
for a in sys.argv[1:]:
    sc,ver=a.split('='); cfg=json.load(open('scenes.json'))[sc]; site=visitor.site(sc); L=Land('env2/app',f'{site}_land_{ver}'); k=.8/cfg['diameter']; h=math.radians(cfg['heading']); Rv=np.array([[math.cos(h),0,math.sin(h)],[0,1,0],[-math.sin(h),0,math.cos(h)]])@np.array([[1,0,0],[0,0,-1],[0,1,0]])
    b=np.memmap(f'env2/app/{site}_land_{ver}.splat',np.uint8,'r').reshape(-1,32); P=(np.frombuffer(b[:,:12].tobytes(),np.float32).reshape(-1,3)/k@Rv).astype(np.float32); r=np.hypot(P[:,0],P[:,1]); i=np.flatnonzero((r>15)&(r<300)); P=P[i]; r=r[i]
    c=np.round((np.arctan2(P[:,0],P[:,1])/2/np.pi%1)*L.cols).astype(int)%L.cols; o=np.argsort(c,kind='stable'); st=np.searchsorted(c[o],np.arange(L.cols+1)); Zg,W=np.empty(len(P)),np.empty(len(P))
    for u in range(L.cols):
        m=o[st[u]:st[u+1]]
        if len(m): Zg[m]=np.interp(r[m],L.R[:,u],L.Z[:,u]); W[m]=np.interp(r[m],L.R[:,u],L.wet[:,u].astype(float))
    H=P[:,2]-Zg; m=(W>.9)&(H>.12)&(H<6); i,P,H=i[m],P[m],H[m]; C=b[i][:,24:28].astype(float); t=cKDTree(P); d,n=t.query(P,9,workers=4); dev=np.abs(C[n][:,:,:3]-np.median(C[n][:,:,:3],1)[:,None]).mean((1,2)); even=(dev<5.5)&(d[:,-1]<1.3)
    j=np.flatnonzero(even); print(f'\n{sc} {ver}: {len(P):,} splats over water, evenly coloured {len(j):,}')
    if sc=='pirca2-05-c3': q=(P[:,0]>-30)&(P[:,0]<-26)&(P[:,1]>131)&(P[:,1]<148.6)&(P[:,2]<-1.2); print('   the known horn:',q.sum(),'splats, colour unevenness',np.percentile(dev[q],[10,50,90]).round(1) if q.any() else '','against all',np.percentile(dev,[10,50,90]).round(1),'neighbours within',np.percentile(d[q,-1],[10,50,90]).round(2) if q.any() else '')
    if not len(j): continue
    e=cKDTree(P[j]).query_pairs(.9,output_type='ndarray'); g=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(j),)*2),directed=False)[1]; R=[]
    for u in np.flatnonzero(np.bincount(g)>=22):
        q=P[j[g==u]]; v=np.linalg.svd(q-q.mean(0),full_matrices=False)[2]; s=np.ptp((q-q.mean(0))@v.T,0); mem=np.zeros(len(P),bool); mem[j[g==u]]=1; alone=np.mean([(~mem[x]).sum()<3 for x in t.query_ball_point(q,.6)]); R.append((alone*s[0],len(q),s,q.mean(0),np.median(H[j[g==u]]),np.median(C[j[g==u],:3],0),alone))
    for l,n_,s,m_,h_,c_,al in sorted(R,key=lambda x:-x[0])[:7]:
        if l>1.5: print(f'   {l:.1f} m of it alone; {n_:5d} splats, {s[0]:.1f} x {s[1]:.1f} x {s[2]:.1f} m at {m_.round(1)}, {np.hypot(*m_[:2]):.0f} m off, {h_:.1f} m over the water, colour {c_.astype(int)}')
