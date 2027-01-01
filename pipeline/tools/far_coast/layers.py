"""Each layer's own distances over the strip (main M, promontory F2, bank F1), from the elevation data; l_<name>.npz"""
from warp import *
from scipy.ndimage import gaussian_filter, median_filter, gaussian_filter1d
b,e=grid(*BOX); H,W=b.shape; B=b[0]; C=toL(V0); d=dirs(b,e).reshape(-1,3); sea=np.where(e<-.12,(C[2]-SEA)/np.maximum(np.tan(np.radians(-e)),1e-9),np.inf)
ramp=lambda x,a,c:np.clip((x-a)/(c-a),0,1)
def met(lo):          # first land met farther off than lo (by column); over the crest the crest's own distance, evened out
    t=np.exp(np.linspace(np.log(200),np.log(15000),1100)); D=np.full((H,W),np.nan,np.float32); tc=np.zeros(W); ac=np.zeros(W)
    for x in range(W):
        s,co=np.sin(B[x]*D2),np.cos(B[x]*D2); u=t[t>=lo[x]]; z=dem(C[0]+u*s,C[1]+u*co)+2.; land=z>SEA+3.5-(u**2)/(2*RE); a=np.where(land,np.degrees(np.arctan2(z-C[2],u)),-9.); m=np.maximum.accumulate(a); ev=e[:,x]; k=np.searchsorted(m,ev); ok=k<len(u); D[ok,x]=u[np.minimum(k[ok],len(u)-1)]; j=int(a.argmax()); tc[x]=u[j] if a[j]>-5 else np.nan; ac[x]=a[j]
    return D,tc,ac
def even(D,tc,ac):          # columns' sky part from the evened crest
    k=np.flatnonzero(np.isfinite(tc)); t2=np.interp(np.arange(W),k,median_filter(tc[k],121,mode='nearest')); t2=np.exp(gaussian_filter1d(np.log(t2),40)); D=D.copy()
    for x in range(W):
        y=np.flatnonzero(np.isfinite(D[:,x])); n=y[0] if len(y) else H; v=np.median(D[n:n+3,x]) if n<H-3 else t2[x]; up=np.arange(n,0,-1); D[:n,x]=np.exp(np.log(t2[x])+(np.log(v)-np.log(t2[x]))*np.exp(-up/6.))
    return D
if __name__=='__main__':
    lo=np.full(W,300.); lo=np.where((B>12)&(B<=36),1150-850*ramp(B,29,33.5),lo); lo=np.where(B>50,300+450*ramp(B,50,55),lo); D,tc,ac=met(lo); k=(B>15.5)&(B<20.3); tc[k]=np.interp(B[k],[15.5,20.3],[4500,3900]); D[(e>ac[None]-.13)&k[None]]=np.nan; M=even(D,tc,ac); M=np.exp(gaussian_filter(np.log(M),(2,40))); M=np.minimum(M,np.where((lo[None]>350)&(sea<lo[None]),np.inf,sea)); np.savez(S+'l_M.npz',D=M.astype(np.float32),tc=tc,ac=ac,lo=lo)
    F2,_,_=met(np.full(W,300.)); F2=np.where(np.isfinite(F2),np.minimum(F2,1150.),1150.); F2=np.minimum(F2,sea); F2=np.exp(gaussian_filter(np.log(F2),(1.5,6))); np.savez(S+'l_F2.npz',D=F2.astype(np.float32))
    F1,_,_=met(np.where(B>68,300+60*ramp(B,68,80),300.)); F1=np.where(np.isfinite(F1),F1,600.); F1=np.clip(np.minimum(F1,sea),250,620); F1=np.exp(gaussian_filter(np.log(F1),(1.5,8))); np.savez(S+'l_F1.npz',D=F1.astype(np.float32))
    for n,D in (('M',M),('F2',F2),('F1',F1)): print(n,[(v,D[[int((BOX[3]-h)*40) for h in (-1.6,-1,-.4,.2,.8,1.4,2,2.6)],int((v+84)*40)].round().astype(int).tolist()) for v in (-20,-5,5,16,20,24,28,32,36,44,52,56,64,72,80,88,95)])
