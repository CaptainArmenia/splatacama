"""The cloudy 360 photo in sunlight: the change learnt where the sunlit strips show the same, near land and the far ridge apart -> s_P.npz (each stitched piece on its own, A_<piece>, K_<piece>)"""
from compose import *
def piece(n): q,ok,bo,eo=true(n,b,e); return lin(q/255.).astype(np.float32),cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0
seam3=lambda bo:np.interp(bo,[26,41,43,46,50,54,58,62,72],[3.3,2.9,2.15,1.6,1.5,1.35,.95,.5,.5])          # T3: below its hidden seam only (heights in L)
if __name__=='__main__':
    SM,SF,SB=[(lambda z:(z['A'].astype(np.float32),z['K']))(np.load(S+f's_{l}.npz')) for l in ('M','F2','F1')]
    G={n:piece(n) for n in ('T0','T1','T2L','T2U','T3')}; G['T3']=(G['T3'][0],G['T3'][1]&(e<seam3(b)))
    Xs,Ys,tag=[],[],[]
    for n,(r,mr),box in (('T2L',SM,(2.5,14,-.75,.6)),('T2L',SF,(15,25.6,-1.,1.3)),('T3',SF,(26.8,32.5,-1.,1.)),('T3',SM,(34.5,50,-1.1,2.8)),('T3',SB,(55,68,-1.2,1.)),('T2U',SM,(19.5,25.8,1.45,2.2))):
        x,y=pairs(*G[n],r,mr,box,sig=2.,step=2,win=41); k=np.random.default_rng(1).choice(len(x),min(len(x),7000),replace=False); Xs.append(x[k]); Ys.append(y[k]); tag.append((n,box)); print(n,box,len(x),'cloudy',np.median(x,0).round(3),'sunny',np.median(y,0).round(3),'correlation',np.corrcoef(np.log(x.mean(1)+.01),np.log(y.mean(1)+.01))[0,1].round(2))
    Kn,_=fit(np.concatenate(Xs[:5]),np.concatenate(Ys[:5]),ridge=3e-3); Kf,_=fit(np.concatenate([Xs[5],Xs[3][::3]]),np.concatenate([Ys[5],Ys[3][::3]]),ridge=3e-3)
    for x,y,t_ in zip(Xs,Ys,tag): print(t_,'near fit: left over',np.log2(apply(x,Kn)/y).mean(0).round(2),'spread',np.median(np.abs(np.log2(apply(x,Kn)/y)),0).round(2),'far fit',np.log2(apply(x,Kf)/y).mean(0).round(2))
    np.savez(S+'tone3.npz',Kn=Kn,Kf=Kf); out={}
    for n,(a,m) in G.items(): out['N_'+n]=apply(a,Kn).astype(np.float16); out['F_'+n]=apply(a,Kf).astype(np.float16); out['K_'+n]=m; out['R_'+n]=a.astype(np.float16)
    np.savez(S+'s_P.npz',**out)
