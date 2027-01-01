"""The photos over each layer's own surface (w<layer>/), and the film's frames over a surface 25 km off, for the farthest mountains (w/far_*)"""
from warp import *
LD={l:np.load(S+f'l_{l}.npz')['D'] for l in ('M','F2','F1')}; FAR=np.full(LD['M'].shape,25000.)
JOBS=[('wM',n,LD['M']) for n in ('0233','0234','0267','0269')]+[('wF2',n,LD['F2']) for n in ('0267','0268','0269')]+[('wF1',n,LD['F1']) for n in ('0233','0234')]+[('far',n,FAR) for n in ('f045','f053','f061','f067','f073','f080','f088')]
def one(a): to,n,D=a; q,ok=see(n,D=D); cv2.imwrite(S+(f'w/far_{n}.png' if to=='far' else f'{to}/{n}.png'),np.dstack([q,(ok*255).astype(np.uint8)])); return n
with ThreadPoolExecutor(5) as ex: print(list(ex.map(one,JOBS)))
