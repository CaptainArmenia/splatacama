"""The painted land's mesh (_land.bin) as numbers"""
import numpy as np
COLS,ROWS,INNER,NEAR,FAR,RISE,PH,EVEN=1024,240,9,.05,60000.,2.,166,192
def load(f):
    raw=open(f,'rb').read(); n=COLS*(INNER+ROWS+1); p=np.frombuffer(raw,np.uint16,n*2).reshape(-1,COLS,2).copy(); o=n*4; stand=np.frombuffer(raw,np.uint8,n,o).reshape(-1,COLS); photo=np.frombuffer(raw,np.uint8,n,o+n).reshape(-1,COLS); rough=np.frombuffer(raw,np.uint8,n,o+2*n).reshape(-1,COLS); cams=np.frombuffer(raw,np.int16,PH*3,o+3*n).reshape(-1,3); own=o+3*n+PH*6; row=np.frombuffer(raw,np.uint16,n,own).reshape(-1,COLS); j=np.frombuffer(raw,np.uint8,len(raw)-own-2*n,own+2*n).reshape(COLS,-1)
    d=NEAR*np.exp(p[...,0]*np.log(FAR/NEAR)/65535); z=(p[...,1]/65535-.5)*np.where(np.arange(len(p))[:,None]<INNER,40,RISE*d); return dict(raw=raw,p=p,d=d,z=z,stand=stand,photo=photo,rough=rough,cams=cams,row=row,joins=j,water=rough==255)
def put(m,z):          # the same file with other heights
    up=np.clip(np.round((z/np.where(np.arange(len(z))[:,None]<INNER,40,RISE*m['d'])+.5)*65535),0,65535).astype(np.uint16); p=m['p'].copy(); ch=np.abs(z-m['z'])>1e-9; p[...,1]=np.where(ch,up,p[...,1]); return p.tobytes()+m['raw'][p.nbytes:],ch
if __name__=='__main__':
    m=load('env2/app/pirca2-11_land_v3_land.bin'); print(len(m['raw']),m['d'].shape,m['joins'].shape)
    for b in (-79,-70,-62,-40,-27,-24,-20,-10,0,10,16,22,28,34,40,46,50,54,58,62,66,70,74,78,82,86,90,94,98,105):
        c=int(round(b/360*COLS))%COLS; w=m['water'][INNER:,c]; d=m['d'][INNER:,c]; z=m['z'][INNER:,c]; cut=np.flatnonzero(np.diff(w.astype(int)))+1; s=np.split(np.arange(len(w)),cut); print(b,' '.join(f"{'~' if w[q[0]] else 'L'}{d[q[0]]:.0f}-{d[q[-1]]:.0f}({z[q].min():.1f},{z[q].max():.1f};{len(q)})" for q in s if d[q[-1]]>45))
