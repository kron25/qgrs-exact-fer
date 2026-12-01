"""Validation simulations for the longer codes (BPSK binary image, AWGN / per-bit Rayleigh, hard decisions,
Algorithm 2), refined NMDS codes of Algorithm 3. 200 frame errors or MAXFR frames."""
import numpy as np, csv, zlib, time
from multiprocessing import Pool
from qgrs import QGRS
from longcodes import code_sets, pbit
from modfade import alg2_decode
JOBS=[("28_24","b^10","AWGN",e) for e in (7,8,9)]+[("28_24","b^10","Rayleigh",e) for e in (20,25,30)]+\
     [("60_56","b^62","AWGN",e) for e in (7,8)]+[("60_56","b^62","Rayleigh",e) for e in (25,30)]
def run(job):
    name,gname,ch,eb=job; F,al,k=code_sets()[name]; g=[x for x in range(F.q) if F.name(x)==gname][0]
    C=QGRS(F,al,[1]*len(al),k,g); n,q,m=C.n,C.q,F.m; R=k/n
    rng=np.random.default_rng(zlib.crc32(repr(job).encode()))
    MUL=np.array([[F.mul(a,b) for b in range(q)] for a in range(q)],dtype=np.int64); Gs=np.array(C.Gsys,dtype=np.int64)
    sig=np.sqrt(1/(2*R*10**(eb/10))); fr=fe=0; B=2000; maxfr=4*10**5; t0=time.time(); sh=np.arange(m)
    while fe<200 and fr<maxfr:
        msg=rng.integers(0,q,size=(B,k)); cw=np.zeros((B,n),dtype=np.int64)
        for j in range(k): cw^=MUL[msg[:,j][:,None],Gs[j][None,:]]
        x=1-2.0*((cw[:,:,None]>>sh)&1)
        if ch=="AWGN": hard=(x+sig*rng.standard_normal(x.shape)<0)
        else:
            h=(rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape))/np.sqrt(2)
            y=h*x+sig*(rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape)); hard=np.real(np.conj(h)*y)<0
        rx=(hard.astype(np.int64)<<sh).sum(2)
        for b in np.nonzero((rx!=cw).any(1))[0]:
            c=alg2_decode(C,[int(v) for v in rx[b]])
            if c is None or c!=[int(v) for v in cw[b]]: fe+=1
        fr+=B
        if fe<20: B=min(20000,B*2)
    return dict(code=name,gamma=gname,channel=ch,ebn0=eb,frames=fr,fe=fe,secs=round(time.time()-t0))
if __name__=="__main__":
    with Pool(2) as P, open("simlong.csv","w",newline="") as f:
        wr=None
        for r in P.imap_unordered(run,JOBS):
            if wr is None: wr=csv.DictWriter(f,fieldnames=list(r)); wr.writeheader()
            wr.writerow(r); f.flush(); print(r,flush=True)
