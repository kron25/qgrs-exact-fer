"""Section VII simulations: Algorithm 2 over scrambled Gray-QAM (one code symbol per QAM symbol) on AWGN and
Rayleigh (one CN(0,1) coefficient per QAM symbol, perfect CSI), unscrambled QAM, and BPSK block fading.
Stopping rule: 200 frame errors or MAXFR frames. Writes sim7_results.csv."""
import numpy as np, csv, sys, time, zlib
from multiprocessing import Pool
from qgrs import QGRS
from sec7_codes import codes7
from modfade import qam_channel, bpsk_block_channel, alg2_decode
MAXFE=200
def run(job):
    kind,name,ch,L,eb,scr=job
    F,al,v,k,g=codes7()[name]; C=QGRS(F,al,v,k,g); n,q,m=C.n,C.q,F.m; R=k/n
    seed=zlib.crc32(repr((kind,name,ch,L,eb,scr)).encode()); rng=np.random.default_rng(seed)
    MUL=np.array([[F.mul(a,b) for b in range(q)] for a in range(q)],dtype=np.int64); Gs=np.array(C.Gsys,dtype=np.int64)
    maxfr=10**6 if q<64 else 4*10**5
    fr=fe=dec=0; B=2000; t0=time.time()
    while fe<MAXFE and fr<maxfr:
        msg=rng.integers(0,q,size=(B,k)); cw=np.zeros((B,n),dtype=np.int64)
        for j in range(k): cw^=MUL[msg[:,j][:,None],Gs[j][None,:]]
        if kind=="qam": rx=qam_channel(cw,m,m*R*10**(eb/10),ch=="Rayleigh",rng,scramble=scr)
        else: rx,_=bpsk_block_channel(cw,m,R*10**(eb/10),L,rng)
        bad=np.nonzero((rx!=cw).any(axis=1))[0]
        for b in bad:
            dec+=1; c=alg2_decode(C,[int(x) for x in rx[b]])
            if c is None or c!=[int(x) for x in cw[b]]: fe+=1
        fr+=B
        if B<20000 and fe<20: B=min(20000,B*2)
    return dict(kind=kind,code=name,channel=ch,L=L,ebn0=eb,scramble=int(scr),frames=fr,fe=fe,decoded=dec,secs=round(time.time()-t0,1))
if __name__=="__main__":
    jobs=[]
    for name,m in [("8_4",4),("32_28",6)]:
        for kd in ["MDS","NMDS"]:
            aw=range(0,15,2) if m==4 else range(6,21,2); ry=range(0,41,5) if m==4 else range(10,46,5)
            jobs+=[("qam",f"{name}_{kd}","AWGN",0,e,True) for e in aw]
            jobs+=[("qam",f"{name}_{kd}","Rayleigh",0,e,True) for e in ry]
            if name=="8_4": jobs+=[("qam",f"{name}_{kd}","AWGN",0,e,False) for e in aw]
    for kd in ["MDS","NMDS"]:
        for L in [4,8,16]:
            jobs+=[("block",f"16_12_{kd}","Rayleigh",L,e,True) for e in range(0,41,5)]
    jobs.sort(key=lambda j:("32_28" in j[1], j[4]))   # cheap first
    with Pool(2) as P:
        with open("sim7_results.csv","w",newline="") as f:
            wr=None
            for r in P.imap_unordered(run,jobs):
                if wr is None: wr=csv.DictWriter(f,fieldnames=list(r)); wr.writeheader()
                wr.writerow(r); f.flush(); print(r,flush=True)
