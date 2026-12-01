"""Finite-field multiplications (including divisions) per decoded information bit, counted on our implementation
(Gao decoders, qgrs.py), averaged over received words r = c + e with c a random codeword and e drawn from the
binary-image channel at the SNR where the FER of the MDS code is about 1e-4 (error-free words included).
Compares Algorithm 2, MSS-MLD (all q^m+1 decodings) and bounded-distance decoding of GRS_{n,k}."""
import csv, numpy as np
from qgrs import QGRS, make_codes, deg
from fer_exact import pbit
CNT=[0]
class CQ(QGRS):
    def mul(self,a,b):
        if a and b: CNT[0]+=1
        return super().mul(a,b)
    def pmul(self,a,b):
        CNT[0]+=sum(1 for x in a if x)*sum(1 for y in b if y); return super().pmul(a,b)
    def pdivmod(self,a,b):
        da,db=deg(a),deg(b)
        if da>=db>=0: CNT[0]+=(da-db+1)*(db+2)
        return super().pdivmod(a,b)
    def interp(self,r):
        CNT[0]+=sum(1 for x in r if x)*self.n; return super().interp(r)
def alg2(C,r):
    k=C.k; g1=C.interp(r); F=C.gao(g1,k+1)
    if F is not None and C.member(F): C.ev(F); return 1
    best=None
    for mu in range(C.q):
        gm=g1[:]
        if mu:
            for j,c in enumerate(C.h):
                if c: gm[j]^=C.mul(mu,c)
        P=C.gao(gm,k-1)
        if P is not None:
            c=C.ev(P)
            if mu: c=[x^C.mul(mu,y) for x,y in zip(c,C.hvec)]
    return C.q+1
def grs(C,r):
    f=C.gao(C.interp(r),C.k)
    if f is not None: C.ev(f)
def run(C,ch,eb,N=4000,seed=7):
    rng=np.random.default_rng(seed); n,m,q=C.n,C.F.m,C.q; p=pbit(ch,C.k/n,eb)
    s={"alg2":0,"mss":0,"grs":0,"nu":0}
    for _ in range(N):
        bits=rng.random((n,m))<p; e=[int(sum(int(b)<<j for j,b in enumerate(row))) for row in bits]
        c=C.encode([int(x) for x in rng.integers(0,q,C.k)]); r=[a^b for a,b in zip(c,e)]
        CNT[0]=0; s["nu"]+=alg2(C,r); s["alg2"]+=CNT[0]
        CNT[0]=0; C.decode_both(r); s["mss"]+=CNT[0]
        CNT[0]=0; grs(C,r); s["grs"]+=CNT[0]
    return {kk:v/N for kk,v in s.items()}
if __name__=="__main__":
    codes=make_codes()
    print(f"{'code':10s} {'ch':8s} {'dB':>3s} {'E[nu]':>6s} {'Alg2':>8s} {'MSS-MLD':>8s} {'GRS_nk':>7s}  (mults per info bit)")
    for name,pts in [("7_5_MDS",{"AWGN":9,"Rayleigh":27}),("8_4_MDS",{"AWGN":9,"Rayleigh":24}),("16_12_MDS",{"AWGN":8,"Rayleigh":24})]:
        F,al,v,k,g,_=codes[name]; C=CQ(F,al,v,k,g); bits=k*F.m
        for ch,eb in pts.items():
            s=run(C,ch,eb)
            print(f"{name:10s} {ch:8s} {eb:3d} {s['nu']:6.3f} {s['alg2']/bits:8.1f} {s['mss']/bits:8.1f} {s['grs']/bits:7.1f}")
