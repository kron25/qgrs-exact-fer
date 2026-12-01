"""Exact SNR gains of the MDS code over (a) the NMDS code simulated in Section VIII (gamma=1) and
(b) the NMDS code with min N_gamma and smallest binary-image tie term (bit-level refinement)."""
from qgrs import QGRS, make_codes
from fer_exact import tie_table, fer_exact, pbit
from alg1 import alg1
def solve(C,M,ch,T):
    lo,hi=-5.0,70.0
    for _ in range(60):
        mid=(lo+hi)/2; t,ti=fer_exact(C,pbit(ch,C.k/C.n,mid),M)
        lo,hi=(mid,hi) if t+ti>T else (lo,mid)
    return hi
codes=make_codes()
for base in ["8_4","16_12","7_5"]:
    F,al,v,k,g,_=codes[base+"_MDS"]; N=alg1(F,al,k); n=len(al)
    nmin=min(x for x in N if x>0); cand=[x for x in range(F.q) if N[x]==nmin]
    CM=QGRS(F,al,v,k,g)
    Ms={x:(QGRS(F,al,v,k,x),) for x in cand}
    Ms={x:(c[0],tie_table(c[0])) for x,c in Ms.items()}
    def K(x):
        return sum(1 for e in Ms[x][1] if all(bin(val).count("1")==1 for _,val in e))
    Ks={x:K(x) for x in cand}
    best=min(cand,key=lambda x:(Ks[x],fer_exact(Ms[x][0],1e-3,Ms[x][1])[1]))
    simg=1 if 1 in cand else cand[0]
    print(f"({n},{k}) F{F.q}: min N={nmin}, {len(cand)} NMDS codes; K_gamma values {sorted(set(Ks.values()))}; simulated gamma={simg} K={Ks[simg]}; best gamma={best} K={Ks[best]}")
    for ch in ["AWGN","Rayleigh"]:
        line=[]
        for T in [1e-3,1e-4,1e-5,1e-6]:
            a=solve(CM,{},ch,T); b1=solve(*Ms[simg],ch,T); b2=solve(*Ms[best],ch,T)
            line.append(f"{T:.0e}: {b1-a:.2f}/{b2-a:.2f}")
        print(f"   {ch:8s} gain vs simulated/best NMDS  "+"  ".join(line))
