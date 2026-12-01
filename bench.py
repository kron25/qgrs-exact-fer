"""Section VIII-E benchmarks: required Eb/N0 at FER 1e-4 (AWGN, exact), normal approximations (BSC with the
same hard decisions, and soft BI-AWGN) at the same binary length N = nm and K = km, and multiplications per
information bit (Algorithm 2, MSS-MLD, GRS_{n,k}) at that SNR."""
import numpy as np, json
from math import comb, log2, sqrt
from scipy.special import erfc, erfcinv
from qgrs import QGRS, make_codes
from sec7_codes import codes7
from longcodes import code_sets, subsets, tie_keys, fer, solve
import ops_count as oc
EPS=1e-4; Qinv=lambda e: sqrt(2)*erfcinv(2*e)
def na_bsc(N,K,eb_lo=0,eb_hi=15):
    R=K/N
    def ok(eb):
        p=0.5*erfc(sqrt(R*10**(eb/10))); C=1+p*log2(p)+(1-p)*log2(1-p); V=p*(1-p)*log2((1-p)/p)**2
        return N*C-sqrt(N*V)*Qinv(EPS)+0.5*log2(N)>=K
    lo,hi=eb_lo,eb_hi
    for _ in range(40):
        mid=(lo+hi)/2; lo,hi=(lo,mid) if ok(mid) else (mid,hi)
    return hi
x,w=np.polynomial.hermite.hermgauss(120)
def na_biawgn(N,K):
    R=K/N
    def ok(eb):
        s2=1/(2*R*10**(eb/10)); y=1+np.sqrt(2*s2)*x; i=1-np.log2(1+np.exp(-2*y/s2)); wt=w/np.sqrt(np.pi)
        C=(wt*i).sum(); V=(wt*i**2).sum()-C**2
        return N*C-sqrt(N*V)*Qinv(EPS)+0.5*log2(N)>=K
    lo,hi=-2,15
    for _ in range(40):
        mid=(lo+hi)/2; lo,hi=(lo,mid) if ok(mid) else (mid,hi)
    return hi
class CQ(oc.CQ): pass
def items():
    c=make_codes(); c7=codes7(); L=[]
    for nm in ["7_5_MDS","8_4_MDS","16_12_MDS"]:
        F,al,v,k,g,_=c[nm]; L.append((nm,F,al,v,k,g,None))
    F,al,v,k,g=c7["32_28_MDS"]; L.append(("32_28_MDS",F,al,v,k,g,None))
    for nm,gn in [("28_24","b^10"),("60_56","b^62")]:
        F,al,k=code_sets()[nm]; g=[x for x in range(F.q) if F.name(x)==gn][0]
        C=QGRS(F,al,[1]*len(al),k,g); L.append((nm+"_NMDS",F,al,[1]*len(al),k,g,tie_keys(C,subsets(F,al,k,g))))
    return L
if __name__=="__main__":
    out={}
    for nm,F,al,v,k,g,pat in items():
        C=QGRS(F,al,v,k,g); n,m=C.n,F.m; N,K=n*m,k*m
        req=solve(lambda e: fer(C,pat,"AWGN",e),EPS,0,20)
        CC=oc.CQ(F,al,v,k,g); s=oc.run(CC,"AWGN",req,N=1000 if n<40 else 300)
        out[nm]=dict(N=N,K=K,R=round(k/n,3),req=round(req,2),na_bsc=round(na_bsc(N,K),2),na_soft=round(na_biawgn(N,K),2),
                     Enu=round(s["nu"],3),alg2=round(s["alg2"]/K,1),mss=round(s["mss"]/K,1),grs=round(s["grs"]/K,1))
        print(nm,out[nm],flush=True)
    json.dump(out,open("bench.json","w"),indent=1)
