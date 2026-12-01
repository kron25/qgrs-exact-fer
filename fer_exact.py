"""Exact FER of Algorithm 2 (= MSS-MLD) for Q-GRS codes with n-k even, hard-decision binary image
(polynomial basis), i.i.d. bit errors with probability p:
  FER = Pr{wt(e) > rho} + P_tie,  rho = (n-k)/2,
  P_tie = sum over e of weight rho that agree with some weight-(n-k) codeword w on supp(e) of Pr(e) M(e)/(M(e)+1)
(P_tie = 0 for MDS codes). Compared with the Monte-Carlo results of Section VIII (results.csv)."""
import itertools, csv, numpy as np
from math import comb, erfc, sqrt
from collections import defaultdict
from qgrs import QGRS, make_codes
def Qf(x): return 0.5*erfc(x/sqrt(2))
def pbit(ch, R, ebn0):
    g = R*10**(ebn0/10)
    return Qf(sqrt(2*g)) if ch=="AWGN" else 0.5*(1-sqrt(g/(1+g)))
def minwt_words(C):
    """all codewords of weight n-k in C_gamma: lambda*ev(pi_S), |S|=k, sigma(S)=gamma (char 2)"""
    F=C.F; out=[]
    for S in itertools.combinations(range(C.n), C.k):
        s=0
        for i in S: s^=C.alpha[i]
        if s!=C.gamma: continue
        pi=[1]
        for i in S: pi=C.pmul(pi,[C.alpha[i],1])
        base=C.ev(pi)
        for lam in range(1,F.q):
            out.append(tuple(F.mul(lam,x) for x in base))
    return out
def tie_table(C):
    """dict: e (as tuple of (pos,val)) -> M(e)"""
    rho=(C.n-C.k)//2; M=defaultdict(int)
    for w in minwt_words(C):
        supp=[i for i,x in enumerate(w) if x]
        for P in itertools.combinations(supp, rho):
            M[tuple((i,w[i]) for i in P)]+=1
    return M
def fer_exact(C, p, M):
    n,k,m=C.n,C.k,C.F.m; rho=(n-k)//2
    ps=1-(1-p)**m
    tail=sum(comb(n,w)*ps**w*(1-ps)**(n-w) for w in range(rho+1,n+1))
    r=p/(1-p); base=(1-p)**(m*n); tie=0.0
    for e,mm in M.items():
        tie+=base*np.prod([r**bin(v).count("1") for _,v in e])*mm/(mm+1)
    return tail, tie
if __name__=='__main__':
    codes=make_codes(); rows=list(csv.DictReader(open("results.csv")))
    tabs={}
    for name,(F,al,v,k,g,Ng) in codes.items():
        C=QGRS(F,al,v,k,g); M=tie_table(C); tabs[name]=(C,M)
        hist=defaultdict(int)
        for mm in M.values(): hist[mm]+=1
        print(f"{name}: N_gamma={Ng}, |A_(n-k)|={len(minwt_words(C))}, ambiguous patterns by M: {dict(hist)}")
    print()
    print(f"{'code':10s} {'ch':8s} {'dB':>3s} {'FE':>5s} {'FER_sim':>10s} {'FER_exact':>10s} {'tail':>10s} {'tie':>10s} {'ratio':>6s}")
    for r in rows:
        C,M=tabs[r["code"]]; fr=int(r["frames"]); fe=int(r["fe_alg2"])
        p=pbit(r["channel"],C.k/C.n,float(r["ebn0"])); tail,tie=fer_exact(C,p,M)
        if fe>=10:
            print(f"{r['code']:10s} {r['channel']:8s} {r['ebn0']:>3s} {fe:5d} {fe/fr:10.3e} {tail+tie:10.3e} {tail:10.3e} {tie:10.3e} {fe/fr/(tail+tie):6.3f}")
    # GRS_{n,k} with BDD radius (n-k)/2: exact FER = tail
    print("\nGRS_{n,k} reference (BDD): exact FER = Pr{wt>(n-k)/2}")
    for r in csv.DictReader(open("grs_results.csv")):
        n,k,m=int(r["n"]),int(r["k"]),int(r["m"]); fr=int(r["frames"]); fe=int(r["fe"])
        if fe<10: continue
        p=pbit(r["channel"],k/n,float(r["ebn0"])); ps=1-(1-p)**m; rho=(n-k)//2
        tail=sum(comb(n,w)*ps**w*(1-ps)**(n-w) for w in range(rho+1,n+1))
        print(f"{r['code']:10s} {r['channel']:8s} {r['ebn0']:>3s} {fe:5d} {fe/fr:10.3e} {tail:10.3e} ratio {fe/fr/tail:6.3f}")
