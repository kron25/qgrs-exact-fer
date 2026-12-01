"""Exact fallback probability of Algorithm 2.
P_fb = Pr{wt(e) > tau} - sum_{w in C_gamma, w != 0} Pr{d(e,w) <= tau},  tau = floor((n-k-1)/2).
(a) q^m-ary symmetric channel: closed form from the weight distribution of C_gamma (Theorem 1);
(b) binary-image channel: exact by enumerating all codewords (small codes only).
Compared with the simulated fallback frequency (column fb of results.csv)."""
import csv, itertools, numpy as np
from math import comb
from qgrs import QGRS, make_codes
from fer_exact import pbit
from wd_check import wd_mds, wd_nmds
def ball_qsc(n,Q,u,tau,ps):
    """Pr{d(e,w)<=tau} on the Q-SC for a fixed w of weight u."""
    a_=ps/(Q-1); tot=0.0
    for a in range(u+1):            # agree (same nonzero value) on a support positions
        for b in range(u-a+1):      # differ, nonzero, on b support positions
            c=u-a-b                 # zero on c support positions
            for e in range(n-u+1):  # nonzero outside the support
                s=b+c+e
                if s>tau: continue
                h=a+b+e
                tot+=comb(u,a)*comb(u-a,b)*(Q-2)**b*comb(n-u,e)*(Q-1)**e*a_**h*(1-ps)**(n-h)
    return tot
def pfb_qsc(n,k,Q,A,ps):
    tau=(n-k-1)//2
    tail=sum(comb(n,w)*ps**w*(1-ps)**(n-w) for w in range(tau+1,n+1))
    mis=sum(A[u]*ball_qsc(n,Q,u,tau,ps) for u in range(1,n+1) if A[u])
    return tail,mis
def pfb_binimg(C,p,cws):
    n,k,m=C.n,C.k,C.F.m; tau=(n-k-1)//2
    ps=1-(1-p)**m
    P=np.array([p**bin(a).count("1")*(1-p)**(m-bin(a).count("1")) for a in range(C.F.q)])
    tail=sum(comb(n,w)*ps**w*(1-ps)**(n-w) for w in range(tau+1,n+1))
    pr=P[cws]                       # (N,n)
    full=pr.prod(1)
    if tau==0: mis=full.sum()
    else:
        assert tau==1
        mis=(full+sum(full/pr[:,j]*(1-pr[:,j]) for j in range(n))).sum()
    return tail,mis
def allcw(C):
    F=C.F; Q=F.q
    MUL=np.array([[F.mul(a,b) for b in range(Q)] for a in range(Q)],dtype=np.int64)
    G=np.array(C.G,dtype=np.int64); msgs=np.array(list(itertools.product(range(Q),repeat=C.k)),dtype=np.int64)[1:]
    cw=np.zeros((len(msgs),C.n),dtype=np.int64)
    for j in range(C.k): cw^=MUL[msgs[:,j][:,None],G[j][None,:]]
    return cw
if __name__=="__main__":
    codes=make_codes(); rows=list(csv.DictReader(open("results.csv")))
    print(f"{'code':10s} {'ch':8s} {'dB':>3s} {'fb_sim':>10s} {'bound':>10s} {'qSC':>10s} {'binimg':>10s} {'mis/bound':>9s}")
    for name in ["7_5_MDS","8_4_MDS","16_12_MDS"]:
        F,al,v,k,g,Ng=codes[name]; C=QGRS(F,al,v,k,g); n=C.n; Q=F.q
        A=wd_mds(n,k,Q) if Ng==0 else wd_nmds(n,k,Q,(Q-1)*Ng)
        cws=allcw(C) if Q**k<=70000 else None
        for r in rows:
            if r["code"]!=name: continue
            fr=int(r["frames"]); p=pbit(r["channel"],k/n,float(r["ebn0"])); ps=1-(1-p)**F.m
            t,mq=pfb_qsc(n,k,Q,A,ps)
            bi=pfb_binimg(C,p,cws) if cws is not None else (t,float('nan'))
            print(f"{name:10s} {r['channel']:8s} {r['ebn0']:>3s} {int(r['fb'])/fr:10.3e} {t:10.3e} {t-mq:10.3e} {bi[0]-bi[1]:10.3e} {mq/t:9.2e}")
