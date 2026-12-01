"""Check: weight distribution of every Q-GRS code C_gamma follows from N_gamma
(MDS formula if N_gamma=0, Dodunekov-Landjev NMDS formula with A_{n-k}=(Q-1)N_gamma otherwise)."""
import itertools, numpy as np
from math import comb
from gf import GF
from alg1 import alg1
from qgrs import QGRS
def wd_mds(n,k,Q):
    d=n-k+1; A=[0]*(n+1); A[0]=1
    for w in range(d,n+1):
        A[w]=comb(n,w)*sum((-1)**j*comb(w,j)*(Q**(w-d+1-j)-1) for j in range(w-d+1))
    return A
def wd_nmds(n,k,Q,Ank):
    A=[0]*(n+1); A[0]=1; A[n-k]=Ank
    for s in range(1,k+1):
        A[n-k+s]=comb(n,k-s)*sum((-1)**j*comb(n-k+s,j)*(Q**(s-j)-1) for j in range(s))+(-1)**s*comb(k,s)*Ank
    return A
def brute(C):
    F=C.F; Q=F.q; n,k=C.n,C.k
    MUL=np.array([[F.mul(a,b) for b in range(Q)] for a in range(Q)],dtype=np.int64)
    G=np.array(C.G,dtype=np.int64)
    msgs=np.array(list(itertools.product(range(Q),repeat=k)),dtype=np.int64)
    cw=np.zeros((len(msgs),n),dtype=np.int64)
    for j in range(k): cw^=MUL[msgs[:,j][:,None],G[j][None,:]]
    w=(cw!=0).sum(1); return np.bincount(w,minlength=n+1).tolist()
if __name__=='__main__':
    cases=[]
    F8=GF(3,0b1011); F16=GF(4,0b10011)
    cases.append((F8,list(range(1,8)),5)); cases.append((F8,list(range(1,8)),3)); cases.append((F8,list(range(8)),4))
    cases.append((F16,list(range(8)),4)); cases.append((F16,list(range(1,10)),3))
    ok=0; tot=0
    for F,al,k in cases:
        N=alg1(F,al,k); n=len(al); Q=F.q
        for g in range(Q):
            C=QGRS(F,al,[1]*n,k,g); A=brute(C)
            P=wd_mds(n,k,Q) if N[g]==0 else wd_nmds(n,k,Q,(Q-1)*N[g])
            tot+=1; ok+=(A==P)
            if A!=P: print("MISMATCH",n,k,Q,g,N[g],A,P)
        print(f"(n,k)=({n},{k}) over F{Q}: N_gamma values {sorted(set(N))}; all {Q} codes checked")
    print(f"{ok}/{tot} weight distributions match the closed forms")
