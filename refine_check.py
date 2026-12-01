"""Check of the refinement step of Algorithm 1: enumerate the k-subsets with sum -gamma by
backtracking through the subset-sum table, build the tie set from lambda*ev(pi_S), and compute K_gamma.
Compares with the brute-force tie_table of fer_exact.py and counts the work."""
import itertools, time
from math import comb
from qgrs import QGRS, make_codes
from alg1 import alg1
from fer_exact import tie_table
def table(F, al, l):
    q=F.q; T=[[[0]*q for _ in range(l+1)]]; T[0][0][0]=1
    for a in al:
        P=T[-1]; N=[row[:] for row in P]
        for j in range(1,l+1):
            for s in range(q):
                N[j][s^a]+=P[j-1][s]      # char 2: s - a = s xor a
        T.append(N)
    return T
def enum(T, al, i, j, s, acc, out, steps):
    steps[0]+=1
    if i==0:
        if j==0 and s==0: out.append(tuple(acc))
        return
    a=al[i-1]
    if T[i-1][j][s]>0: enum(T,al,i-1,j,s,acc,out,steps)
    if j>0 and T[i-1][j-1][s^a]>0: enum(T,al,i-1,j-1,s^a,acc+[i-1],out,steps)
if __name__=='__main__':
    codes=make_codes()
    for base in ["8_4","16_12","7_5"]:
        F,al,v,k,g,_=codes[base+"_MDS"]; n=len(al); N=alg1(F,al,k); rho=(n-k)//2
        l=min(k,n-k); T=table(F,al,l); sig=0
        for a in al: sig^=a
        nmin=min(x for x in N if x>0); cand=[x for x in range(F.q) if N[x]==nmin]
        for gam in cand:
            out=[]; steps=[0]; t0=time.perf_counter()
            if l==k: enum(T,al,n,k,gam,[],out,steps); subsets=out
            else:
                enum(T,al,n,n-k,sig^gam,[],out,steps); subsets=[tuple(i for i in range(n) if i not in S) for S in out]
            C=QGRS(F,al,v,k,gam); K=0
            for S in subsets:
                pi=[1]
                for i in S: pi=C.pmul(pi,[al[i],1])
                w=C.ev(pi); supp=[i for i,x in enumerate(w) if x]
                for lam in range(1,F.q):
                    c=sum(1 for i in supp if bin(F.mul(lam,w[i])).count("1")==1)
                    K+=comb(c,rho)
            dt=time.perf_counter()-t0
            M=tie_table(C); Kref=sum(1 for e in M if all(bin(x).count("1")==1 for _,x in e))
            print(f"({n},{k}) gamma={gam}: N={len(subsets)} (Alg1 {N[gam]}), backtrack steps={steps[0]}, K={K} brute={Kref}, maxM={max(M.values())}, {dt*1e3:.1f} ms")
