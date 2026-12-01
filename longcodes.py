"""Section VIII-E: the longer codes of [CYXP25], (28,24) over F32 and (60,56) over F64 (no MDS member).
Tie sets built from the subsets found by backtracking (as in Algorithm 3), exact FER (Theorem 2) on the
binary-image AWGN and Rayleigh channels, required Eb/N0 at FER 1e-4 for: GRS_{n,k} (= MDS reference),
every optimal NMDS code (min N_gamma), and the refined code of Algorithm 3."""
import numpy as np, json
from math import comb
from scipy.special import erfc
from gf import GF
from alg1 import alg1
from qgrs import QGRS
from refine_check import table, enum
def code_sets():
    F32=GF(5,0b100101); F64=GF(6,0b1000011)
    exps=[6,2,8,9,3,11,12,5,1,20,7,14,15,4,25,18,16,30,22,28,13,19,21,23,17,24,0,26]  # JCN vector, 2nd alpha^25 -> alpha^0
    X28=[F32.b(e) for e in exps]; assert len(set(X28))==28
    X60=[F64.b(i) for i in range(60)]
    return {"28_24":(F32,X28,24),"60_56":(F64,X60,56)}
def subsets(F,al,k,gam):
    n=len(al); l=min(k,n-k); T=table(F,al,l); sig=0
    for a in al: sig^=a
    out=[]; steps=[0]
    if l==k: enum(T,al,n,k,gam,[],out,steps); return out
    enum(T,al,n,n-k,sig^gam,[],out,steps)
    return [tuple(i for i in range(n) if i not in S) for S in out]
def tie_keys(C,S_list):
    n,Q=C.n,C.q; F=C.F; keys=[]
    MUL=np.array([[F.mul(a,b) for b in range(Q)] for a in range(Q)],dtype=np.int64)
    for S in S_list:
        pi=[1]
        for i in S: pi=C.pmul(pi,[C.alpha[i],1])
        w=np.array(C.ev(pi)); supp=np.nonzero(w)[0]
        for i,j in [(a,b) for ai,a in enumerate(supp) for b in supp[ai+1:]]:
            ai=MUL[np.arange(1,Q),w[i]]; aj=MUL[np.arange(1,Q),w[j]]
            keys.append(((i*Q+ai)*n+j)*Q+aj)
    keys=np.concatenate(keys); u,c=np.unique(keys,return_counts=True)
    j=u% Q; u//=Q; jj=u% n; u//=n; i_a=u% Q; ii=u//Q
    return np.stack([ii,i_a,jj,j],1),c
def pbit(ch,R,eb):
    g=R*10**(eb/10); return 0.5*erfc(np.sqrt(g)) if ch=="AWGN" else 0.5*(1-np.sqrt(g/(1+g)))
def fer(C,pat,ch,eb):
    n,k,m=C.n,C.k,C.F.m; rho=(n-k)//2; p=pbit(ch,k/n,eb); ps=1-(1-p)**m
    t=sum(comb(n,w)*ps**w*(1-ps)**(n-w) for w in range(rho+1,n+1))
    if pat is None: return t
    I,M=pat; wb=np.array([bin(a).count("1") for a in range(C.q)]); r=(p/(1-p))**wb
    return t+(1-p)**(m*n)*(r[I[:,1]]*r[I[:,3]]*M/(M+1)).sum()
def solve(f,T=1e-4,lo=0,hi=60):
    for _ in range(30):
        mid=(lo+hi)/2; lo,hi=(mid,hi) if f(mid)>T else (lo,mid)
    return hi
if __name__=="__main__":
    res={}
    for name,(F,al,k) in code_sets().items():
        N=alg1(F,al,k); nmin=min(N); cand=[g for g in range(F.q) if N[g]==nmin]; n=len(al)
        C0=QGRS(F,al,[1]*n,k,cand[0]); m=F.m
        out={"N_min":nmin,"n_cand":len(cand)}
        for ch in ["AWGN","Rayleigh"]:
            out[f"GRS {ch}"]=round(solve(lambda e: fer(C0,None,ch,e)),2)
        Ks={}; pats={}
        for g in cand:
            C=QGRS(F,al,[1]*n,k,g); pat=tie_keys(C,subsets(F,al,k,g)); pats[g]=pat
            I,M=pat; wb=np.array([bin(a).count("1") for a in range(F.q)])
            Ks[g]=float(((wb[I[:,1]]==1)&(wb[I[:,3]]==1))@(M/(M+1)))
            out[f"gamma {F.name(g)}"]={"K":Ks[g],"|E|":int(len(M)),"maxM":int(M.max()),
               **{ch:round(solve(lambda e: fer(C,pat,ch,e)),2) for ch in ["AWGN","Rayleigh"]}}
            print(name,F.name(g),out[f"gamma {F.name(g)}"],flush=True)
        gd=min(cand,key=lambda g:(Ks[g],fer(QGRS(F,al,[1]*n,k,g),pats[g],"AWGN",8)))
        out["refined"]=F.name(gd)
        res[name]=out; print(name,out,flush=True)
    json.dump(res,open("longcodes.json","w"),indent=1)
