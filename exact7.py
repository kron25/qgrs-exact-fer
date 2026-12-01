"""Exact / semi-analytic FER for Section VII and comparison with sim7_results.csv.
QAM (scrambled, one code symbol per QAM symbol): Theorem 2 with P(a) from qam_symerr.
Block fading (BPSK binary image, L blocks): conditional FER from Theorem 2 with position-dependent
distributions, computed exactly by 1-D integrals per block."""
import numpy as np, csv, json
from math import comb, erfc
from scipy.special import erfc as sp_erfc
from qgrs import QGRS
from sec7_codes import codes7
from fer_exact import tie_table
from modfade import qam_symerr, bpsk_symerr
def pat_arrays(C):
    M=tie_table(C) if C.gamma is not None else {}
    if not M: return None
    I=np.array([[e[0][0],e[0][1],e[1][0],e[1][1]] for e in M]); W=np.array([mm/(mm+1) for mm in M.values()])
    return I,W
def fer_iid(C,pat,P):
    n,k=C.n,C.k; rho=(n-k)//2; ps=1-P[0]
    t=sum(comb(n,w)*ps**w*(1-ps)**(n-w) for w in range(rho+1,n+1))
    if pat is None: return t,0.0
    I,W=pat; r=P/P[0]; tie=P[0]**n*(W*r[I[:,1]]*r[I[:,3]]).sum()
    return t,tie
def fer_block(C,pat,EcN0,L):
    """Exact FER under block fading: blocks are independent, so the error-count distribution is the L-fold
    convolution of the per-block distribution, and Pr{e} = prod_l phi(W_l), W_l = binary weight of e in block l,
    phi(W) = E_g[p^W (1-p)^(mB-W)], p = Q(sqrt(2 g Ec/N0)), g ~ Exp(1) (1-D integrals)."""
    from scipy.integrate import quad
    n,k,m=C.n,C.k,C.F.m; rho=(n-k)//2; B=n//L
    pb=lambda g: 0.5*erfc(np.sqrt(EcN0*g))
    def E(f):
        v1,_=quad(lambda g: f(g)*np.exp(-g),0,1e-6/max(EcN0,1),limit=200)
        v2,_=quad(lambda g: f(g)*np.exp(-g),1e-6/max(EcN0,1),50/max(EcN0,1e-3),limit=400,points=[1/EcN0] if EcN0>0 else None)
        v3,_=quad(lambda g: f(g)*np.exp(-g),50/max(EcN0,1e-3),np.inf,limit=200)
        return v1+v2+v3
    ps=lambda g: 1-(1-pb(g))**m
    blk=np.array([E(lambda g,j=j: comb(B,j)*ps(g)**j*(1-ps(g))**(B-j)) for j in range(B+1)])
    dist=np.array([1.0])
    for _ in range(L): dist=np.convolve(dist,blk)
    t=dist[rho+1:].sum()
    if pat is None: return t
    phi=np.array([E(lambda g,W=W: pb(g)**W*(1-pb(g))**(m*B-W)) for W in range(m*B+1)])
    I,W=pat; wb=np.array([bin(a).count("1") for a in range(2**m)])
    # binary weight per block for each tie pattern (2 nonzero symbols)
    b1,b2=I[:,0]//B,I[:,2]//B; w1,w2=wb[I[:,1]],wb[I[:,3]]
    same=(b1==b2)
    pr=np.where(same, phi[np.minimum(w1+w2,m*B)]*phi[0]**(L-1), phi[w1]*phi[w2]*phi[0]**(L-2))
    return t+(pr*W).sum()
if __name__=="__main__":
    C7=codes7(); rows=list(csv.DictReader(open("sim7_results.csv")))
    cache={}; out=[]
    for r in rows:
        nm=r["code"]
        if nm not in cache:
            F,al,v,k,g=C7[nm]; C=QGRS(F,al,v,k,g); cache[nm]=(C,pat_arrays(C) if "NMDS" in nm else None)
        C,pat=cache[nm]; m=C.F.m; R=C.k/C.n; eb=float(r["ebn0"])
        if r["kind"]=="qam":
            P=qam_symerr(m,m*R*10**(eb/10),r["channel"]=="Rayleigh"); t,ti=fer_iid(C,pat,P); ex=t+ti
        else:
            ex=fer_block(C,pat,R*10**(eb/10),int(r["L"]))
        fr,fe=int(r["frames"]),int(r["fe"])
        out.append(dict(r,exact=ex,sim=fe/fr))
        print(f"{r['kind']:5s} {nm:10s} {r['channel']:8s} L={r['L']:2s} scr={r['scramble']} {eb:4.0f} FE={fe:4d} sim={fe/fr:.3e} exact={ex:.3e} ratio={(fe/fr/ex if ex>0 else float('nan')):.3f}",flush=True)
    json.dump(out,open("exact7.json","w"))
