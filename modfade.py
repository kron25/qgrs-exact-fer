"""Section VII: Gray-mapped square QAM (one code symbol per QAM symbol, with a scrambler) and block fading.
Exact FER (Theorem 2 with position-dependent symbol-error distributions) and decoder simulation."""
import numpy as np, itertools
from math import comb, erfc, sqrt
from qgrs import QGRS, make_codes, deg
from fer_exact import tie_table
from alg1 import alg1
from gf import GF
Qf=np.vectorize(lambda x: 0.5*erfc(x/sqrt(2)))
# ---------------- symbol-error distributions ----------------
def gray(j): return j^(j>>1)
def pam_trans(L, kappa, fading):
    """L-PAM levels (2j-L+1), nearest-level detection. kappa = d/sigma (half-spacing over noise std).
    Returns T[j,j'] = Pr{detect j' | send j}; for fading, averaged over |h|^2 ~ Exp(1) (closed form)."""
    def tail(x):   # Pr{noise > x*d}, x in units of d (one-sided), possibly averaged over fading
        if np.isinf(x): return 0.0
        if not fading: return float(Qf(x*kappa))
        c2=(x*kappa)**2; return 0.5*(1-sqrt(c2/(2+c2)))
    T=np.zeros((L,L))
    for j in range(L):
        for jp in range(L):
            lo = -np.inf if jp==0 else (2*(jp-j)-1)   # decision interval of jp relative to sent level, in units of d
            hi =  np.inf if jp==L-1 else (2*(jp-j)+1)
            p = (tail(lo) if lo!=-np.inf else 1.0) - (tail(hi) if hi!=np.inf else 0.0) if lo>=0 else \
                (1.0-(tail(-lo) if lo!=-np.inf else 0.0)) - (tail(hi) if hi!=np.inf and hi>0 else (0.0 if hi==np.inf else 1-tail(-hi)))
            T[j,jp]=p
    return T
def pam_trans_safe(L,kappa,fading):
    # direct: Pr{noise in (lo,hi)} with standard normal cdf (AWGN) or fading-averaged
    def Phi_tail(x):  # Pr{N > x d}
        if x==np.inf: return 0.0
        if x==-np.inf: return 1.0
        if x>=0:
            if not fading: return float(Qf(x*kappa))
            c2=(x*kappa)**2; return 0.5*(1-sqrt(c2/(2+c2)))
        return 1.0-Phi_tail(-x)
    T=np.zeros((L,L))
    for j in range(L):
        for jp in range(L):
            lo=-np.inf if jp==0 else 2*(jp-j)-1; hi=np.inf if jp==L-1 else 2*(jp-j)+1
            T[j,jp]=Phi_tail(lo)-Phi_tail(hi)
    return T
def qam_symerr(m, EsN0, fading=False):
    """Scrambled Gray square 2^m-QAM: distribution P[a] of the label error pattern a (field element, XOR)."""
    L=2**(m//2); d2=3*EsN0/(2*(2**m-1))       # d^2/N0 with Es = 2(M-1)d^2/3
    kappa=sqrt(2*d2)                          # d/sigma, sigma^2 = N0/2
    if fading:
        # E over g=|h|^2 ~ Exp(1) of P_I(a_I|g) P_Q(a_Q|g): adaptive 1-D integration per label pattern
        from scipy.integrate import quad
        def f(g,aI,aQ):
            PI=pam_err(L,kappa*np.sqrt(g)); return PI[aI]*PI[aQ]*np.exp(-g)
        sc=1.0/max(kappa**2,1e-9); P=np.zeros(2**m)
        for a in range(2**m):
            aI,aQ=a&(L-1),a>>h if False else a>>(m//2)
            aI=a&(L-1)
            P[a]=sum(quad(f,lo,hi,args=(aI,aQ),limit=200)[0] for lo,hi in [(0,sc),(sc,30*sc),(30*sc,np.inf)])
        return P/P.sum()
    PI=pam_err(L,kappa); return np.outer(PI,PI).reshape(-1)[_perm(m)]/1.0
def pam_err(L,kappa):
    T=pam_trans_safe(L,kappa,False); P=np.zeros(L)
    for j in range(L):
        for jp in range(L): P[gray(j)^gray(jp)]+=T[j,jp]/L
    return P
def _perm(m):
    # label a = (a_Q << m/2) | a_I  -> index in outer(PI,PI).reshape = aI*L + aQ
    h=m//2; L=2**h; return np.array([ (a & (L-1))*L + (a>>h) for a in range(2**m)])
def bpsk_symerr(m,p):
    return np.array([p**bin(a).count("1")*(1-p)**(m-bin(a).count("1")) for a in range(2**m)])
# ---------------- exact FER with position-dependent distributions ----------------
def tail_poibin(ps,rho):
    dist=np.zeros(len(ps)+1); dist[0]=1.0
    for p in ps: dist[1:]=dist[1:]*(1-p)+dist[:-1]*p; dist[0]*=(1-p)
    return dist[rho+1:].sum()
def fer_pos(C,M,P):
    """P: list of n arrays, P[i][a] = Pr{e_i=a}. Theorem 2 with independent, non-identical symbol errors."""
    n,k=C.n,C.k; rho=(n-k)//2
    ps=[1-Pi[0] for Pi in P]; t=tail_poibin(ps,rho)
    base=np.prod([Pi[0] for Pi in P]); tie=0.0
    for e,mm in M.items():
        pr=base
        for i,a in e: pr*=P[i][a]/P[i][0]
        tie+=pr*mm/(mm+1)
    return t,tie
# ---------------- Algorithm 2 decoder ----------------
def alg2_decode(C,r):
    k=C.k; g1=C.interp(r); F=C.gao(g1,k+1)
    if F is not None and C.member(F): return C.ev(F)
    best=None; bd=None
    for mu in range(C.q):
        gm=g1[:]
        if mu:
            for j,c in enumerate(C.h):
                if c: gm[j]^=C.mul(mu,c)
        Pp=C.gao(gm,k-1)
        if Pp is not None:
            c=C.ev(Pp)
            if mu: c=[x^C.mul(mu,y) for x,y in zip(c,C.hvec)]
            dd=sum(1 for x,y in zip(r,c) if x!=y)
            if bd is None or dd<bd: best,bd=c,dd
    return best
# ---------------- physical-layer simulation ----------------
def ginv_table(L): 
    t=np.zeros(L,dtype=np.int64)
    for j in range(L): t[gray(j)]=j
    return t
def qam_channel(sym, m, EsN0, fading, rng, scramble=True):
    """sym: int array (B,n) of code symbols. Returns detected symbols after descrambling."""
    h2=m//2; L=2**h2; GI=ginv_table(L); G=np.array([gray(j) for j in range(L)])
    d=np.sqrt(3*EsN0/(2*(2**m-1)))            # with N0 = 1
    dith=rng.integers(0,2**m,size=sym.shape) if scramble else np.zeros_like(sym)
    x=sym^dith
    I=GI[x & (L-1)]; Qd=GI[x>>h2]
    s=(2*I-L+1)*d + 1j*(2*Qd-L+1)*d
    w=(rng.standard_normal(s.shape)+1j*rng.standard_normal(s.shape))*np.sqrt(0.5)
    if fading:
        h=(rng.standard_normal(s.shape)+1j*rng.standard_normal(s.shape))*np.sqrt(0.5)
        y=(h*s+w)/h
    else: y=s+w
    def det(v): return np.clip(np.round((v/d+L-1)/2),0,L-1).astype(np.int64)
    xi=G[det(y.real)] | (G[det(y.imag)]<<h2)
    return xi^dith
def bpsk_block_channel(sym, m, EcN0, L, rng):
    """BPSK binary image, block fading: L equal blocks of n/L code symbols share one CN(0,1) coefficient."""
    B,n=sym.shape; bits=(sym[:,:,None]>>np.arange(m))&1
    x=1-2.0*bits
    hb=(rng.standard_normal((B,L))+1j*rng.standard_normal((B,L)))*np.sqrt(0.5)
    h=np.repeat(hb,n//L,axis=1)[:,:,None]
    w=(rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape))*np.sqrt(0.5/EcN0)
    y=h*x+w; hard=(np.real(np.conj(h)*y)<0).astype(np.int64)
    return (hard<<np.arange(m)).sum(axis=2), hb
