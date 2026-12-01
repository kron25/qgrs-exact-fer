"""Diversity order and SNR gains predicted by the exact FER expression (n-k even).
FER_MDS = Pr{wt(e)>rho} ~ C(n,rho+1) (m p)^{rho+1};  FER_NMDS ~ (K_gamma/2) p^rho,
K_gamma = #{(w,P): w of weight n-k in C_gamma, P subset of supp(w), |P|=rho, every w_i (i in P) of binary weight 1}."""
from math import comb, log10
from qgrs import QGRS, make_codes
from fer_exact import tie_table, fer_exact, pbit
from gf import GF
from alg1 import alg1
def solve(C,M,ch,target):
    lo,hi=-5.0,60.0
    for _ in range(60):
        mid=(lo+hi)/2; t,ti=fer_exact(C,pbit(ch,C.k/C.n,mid),M)
        lo,hi=(mid,hi) if t+ti>target else (lo,mid)
    return hi
codes=make_codes()
for base in ["8_4","16_12"]:
    Cs={}
    for kind in ["MDS","NMDS"]:
        F,al,v,k,g,Ng=codes[f"{base}_{kind}"]; C=QGRS(F,al,v,k,g); Cs[kind]=(C,tie_table(C))
    C,M=Cs["NMDS"]; rho=(C.n-C.k)//2
    K=sum(1 for e in M if all(bin(x).count("1")==1 for _,x in e))
    print(f"({C.n},{C.k}): rho={rho}, K_gamma={K} of {len(M)} tie patterns; "
          f"FER_MDS ~ {comb(C.n,rho+1)*C.F.m**(rho+1)} p^{rho+1}, FER_NMDS ~ {K/2} p^{rho}")
    for ch in ["AWGN","Rayleigh"]:
        out=[]
        for T in [1e-3,1e-4,1e-5,1e-6]:
            a=solve(*Cs["MDS"],ch,T); b=solve(*Cs["NMDS"],ch,T); out.append(f"FER {T:.0e}: MDS {a:.2f} NMDS {b:.2f} gain {b-a:.2f} dB")
        print("  ",ch,"; ".join(out))
# (7,5) over F8: MDS gamma=0 vs best NMDS on the JCN points (n-k=2, rho=1)
F,al,v,k,g,Ng=codes["7_5_MDS"]; N=alg1(F,al,k); nz=min(x for x in N if x>0); gn=[x for x in range(F.q) if N[x]==nz][0]
CM=(QGRS(F,al,v,k,0),{}); CN=QGRS(F,al,v,k,gn); MN=tie_table(CN)
print(f"(7,5): best NMDS gamma={gn}, N={nz}, tie patterns {len(MN)}")
for ch in ["AWGN","Rayleigh"]:
    print("  ",ch,"; ".join(f"FER {T:.0e}: gain {solve(CN,MN,ch,T)-solve(*CM,ch,T):.2f} dB" for T in [1e-3,1e-4,1e-5]))
