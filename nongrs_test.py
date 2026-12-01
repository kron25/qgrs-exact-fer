"""Remark 1 (non-GRS test). A systematic generator matrix [I | A] of a GRS code has A_ij = c_i d_j/(x_i + y_j)
(Roth-Seroussi), so the matrix of entrywise inverses 1/A_ij has rank at most 2. We compute this rank for every
MDS Q-GRS code of the (8,4) code over F16 and the (16,12) code over F32 on Xi = V, and for GRS_{n,k} as a control."""
from qgrs import QGRS, make_codes
from alg1 import alg1
def rank(F, M):
    M=[r[:] for r in M]; rk=0; cols=len(M[0])
    for c in range(cols):
        piv=next((i for i in range(rk,len(M)) if M[i][c]),None)
        if piv is None: continue
        M[rk],M[piv]=M[piv],M[rk]; inv=F.inv(M[rk][c]); M[rk]=[F.mul(inv,x) for x in M[rk]]
        for i in range(len(M)):
            if i!=rk and M[i][c]:
                f=M[i][c]; M[i]=[x^F.mul(f,y) for x,y in zip(M[i],M[rk])]
        rk+=1
    return rk
def inv_rank(C, G):
    S,piv=C.systematic(G); rest=[c for c in range(C.n) if c not in piv]; A=[[row[c] for c in rest] for row in S]
    assert all(all(x for x in r) for r in A), "A has a zero entry (code not MDS)"
    return rank(C.F,[[C.F.inv(x) for x in r] for r in A])
if __name__=="__main__":
    codes=make_codes()
    for base in ["8_4","16_12"]:
        F,al,v,k,_,_=codes[base+"_MDS"]; N=alg1(F,al,k)
        ranks=[inv_rank(QGRS(F,al,v,k,g),QGRS(F,al,v,k,g).G) for g in range(F.q) if N[g]==0]
        C=QGRS(F,al,v,k,0); Ggrs=[C.ev([0]*i+[1]) for i in range(k)]   # GRS_{n,k}: rows ev(x^i), i<k
        print(f"({len(al)},{k}) over F{F.q}: {len(ranks)} MDS gammas, ranks of entrywise inverse = {sorted(set(ranks))}; GRS control rank = {inv_rank(C,Ggrs)}")
