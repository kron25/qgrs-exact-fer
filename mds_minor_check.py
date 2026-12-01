"""Table I check: every MDS Q-GRS code listed in Table I (all MDS values of gamma) is confirmed MDS by
checking that every set of n-k columns of a parity-check matrix H = [A^T | I] (from a systematic generator
[I | A]) is linearly independent, i.e., the dual code is MDS, which holds iff the code is MDS.
The greedy evaluation sets are those found by search.py (logged in logs/search.log)."""
import itertools, sys
from gf import GF
from alg1 import alg1
from qgrs import QGRS
F8=GF(3,0b1011); F16=GF(4,0b10011); F32=GF(5,0b100101); F64=GF(6,0b1000011)
def V(F):
    S={0}
    for i in range(F.m-1):
        b=F.b(i); S|={v^b for v in S}
    return sorted(S)
def logset(F,L): return [0 if e==-1 else F.b(e) for e in L]
def rank(F,M):
    M=[r[:] for r in M]; r=0
    for c in range(len(M[0])):
        p=next((i for i in range(r,len(M)) if M[i][c]),None)
        if p is None: continue
        M[r],M[p]=M[p],M[r]; iv=F.inv(M[r][c]); M[r]=[F.mul(iv,e) for e in M[r]]
        for i in range(len(M)):
            if i!=r and M[i][c]:
                f=M[i][c]; M[i]=[e^F.mul(f,x) for e,x in zip(M[i],M[r])]
        r+=1
    return r
def is_mds(C):
    S,piv=C.systematic(C.G); n,k=C.n,C.k; rest=[c for c in range(n) if c not in piv]
    # parity-check matrix columns: info positions -> A^T column, redundancy positions -> unit vectors
    col={}
    for j,c in enumerate(piv): col[c]=[S[j][r] for r in rest]
    for t,c in enumerate(rest): col[c]=[1 if u==t else 0 for u in range(n-k)]
    r=n-k
    for T in itertools.combinations(range(n),r):
        if rank(C.F,[[col[c][i] for c in T] for i in range(r)])<r: return False
    return True
cases=[("(7,5)/F8, JCN",F8,[F8.b(i) for i in (2,6,3,1,5,0,4)],5),
       ("(8,4)/F16, V",F16,V(F16),4),("(16,12)/F32, V",F32,V(F32),12),("(32,28)/F64, V",F64,V(F64),28),
       ("(9,3)/F16, greedy",F16,logset(F16,[-1,0,1,2,4,5,6,8,10]),3)]
# greedy (17,3)/F32 and (33,3)/F64 sets from logs/search.log
import re
for line in open("logs/search.log"):
    m=re.match(r"F(\d+) k=3: longest n found = (\d+).*Xi\(log form\) = \[([^\]]*)\]",line)
    if m and m.group(1) in ("32","64"):
        F={"32":F32,"64":F64}[m.group(1)]; L=[int(x) for x in m.group(3).split(",")]
        cases.append((f"({m.group(2)},3)/F{m.group(1)}, greedy",F,logset(F,L),3))
for label,F,al,k in cases:
    N=alg1(F,al,k); mds=[g for g in range(F.q) if N[g]==0]
    ok=all(is_mds(QGRS(F,al,[1]*len(al),k,g)) for g in mds)
    ctrl=next((g for g in range(F.q) if N[g]>0),None)
    print(f"{label}: {len(mds)} MDS gammas, all confirmed MDS: {ok}; NMDS control gamma rejected: {not is_mds(QGRS(F,al,[1]*len(al),k,ctrl))}",flush=True)
