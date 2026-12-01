import random, time
from gf import GF
from alg1 import alg1
out=[]
def say(x): print(x, flush=True); out.append(x)
fields={16:GF(4,0b10011),32:GF(5,0b100101),64:GF(6,0b1000011)}
def has_mds(F,Xi,k):
    if not (2<=k<=len(Xi)-2): return False
    return any(v==0 for v in alg1(F,Xi,k))
def greedy(F,k,start,rng):
    Xi=list(start); rest=[x for x in range(F.q) if x not in Xi]; rng.shuffle(rest)
    improved=True
    while improved:
        improved=False
        for x in rest:
            if x in Xi: continue
            if has_mds(F,Xi+[x],k):
                Xi.append(x); improved=True
    return Xi
def hyperplane(F):
    # F_2-span of the first m-1 powers of beta (a proper additive subgroup of size q/2)
    V={0}
    for i in range(F.m-1):
        b=F.b(i); V|={v^b for v in V}
    return sorted(V)
results={}
for q,F in fields.items():
    V=hyperplane(F)
    for k in range(3,7):
        rng=random.Random(1000*q+k)
        best=[]
        # start 1: hyperplane
        cand=greedy(F,k,V,rng); best=max(best,cand,key=len)
        # random restarts from small random sets
        for _ in range(30 if q<64 else 12):
            start=rng.sample(range(q),k+2)
            if not has_mds(F,start,k): continue
            cand=greedy(F,k,start,rng)
            if len(cand)>len(best): best=cand
        N=alg1(F,best,k); mds=[g for g in range(q) if N[g]==0]
        results[(q,k)]=(best,mds)
        say(f"F{q} k={k}: longest n found = {len(best)} (hyperplane alone: {len(V)}); #MDS gamma = {len(mds)}; Xi(log form) = {sorted(F.log[x] if x else -1 for x in best)}; MDS gammas(log) = {sorted(F.log[g] if g else -1 for g in mds)[:12]}{'...' if len(mds)>12 else ''}")
import pickle; pickle.dump(results,open('search.pkl','wb'))
open('logs/search.log','w').write("\n".join(out)+"\n")
