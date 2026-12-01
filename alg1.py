from gf import GF
def xs(it):
    s=0
    for t in it: s^=t
    return s
def alg1(F, Xi, k):
    n=len(Xi); r=min(k,n-k); q=F.q
    T=[[0]*q for _ in range(r+1)]; T[0][0]=1
    for a in Xi:
        for j in range(r,0,-1):
            prev=T[j-1]; cur=T[j]
            for s in range(q):
                if prev[s]: cur[s^a]+=prev[s]
    s1=xs(Xi)
    N=[T[r][g] if r==k else T[r][s1^g] for g in range(q)]   # char 2: -g = g
    return N
