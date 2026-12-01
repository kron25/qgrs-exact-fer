"""Exhaustive check of the decoder model behind the exact FER expression, (8,4) codes over F16:
 - every weight<=rho error is decoded correctly unless it is one of the tie patterns (NMDS only);
 - at a tie pattern the decoder returns the competitor for exactly half of the transmitted mu values;
 - for weight rho+1 errors the transmitted codeword is never in the candidate list (random sample)."""
import itertools, random
from qgrs import QGRS, make_codes
from fer_exact import tie_table
random.seed(1)
codes=make_codes()
for name in ["8_4_MDS","8_4_NMDS","7_5_MDS"]:
    F,al,v,k,g,Ng=codes[name]; C=QGRS(F,al,v,k,g); n=C.n; q=F.q; rho=(n-k)//2
    M=tie_table(C); amb=set(M)
    # transmitted codewords with every leading coefficient mu: c_mu = mu*h (+ 0)
    tx=[[F.mul(mu,x) for x in C.hvec] for mu in range(q)]
    bad=0; tie_err=[]; cnt=0
    for w in range(1,rho+1):
        for S in itertools.combinations(range(n),w):
            for vals in itertools.product(range(1,q),repeat=w):
                e=dict(zip(S,vals)); key=tuple(sorted(e.items())); cnt+=1
                errs=0
                for c in tx:
                    r=c[:]
                    for i,x in e.items(): r[i]^=x
                    ca,_,_,_=C.decode_both(r)
                    errs+=(ca!=c)
                if key in amb: tie_err.append(errs/q)
                elif errs: bad+=1
    # weight rho+1: is transmitted codeword ever among candidates? test via decode result == c
    hit=0; T=300
    for _ in range(T):
        S=random.sample(range(n),rho+1); r=tx[0][:]
        for i in S: r[i]^=random.randrange(1,q)
        ca,_,cf,_=C.decode_both(r); hit+=(ca==tx[0])
    print(f"{name}: {cnt} patterns of weight<= {rho}; non-tie patterns decoded wrongly: {bad}; "
          f"tie patterns: {len(tie_err)} with error fraction over mu {sorted(set(tie_err))}; "
          f"weight-{rho+1} errors decoded correctly: {hit}/{T}")
