from gf import GF
from alg1 import alg1
from collections import Counter
out=[]
def say(x): print(x); out.append(x)
# (7,5) over F8, JCN points = F8*
F8=GF(3,0b1011); g=F8.b
Xi8=[g(2),g(6),g(3),g(1),g(5),1,g(4)]
N=alg1(F8,Xi8,5)
say(f"(7,5)/F8 Xi=F8* (JCN): N_gamma by gamma=0,1,g..g^6: {N}; MDS gammas: {[F8.name(x) for x in range(8) if N[x]==0]}")
# (28,24) over F32: JCN vector has alpha^25 twice; try replacements and both primitive polynomials
exps=[6,2,8,9,3,11,12,5,1,20,7,14,15,4,25,18,16,30,22,28,13,19,21,23,17,24,25,26]
jcn_eps={0:19781}
row=[19468,19840,19840,19932,19468,19840,19840,19932,19840,19468,19840,19840,19840,19840,19840,19932,19932,19840,19840,19932,19781,19468,19840,19840,19932,21886,19840,19840,19840,19468,19840]
for i,v in enumerate(row): jcn_eps[('a',i)]=v
say("JCN Table III eps(4): sum = %d; expected (q-1)C(28,24) = %d" % (sum(jcn_eps.values()), 31*20475))
for poly,name in ((0b100101,'x^5+x^2+1'),(0b101001,'x^5+x^3+1')):
    F=GF(5,poly)
    for rep in (0,10,27,29):
        e=exps[:]; e[26]=rep
        Xi=[F.b(x) for x in e]
        assert len(set(Xi))==28
        N=alg1(F,Xi,24)
        mn=min(N); best=[F.name(x) for x in range(32) if N[x]==mn]
        say(f"(28,24)/F32 [{name}], 2nd alpha^25 -> alpha^{rep}: MDS={sum(1 for x in N if x==0)}, min N={mn} (A_4={31*mn}), argmin={best}, N-multiset={sorted(Counter(N).items())}")
# (60,56) over F64, Xi = {1,b,...,b^59}
F64=GF(6,0b1000011)
Xi=[F64.b(i) for i in range(60)]
N=alg1(F64,Xi,56); mn=min(N)
say(f"(60,56)/F64 [x^6+x+1], Xi={{1,b,...,b^59}}: MDS={sum(1 for x in N if x==0)}, min N={mn} (A_4={63*mn}), argmin={[F64.name(x) for x in range(64) if N[x]==mn]}, N[b^25]={N[F64.b(25)]}, N[b^40]={N[F64.b(40)]}, N-multiset={sorted(Counter(N).items())}")
open('logs/jcn_codes.log','w').write("\n".join(out)+"\n")
