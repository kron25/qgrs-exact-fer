"""Table II: selection complexity. Exhaustive search of [CYXP25]: q^m (q^m-1) C(n,k) syndrome tests of n(n-k)
field operations each; Algorithm 1: n * l * q^m additions, l = min(k, n-k), and (l+1) q^m counters."""
from math import comb
for n,k,m in [(7,5,3),(28,24,5),(60,56,6)]:
    q=2**m; l=min(k,n-k); tests=q*(q-1)*comb(n,k); ops=tests*n*(n-k); add=n*l*q
    print(f"({n},{k})/F{q}: tests={tests:,} ops={ops:,} ({ops:.3e}); Alg1 additions={add:,} counters={(l+1)*q}; ratio={ops/add:.2e}")
