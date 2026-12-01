"""Is the exact FER of the NMDS codes (binary-image BPSK channel) ordered by N_gamma? All gamma, (8,4)/F16 and (16,12)/F32."""
from qgrs import QGRS, make_codes
from fer_exact import tie_table, fer_exact, pbit
from alg1 import alg1
codes=make_codes()
for base in ["8_4","16_12"]:
    F,al,v,k,g,Ng=codes[base+"_MDS"]; N=alg1(F,al,k); n=len(al)
    res=[]
    for gam in range(F.q):
        if N[gam]==0: continue
        C=QGRS(F,al,v,k,gam); M=tie_table(C)
        ties=[fer_exact(C,pbit(ch,k/n,x),M)[1] for ch,x in [("AWGN",8),("Rayleigh",24)]]
        res.append((N[gam],gam,len(M),max(M.values()),*ties))
    res.sort()
    for r in res: print(base,"N=%d gamma=%d |E|=%d maxM=%d  Ptie(AWGN 8dB)=%.3e Ptie(Ray 24dB)=%.3e"%r)
    # ordering check: for every pair with N1<N2, Ptie1<Ptie2 ?
    viol=sum(1 for a in res for b in res if a[0]<b[0] and (a[4]>=b[4] or a[5]>=b[5]))
    print(base,"order violations:",viol)
