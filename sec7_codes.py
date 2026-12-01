"""Codes for Section VII."""
from gf import GF
from alg1 import alg1
from qgrs import QGRS, make_codes
def codes7():
    out={}
    c=make_codes()
    F,al,v,k,g,_=c["8_4_MDS"]; out["8_4_MDS"]=(F,al,v,k,g)
    out["8_4_NMDS"]=(F,al,v,k,1)
    F,al,v,k,g,_=c["16_12_MDS"]; out["16_12_MDS"]=(F,al,v,k,g); out["16_12_NMDS"]=(F,al,v,k,1)
    F64=GF(6,0b1000011); V=list(range(32)); k=28; N=alg1(F64,V,k)
    mds=[x for x in range(64) if N[x]==0]; nz=min(x for x in N if x>0); nm=[x for x in range(64) if N[x]==nz]
    key=lambda x: F64.log[x] if x else -1
    out["32_28_MDS"]=(F64,V,[1]*32,k,min(mds,key=key)); out["32_28_NMDS"]=(F64,V,[1]*32,k,min(nm,key=key))
    return out
if __name__=="__main__":
    for kk,(F,al,v,k,g) in codes7().items():
        N=alg1(F,al,k); print(kk,"n",len(al),"k",k,"q",F.q,"gamma",F.name(g),"N",N[g])
