"""Section VII figures (one plot each) and exact SNR gains / diversity slopes."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from qgrs import QGRS
from sec7_codes import codes7
from exact7 import pat_arrays, fer_iid, fer_block
from modfade import qam_symerr
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.labelsize":8,"legend.fontsize":6.8,"xtick.labelsize":7.5,
                     "ytick.labelsize":7.5,"lines.linewidth":1.0,"lines.markersize":3.6,"axes.grid":True,"grid.linewidth":0.3,
                     "grid.alpha":0.5,"pdf.fonttype":42,"legend.framealpha":0.9,"legend.edgecolor":"0.7"})
from functools import lru_cache
qam_symerr=lru_cache(maxsize=None)(qam_symerr)
C7=codes7(); D=json.load(open("exact7.json")); cache={}
def code(nm):
    if nm not in cache:
        F,al,v,k,g=C7[nm]; C=QGRS(F,al,v,k,g); cache[nm]=(C,pat_arrays(C) if "NMDS" in nm else None)
    return cache[nm]
@lru_cache(maxsize=None)
def fer_qam(nm,ch,eb):
    C,pat=code(nm); m=C.F.m; R=C.k/C.n; P=qam_symerr(m,m*R*10**(eb/10),ch=="Rayleigh"); t,ti=fer_iid(C,pat,P); return t+ti
@lru_cache(maxsize=None)
def fer_blk(nm,L,eb):
    C,pat=code(nm); return fer_block(C,pat,C.k/C.n*10**(eb/10),L)
def solve(f,T,lo,hi):
    for _ in range(22):
        mid=(lo+hi)/2; lo,hi=(mid,hi) if f(mid)>T else (lo,mid)
    return hi
COL={"8_4":"tab:blue","32_28":"tab:red","4":"tab:blue","8":"tab:red","16":"tab:green"}; MK={"8_4":"o","32_28":"s","4":"o","8":"s","16":"^"}
res={}
for ch,xr in [("AWGN",(0,20)),("Rayleigh",(0,50))]:
    fig,a=plt.subplots(figsize=(3.5,2.6))
    for base,lab in [("8_4",r"$(8,4)$, 16-QAM"),("32_28",r"$(32,28)$, 64-QAM")]:
        for kd,ls,mf in [("MDS","-",None),("NMDS","--","none")]:
            nm=f"{base}_{kd}"; x=np.linspace(*xr,41); y=[fer_qam(nm,ch,e) for e in x]
            a.semilogy(x,y,color=COL[base],ls=ls,label=f"{lab} {kd}")
            pts=[(float(r["ebn0"]),r["sim"]) for r in D if r["kind"]=="qam" and r["code"]==nm and r["channel"]==ch and r["scramble"]=="1" and int(r["fe"])>=10]
            if pts: a.semilogy(*zip(*pts),MK[base],color=COL[base],mfc=mf if mf else COL[base],ls="none")
    a.plot([],[],"ko",mfc="none",label="Simulation")
    a.set_ylim(1e-6,1.2); a.set_xlim(*xr); a.set_xlabel(r"$E_b/N_0$ (dB)"); a.set_ylabel("FER"); a.legend(loc="lower left",handlelength=1.8,labelspacing=0.2)
    fig.tight_layout(pad=0.25); fig.savefig(f"figures/fig_qam_{ch.lower()}.pdf"); fig.savefig(f"figures/fig_qam_{ch.lower()}.png",dpi=130); plt.close(fig)
    for base in ["8_4","32_28"]:
        for T in [1e-3,1e-4]:
            a1=solve(lambda e: fer_qam(f"{base}_MDS",ch,e),T,*xr); a2=solve(lambda e: fer_qam(f"{base}_NMDS",ch,e),T,xr[0],xr[1]+20)
            res[f"qam {base} {ch} {T:g}"]=(round(a1,2),round(a2,2),round(a2-a1,2))
fig,a=plt.subplots(figsize=(3.5,2.6)); xr=(0,60)
for L in [4,8,16]:
    for kd,ls,mf in [("MDS","-",None),("NMDS","--","none")]:
        nm=f"16_12_{kd}"; x=np.linspace(*xr,61); y=[fer_blk(nm,L,e) for e in x]
        a.semilogy(x,y,color=COL[str(L)],ls=ls,label=f"$L={L}$, {kd}")
        pts=[(float(r["ebn0"]),r["sim"]) for r in D if r["kind"]=="block" and r["code"]==nm and r["L"]==str(L) and int(r["fe"])>=10]
        a.semilogy(*zip(*pts),MK[str(L)],color=COL[str(L)],mfc=mf if mf else COL[str(L)],ls="none")
    # slopes (decades per 10 dB) between 50 and 60 dB
    for kd in ["MDS","NMDS"]:
        f50,f60=fer_blk(f"16_12_{kd}",L,50),fer_blk(f"16_12_{kd}",L,60); res[f"slope L={L} {kd}"]=round(np.log10(f50/f60),2)
        for T in [1e-3,1e-4]:
            res[f"blk L={L} {kd} {T:g}"]=round(solve(lambda e: fer_blk(f"16_12_{kd}",L,e),T,0,90),2)
a.plot([],[],"ko",mfc="none",label="Simulation")
a.set_ylim(1e-6,1.2); a.set_xlim(*xr); a.set_xlabel(r"$E_b/N_0$ (dB)"); a.set_ylabel("FER"); a.legend(loc="lower left",handlelength=1.8,labelspacing=0.2,ncol=2)
fig.tight_layout(pad=0.25); fig.savefig("figures/fig_block.pdf"); fig.savefig("figures/fig_block.png",dpi=130); plt.close(fig)
for kk,v in res.items(): print(kk,v)
json.dump(res,open("fig7_numbers.json","w"),indent=1)
