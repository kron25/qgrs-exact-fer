"""Fig.: exact FER (Theorem 2, lines) vs Monte-Carlo (markers) for the codes of Section VIII."""
import csv, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from qgrs import QGRS, make_codes
from fer_exact import tie_table, fer_exact, pbit
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.linewidth":0.6})
codes=make_codes(); rows=list(csv.DictReader(open("results.csv")))
COL={"8_4":"#257de0","16_12":"#f47230","7_5":"#00b894"}
LAB={"8_4":"(8,4)","16_12":"(16,12)","7_5":"(7,5)"}
MK={"MDS":"o","NMDS":"s"}
for ch,rng in [("AWGN",np.linspace(0,11,111)),("Rayleigh",np.linspace(0,33,166))]:
    fig,ax=plt.subplots(figsize=(3.5,2.7))
    for name,(F,al,v,k,g,Ng) in codes.items():
        C=QGRS(F,al,v,k,g); M=tie_table(C); base,kind=name.rsplit("_",1)
        y=[sum(fer_exact(C,pbit(ch,k/C.n,x),M)) for x in rng]
        ax.semilogy(rng,y,color=COL[base],ls="-" if kind=="MDS" else "--",lw=1.2,
                    label=f"{LAB[base]} {kind}")
        pts=[(float(r["ebn0"]),int(r["fe_alg2"])/int(r["frames"])) for r in rows
             if r["code"]==name and r["channel"]==ch and int(r["fe_alg2"])>=10]
        ax.semilogy(*zip(*pts),MK[kind],color=COL[base],ms=4,mfc="none",mew=0.9,ls="none")
    ax.plot([],[],"ko",mfc="none",ms=4,label="Simulation")
    ax.set_ylim(1e-6,1.5); ax.set_xlim(rng[0],rng[-1])
    ax.set_xlabel(r"$E_b/N_0$ (dB)"); ax.set_ylabel("FER")
    ax.grid(True,which="major",color="#d9d9d9",lw=0.4)
    ax.legend(fontsize=7,frameon=False,loc="lower left")
    fig.tight_layout(); fig.savefig(f"figures/fig_fer_exact_{ch.lower()}.pdf"); fig.savefig(f"figures/fig_fer_exact_{ch.lower()}.png",dpi=150)
print("done")
