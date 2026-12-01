"""Single-panel versions of the BER/FER and E[nu] figures (one plot per figure, 3.5 in wide)."""
import csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.special import erfc, comb
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "lines.linewidth": 0.9,
                     "lines.markersize": 3.4, "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.5,
                     "pdf.fonttype": 42, "legend.framealpha": 0.9, "legend.edgecolor": "0.7"})
rows = list(csv.DictReader(open("results.csv"))); GRS = list(csv.DictReader(open("grs_results.csv")))
for r in rows:
    for kk in ["ebn0","n","k","q","m","frames","fe_alg2","be","nu_alg2","N_gamma"]: r[kk]=int(r[kk])
sel = lambda c, ch: sorted([r for r in rows if r["code"]==c and r["channel"]==ch], key=lambda r: r["ebn0"])
Q = lambda x: 0.5*erfc(x/np.sqrt(2))
def pb(ch,R,e):
    g=R*10**(np.asarray(e,float)/10); return Q(np.sqrt(2*g)) if ch=="AWGN" else 0.5*(1-np.sqrt(g/(1+g)))
def ptail(ch,n,k,m,e):
    ps=1-(1-pb(ch,k/n,e))**m; return sum(comb(n,w)*ps**w*(1-ps)**(n-w) for w in range((n-k-1)//2+1,n+1))
COL={"8_4":"tab:blue","16_12":"tab:red","7_5":"tab:green"}; MK={"8_4":"o","16_12":"s","7_5":"^"}
LAB={"8_4":r"$(8,4)$","16_12":r"$(16,12)$","7_5":r"$(7,5)$"}
LEGKW=dict(loc="lower left",handlelength=1.8,borderpad=0.3,labelspacing=0.2,handletextpad=0.4,borderaxespad=0.3)
for ch,tag in [("AWGN","awgn"),("Rayleigh","ray")]:
    e=np.array(sorted({r["ebn0"] for r in rows if r["channel"]==ch})); ef=np.linspace(e[0],e[-1],200)
    for metric in ["ber","fer"]:
        fig,a=plt.subplots(figsize=(3.5,2.6)); H,L=[],[]
        if metric=="ber":
            hu,=a.semilogy(ef,pb(ch,1.0,ef),"k:")
        for base in ["8_4","16_12"]:
            for kind,ls,fill in [("MDS","-",None),("NMDS","--","none")]:
                d=[r for r in sel(base+"_"+kind,ch) if r["fe_alg2"]>=10]; x=[r["ebn0"] for r in d]
                y=[r["be"]/(r["frames"]*r["k"]*r["m"]) for r in d] if metric=="ber" else [r["fe_alg2"]/r["frames"] for r in d]
                h,=a.semilogy(x,y,color=COL[base],ls=ls,marker=MK[base],mfc=fill if fill else COL[base])
                H.append(h); L.append(f"{LAB[base]} {kind}")
        if metric=="ber":
            H.append(hu); L.append("Uncoded BPSK")
        else:
            for base in ["8_4","16_12"]:
                d=sorted([r for r in GRS if r["code"]==base+"_GRS" and r["channel"]==ch and int(r["fe"])>=10],key=lambda r:int(r["ebn0"]))
                hg,=a.semilogy([int(r["ebn0"]) for r in d],[int(r["fe"])/int(r["frames"]) for r in d],color="0.35",ls=":",lw=1.0,marker=MK[base],mfc="none",ms=2.8,zorder=5)
            H.append(hg); L.append(r"GRS, same $(n,k)$")
        a.set_ylim(1e-9 if ch=="AWGN" else 1e-10,1); a.set_xlim(e[0],e[-1])
        a.set_xticks(range(0,11,2) if ch=="AWGN" else range(0,31,6))
        a.set_yticks([10.0**-i for i in range(0,11,2) if 10.0**-i>=a.get_ylim()[0]])
        a.set_xlabel(r"$E_b/N_0$ (dB)"); a.set_ylabel(metric.upper()); a.legend(H,L,**LEGKW)
        fig.tight_layout(pad=0.25); fig.savefig(f"figures/fig_{metric}_{tag}.pdf"); fig.savefig(f"figures/fig_{metric}_{tag}.png",dpi=130); plt.close(fig)
    fig,a=plt.subplots(figsize=(3.5,2.5))
    for base in ["7_5","8_4","16_12"]:
        d=sel(base+"_MDS",ch); x=np.array([r["ebn0"] for r in d]); n,k,m,q=d[0]["n"],d[0]["k"],d[0]["m"],d[0]["q"]
        a.semilogy(x,[r["nu_alg2"]/r["frames"] for r in d],color=COL[base],marker=MK[base],label=rf"{LAB[base]}, $q^m={q}$")
        a.semilogy(x,1+q*ptail(ch,n,k,m,x),color=COL[base],ls=":",lw=0.8)
        a.semilogy(x,np.full(len(x),q+1.0),color=COL[base],ls="--",lw=0.8)
    a.set_xlabel(r"$E_b/N_0$ (dB)"); a.set_ylabel(r"$\mathbb{E}[\nu]$ (GRS decodings)"); a.set_ylim(0.5,60); a.set_xlim(x[0],x[-1])
    a.set_xticks(range(0,11,2) if ch=="AWGN" else range(0,31,6))
    l1=a.legend(title="Algorithm 2",title_fontsize=6.8,loc="lower left",handlelength=2.0,borderpad=0.3,labelspacing=0.2,handletextpad=0.4,borderaxespad=0.3)
    a.add_artist(l1)
    a.legend([Line2D([],[],color="k",ls="--",lw=0.8),Line2D([],[],color="k",ls=":",lw=0.8)],[r"MSS-MLD ($q^m+1$)",r"Bound on $\mathbb{E}[\nu]$"],loc="upper right",handlelength=2.0,borderpad=0.3,labelspacing=0.2,handletextpad=0.4,borderaxespad=0.3)
    fig.tight_layout(pad=0.25); fig.savefig(f"figures/fig_nu_{tag}.pdf"); fig.savefig(f"figures/fig_nu_{tag}.png",dpi=130); plt.close(fig)
print("done")
