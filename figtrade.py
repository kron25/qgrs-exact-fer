"""Performance-complexity trade-off at FER 1e-4 (AWGN, BPSK, hard decisions)."""
import json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.labelsize":8,"legend.fontsize":6.6,"xtick.labelsize":7.5,
    "ytick.labelsize":7.5,"axes.grid":True,"grid.linewidth":0.3,"grid.alpha":0.5,"pdf.fonttype":42,"legend.framealpha":0.9,"legend.edgecolor":"0.7"})
B=json.load(open("bench.json")); LC=json.load(open("longcodes.json"))
grs_req={"28_24_NMDS":LC["28_24"]["GRS AWGN"],"60_56_NMDS":LC["60_56"]["GRS AWGN"]}
LAB={"7_5_MDS":"(7,5) MDS","8_4_MDS":"(8,4) MDS","16_12_MDS":"(16,12) MDS","32_28_MDS":"(32,28) MDS","28_24_NMDS":"(28,24) NMDS","60_56_NMDS":"(60,56) NMDS"}
COL=dict(zip(LAB,["tab:green","tab:blue","tab:red","tab:purple","tab:orange","tab:brown"]))
fig,a=plt.subplots(figsize=(3.5,2.6))
for nm,d in B.items():
    y=d["req"]-d["na_bsc"]; yg=grs_req.get(nm,d["req"])-d["na_bsc"]
    a.plot([d["alg2"],d["mss"]],[y,y],"-",color=COL[nm],lw=0.8)
    a.plot(d["alg2"],y,"o",color=COL[nm],label=LAB[nm]); a.plot(d["mss"],y,"o",color=COL[nm],mfc="none")
    a.plot(d["grs"],yg,"*",color=COL[nm],ms=6)
a.plot([],[],"ko",label="Algorithm 2"); a.plot([],[],"ko",mfc="none",label="MSS-MLD"); a.plot([],[],"k*",ms=6,label=r"GRS$_{n,k}$, BDD")
a.set_xscale("log"); a.set_xlabel("Multiplications per information bit"); a.set_ylabel(r"Gap to normal approx. (dB)")
a.legend(loc="upper left",ncol=2,handlelength=1.2,labelspacing=0.2,columnspacing=0.8); a.set_ylim(1.0,2.75)
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks([3,5,10,20,50]); a.set_xticklabels(["3","5","10","20","50"])
fig.tight_layout(pad=0.25); fig.savefig("figures/fig_tradeoff.pdf"); fig.savefig("figures/fig_tradeoff.png",dpi=130)
