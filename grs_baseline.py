"""GRS baseline: GRS_{n,k}(alpha,v) on the same evaluation points as the (8,4) and (16,12) Q-GRS codes,
one bounded-distance decoding per word (Gao/extended Euclid), same channel model, seeds, stopping
rule and Eb/N0 grid as sim.py (the seeds of the MDS Q-GRS runs). Output: grs_results.csv, grs.log"""
import numpy as np, csv, time
from multiprocessing import Pool
from qgrs import QGRS, make_codes
from sim import SNR, MAXFE, MAXFR, BATCH

def run(job):
    base, ch, ebn0 = job
    names = list(make_codes())
    F, al, v, k, g, _ = make_codes()[base + "_MDS"]
    C = QGRS(F, al, v, k, g)                       # used only for interp / gao / systematic helpers
    n, q, m = C.n, C.q, F.m
    G = [[F.mul(v[i], F.pw(a, j)) for i, a in enumerate(al)] for j in range(k)]
    Gs, info = C.systematic(G)
    R = k / n
    seed = 1000 * names.index(base + "_MDS") + 100 * (ch == "Rayleigh") + ebn0
    rng = np.random.default_rng(seed)
    MUL = np.array([[F.mul(a, b) for b in range(q)] for a in range(q)], dtype=np.int64)
    Gs = np.array(Gs, dtype=np.int64)
    sigma = np.sqrt(1.0 / (2 * R * 10 ** (ebn0 / 10)))
    st = dict(frames=0, fe=0, be=0); shifts = np.arange(m)
    while st["fe"] < MAXFE and st["frames"] < MAXFR:
        B = min(BATCH, MAXFR - st["frames"])
        msg = rng.integers(0, q, size=(B, k))
        cw = np.zeros((B, n), dtype=np.int64)
        for j in range(k):
            cw ^= MUL[msg[:, j][:, None], Gs[j][None, :]]
        bits = (cw[:, :, None] >> shifts) & 1
        x = 1.0 - 2.0 * bits
        if ch == "AWGN":
            y = x + sigma * rng.standard_normal(x.shape); hard = (y < 0).astype(np.int64)
        else:
            h = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
            w = sigma * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
            y = h * x + w; hard = (np.real(np.conj(h) * y) < 0).astype(np.int64)
        rx = (hard << shifts).sum(axis=2)
        idx = np.nonzero((rx != cw).sum(axis=1))[0]
        for b in idx:
            r = [int(t) for t in rx[b]]; c = [int(t) for t in cw[b]]
            f = C.gao(C.interp(r), k)
            ch_ = C.ev(f) if f is not None else None
            st["fe"] += (ch_ != c)
            est = [ch_[i] for i in info] if ch_ is not None else [r[i] for i in info]
            st["be"] += sum(bin(est[j] ^ int(msg[b, j])).count("1") for j in range(k))
        st["frames"] += B
    st.update(code=base + "_GRS", channel=ch, ebn0=ebn0, n=n, k=k, q=q, m=m, seed=seed)
    return st

if __name__ == "__main__":
    jobs = [(b, ch, e) for b in ["8_4", "16_12"] for ch in SNR for e in SNR[ch]]
    t0 = time.time()
    with Pool(2) as P:
        res = P.map(run, jobs, chunksize=1)
    keys = ["code", "channel", "ebn0", "n", "k", "q", "m", "seed", "frames", "fe", "be"]
    with open("grs_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in res: w.writerow({kk: r[kk] for kk in keys})
    with open("grs.log", "w") as f:
        for r in res:
            f.write(f"{r['code']:9s} {r['channel']:8s} {r['ebn0']:3d} dB frames={r['frames']:8d} FE={r['fe']:4d} "
                    f"FER={r['fe']/r['frames']:.3e} BER={r['be']/(r['frames']*r['k']*r['m']):.3e}\n")
        f.write(f"total wall time {time.time()-t0:.0f} s\n")
    print(open("grs.log").read())
