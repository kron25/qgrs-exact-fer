"""Section V simulations: Q-GRS codes, binary image + BPSK, AWGN / Rayleigh (per-bit i.i.d. CN(0,1),
perfect CSI), hard decisions, Algorithm 2 vs (q^m+1)-candidate decoder (= MSS-MLD of [CYXP25]).
Stopping rule: 200 frame errors or 1e6 frames. Usage: python3 sim.py  -> results.csv, sim.log"""
import numpy as np, time, sys, csv
from multiprocessing import Pool
from qgrs import QGRS, make_codes

SNR = {"AWGN": list(range(0, 11)), "Rayleigh": list(range(0, 31, 3))}
MAXFE, MAXFR, BATCH = 200, 10**6, 20000

def run(job):
    name, ch, ebn0 = job
    F, al, v, k, g, Ng = make_codes()[name]
    C = QGRS(F, al, v, k, g)
    n, q, m = C.n, C.q, F.m
    R = k / n
    seed = 1000 * list(make_codes()).index(name) + 100 * (ch == "Rayleigh") + ebn0
    rng = np.random.default_rng(seed)
    MUL = np.array([[F.mul(a, b) for b in range(q)] for a in range(q)], dtype=np.int64)
    Gs = np.array(C.Gsys, dtype=np.int64)
    info = C.info
    sigma = np.sqrt(1.0 / (2 * R * 10 ** (ebn0 / 10)))        # E_c = R*E_b = 1, N0/2 per real dim
    tau = (n - k - 1) // 2
    st = dict(frames=0, fe_alg2=0, fe_full=0, be=0, nu_alg2=0, nu_full=0, fb=0, mismatch=0,
              wt_gt_tau=0, decoded=0, t_dec=0.0)
    shifts = np.arange(m)
    while st["fe_alg2"] < MAXFE and st["frames"] < MAXFR:
        B = min(BATCH, MAXFR - st["frames"])
        msg = rng.integers(0, q, size=(B, k))
        cw = np.zeros((B, n), dtype=np.int64)
        for j in range(k):
            cw ^= MUL[msg[:, j][:, None], Gs[j][None, :]]
        bits = (cw[:, :, None] >> shifts) & 1                     # (B,n,m)
        x = 1.0 - 2.0 * bits
        if ch == "AWGN":
            y = x + sigma * rng.standard_normal(x.shape)
            hard = (y < 0).astype(np.int64)
        else:
            h = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
            w = sigma * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
            y = h * x + w
            hard = (np.real(np.conj(h) * y) < 0).astype(np.int64)  # coherent detection, perfect CSI
        rx = (hard << shifts).sum(axis=2)
        err = rx != cw
        wt = err.sum(axis=1)
        st["wt_gt_tau"] += int((wt > tau).sum())
        idx = np.nonzero(wt)[0]
        # error-free frames: every decoder returns the transmitted codeword (distance 0), Alg. 2 exits with nu=1
        nz = B - len(idx)
        st["nu_alg2"] += nz
        st["nu_full"] += nz * (q + 1)
        for b in idx:
            r = [int(t) for t in rx[b]]
            c = [int(t) for t in cw[b]]
            t0 = time.perf_counter()
            ca, nua, cf, nuf = C.decode_both(r)
            st["t_dec"] += time.perf_counter() - t0
            st["decoded"] += 1
            st["nu_alg2"] += nua
            st["nu_full"] += nuf
            st["fb"] += (nua > 1)
            st["mismatch"] += (ca != cf)
            st["fe_alg2"] += (ca != c)
            st["fe_full"] += (cf != c)
            est = [ca[i] for i in info] if ca is not None else [r[i] for i in info]  # failure: hard decisions
            st["be"] += sum(bin(est[j] ^ int(msg[b, j])).count("1") for j in range(k))
        st["frames"] += B
        if st["fe_alg2"] >= MAXFE:
            break
    st.update(code=name, channel=ch, ebn0=ebn0, n=n, k=k, q=q, m=m, gamma=F.name(g), N_gamma=Ng, seed=seed)
    return st

if __name__ == "__main__":
    names = list(make_codes())
    jobs = [(nm, ch, e) for nm in names for ch in SNR for e in SNR[ch]]
    t0 = time.time()
    with Pool(2) as P:
        res = P.map(run, jobs, chunksize=1)
    keys = ["code", "channel", "ebn0", "n", "k", "q", "m", "gamma", "N_gamma", "seed", "frames", "fe_alg2",
            "fe_full", "be", "nu_alg2", "nu_full", "fb", "mismatch", "wt_gt_tau", "decoded", "t_dec"]
    with open("results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for r in res:
            wr.writerow({kk: r[kk] for kk in keys})
    with open("sim.log", "w") as f:
        for r in res:
            fr = r["frames"]
            f.write(f"{r['code']:11s} {r['channel']:8s} {r['ebn0']:3d} dB frames={fr:8d} FE={r['fe_alg2']:4d} "
                    f"FER={r['fe_alg2']/fr:.3e} BER={r['be']/(fr*r['k']*r['m']):.3e} "
                    f"E[nu]_alg2={r['nu_alg2']/fr:.4f} E[nu]_full={r['nu_full']/fr:.1f} "
                    f"P_fb={r['fb']/fr:.3e} Pr(wt>tau)_emp={r['wt_gt_tau']/fr:.3e} mismatch={r['mismatch']} "
                    f"FE_full={r['fe_full']} decoded={r['decoded']} t/dec={1e3*r['t_dec']/max(1,r['decoded']):.2f}ms\n")
        f.write(f"total wall time {time.time()-t0:.0f} s\n")
    print(open("sim.log").read())
