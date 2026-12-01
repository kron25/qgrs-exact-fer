# Exact Error-Rate Analysis and Low-Complexity Decoding of Optimal Quasi-GRS Codes

Code and data for the paper

> L. M. Paul, F. Yang, and D. K. Waweru, "Exact Error-Rate Analysis and Low-Complexity Decoding of Optimal
> Quasi-Generalized Reed–Solomon Codes," submitted to *IEEE Transactions on Communications*.

Everything is plain Python 3 (finite-field arithmetic in `gf.py`, no external coding libraries).
Every number, table and figure in the paper can be regenerated from the scripts below; the simulation
results used in the paper are included, so the analysis and figures can be reproduced without rerunning
the Monte-Carlo simulations.

## Setup

```bash
pip install -r requirements.txt
```

Run all scripts from the repository root. Figures are written to `figures/`, logs to `logs/`.

## Core modules

| File | Contents |
|---|---|
| `gf.py` | Arithmetic in GF(2^m) (log/antilog tables) |
| `alg1.py` | Algorithm 1: subset-sum counts N_γ for all γ (recursion with the complement trick) |
| `qgrs.py` | Q-GRS codes C_γ, systematic encoder, Gao (bounded-distance) GRS decoder, Algorithm 2 and MSS-MLD; the codes of Section VIII (`make_codes`) |
| `fer_exact.py` | Theorem 2: tie set E_γ and exact FER on the binary-image channel |
| `modfade.py` | Section VII: scrambled Gray-QAM error model, block fading, position-dependent exact FER, Algorithm 2 |
| `sec7_codes.py` | Codes of Section VII (including the (32,28) code over F64 on V) |

## Paper results → scripts

| Paper item | Script | Output / data |
|---|---|---|
| Table I (codes, number of MDS γ, min N_γ) | `jcn_codes.py`, `search.py` (greedy sets) | `logs/jcn_codes.log`, `logs/search.log` |
| Table I, "all MDS codes confirmed" | `mds_minor_check.py` | `logs/mds_minor_check.log` |
| Table II (selection complexity) | `table2.py` | `logs/table2.log` |
| Remark 1 (non-GRS test, rank 4 vs 2) | `nongrs_test.py` | stdout |
| Theorem 1 (weight distributions, 56 codes) | `wd_check.py` | stdout |
| Algorithm 3 / Section V-D (refinement, K_γ, backtracking) | `refine_check.py`, `tie_vs_N.py` | `logs/refine_check.log`, `logs/tie_vs_N.log` |
| Theorem 2 validation, Figs. 6–7 | `fer_exact.py`, `fig_exact.py` | `results.csv`, `figures/fig_fer_exact_*.pdf` |
| Decoder behaviour behind Theorem 2 (exhaustive) | `decoder_check.py` | stdout |
| Proposition 2, Table III (gains, diversity) | `gains_table.py`, `asymptotics.py` | stdout |
| Proposition 3 (exact fallback probability) | `pfb_exact.py` | `logs/pfb_exact.log` |
| Table IV (multiplications per bit) | `ops_count.py` | `logs/ops_count.log` |
| Section VIII simulations (BPSK, AWGN/Rayleigh) | `sim.py`, `grs_baseline.py` | `results.csv`, `grs_results.csv` |
| Figs. 8–13 (BER, FER, E[ν]) | `plots_single.py` | `figures/fig_{ber,fer,nu}_*.pdf` |
| Section VII simulations (QAM, block fading) | `sim7.py` | `sim7_results.csv` |
| Section VII exact FER, Proposition 4, Figs. 3–5 | `exact7.py`, `summ7.py`, `fig7.py` | `exact7.json`, `fig7_numbers.json`, `figures/fig_qam_*.pdf`, `figures/fig_block.pdf` |
| Section VIII-E, longer codes | `longcodes.py`, `simlong.py` | `longcodes.json`, `simlong.csv`, `logs/simlong_cmp.log` |
| Table V, Fig. 14 (benchmarks, trade-off) | `bench.py`, `figtrade.py` | `bench.json`, `figures/fig_tradeoff.pdf` |

## Notes

- **Field polynomials.** β is a root of x³+x+1, x⁴+x+1, x⁵+x²+1 or x⁶+x+1; symbols are mapped to bits in the
  polynomial basis 1, β, …, β^{m−1}.
- **Evaluation sets.** V is the F₂-span of 1, β, …, β^{m−2}. The (28,24) evaluation vector of the JCN paper
  lists β²⁵ twice; the second entry is replaced by 1 (every replacement by an unused element gives the same N_γ).
- **Run times.** The analysis scripts run in seconds to minutes. The Monte-Carlo scripts (`sim.py`,
  `grs_baseline.py`, `sim7.py`, `simlong.py`) use `multiprocessing` and take from minutes (`sim7.py`,
  `simlong.py`) to many hours (`sim.py`, about 3×10⁷ frames). Seeds are fixed, so reruns reproduce the
  included CSV files.
- **Tie-breaking.** The decoders break ties in favour of the candidate found first (fixed order of μ); for a
  single competitor this loses the tie with probability exactly 1/2 for uniformly distributed messages.

## License

MIT (see `LICENSE`).
