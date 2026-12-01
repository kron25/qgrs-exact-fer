"""Q-GRS codes C_gamma over GF(2^m): encoder, Gao (Berlekamp-Welch type) GRS decoder,
Algorithm 2 (early-terminated) and the (q^m+1)-candidate decoder (= MSS-MLD of [CYXP25]).
Polynomials are lists of field elements (ints), lowest degree first. Characteristic 2."""
from gf import GF
from alg1 import alg1

def deg(p):
    for i in range(len(p) - 1, -1, -1):
        if p[i]:
            return i
    return -1

class QGRS:
    def __init__(self, F, alpha, v, k, gamma):
        self.F, self.alpha, self.v, self.k, self.gamma = F, list(alpha), list(v), k, gamma
        self.n, self.q = len(alpha), F.q
        q = self.q
        self.EXP, self.LOG = F.exp, F.log
        assert len(set(alpha)) == self.n
        # g0 = prod (x - a_i)
        g0 = [1]
        for a in alpha:
            g0 = self.pmul(g0, [a, 1])
        self.g0 = g0
        # Lagrange basis P_i(x) = L_i(x)/L_i(a_i), divided also by v_i (so g1 = sum r_i P_i interpolates r_i/v_i)
        self.P = []
        for i, a in enumerate(alpha):
            Li, _ = self.pdivmod(g0, [a, 1])
            den = self.peval(Li, a)
            c = F.inv(F.mul(den, v[i]))
            self.P.append([F.mul(c, x) for x in Li] + [0] * (self.n - len(Li)))
        # h_gamma = gamma x^{k-1} + x^k
        self.h = [0] * (k - 1) + [gamma, 1]
        self.hvec = [F.mul(v[i], self.peval(self.h, a)) for i, a in enumerate(alpha)]
        # generator matrix rows ev(1..x^{k-2}), ev(h_gamma)
        G = [[F.mul(v[i], F.pw(a, j)) for i, a in enumerate(alpha)] for j in range(k - 1)] + [self.hvec[:]]
        self.G = G
        self.Gsys, self.info = self.systematic(G)

    # ---------- field / polynomial helpers ----------
    def mul(self, a, b):
        return 0 if a == 0 or b == 0 else self.EXP[self.LOG[a] + self.LOG[b]]

    def pmul(self, a, b):
        r = [0] * (len(a) + len(b) - 1)
        E, L = self.EXP, self.LOG
        for i, x in enumerate(a):
            if x:
                lx = L[x]
                for j, y in enumerate(b):
                    if y:
                        r[i + j] ^= E[lx + L[y]]
        return r

    def pdivmod(self, a, b):
        E, L, q1 = self.EXP, self.LOG, self.q - 1
        a = a[:]
        db = deg(b)
        if db < 0:
            raise ZeroDivisionError
        lb = L[b[db]]
        da = deg(a)
        if da < db:
            return [0], a
        Q = [0] * (da - db + 1)
        for i in range(da, db - 1, -1):
            if a[i]:
                c = E[(L[a[i]] - lb) % q1]
                Q[i - db] = c
                lc = L[c]
                for j in range(db + 1):
                    if b[j]:
                        a[i - db + j] ^= E[lc + L[b[j]]]
        return Q, a[:db] if db > 0 else [0]

    def padd(self, a, b):
        if len(a) < len(b):
            a, b = b, a
        r = a[:]
        for i, y in enumerate(b):
            r[i] ^= y
        return r

    def peval(self, p, x):
        r = 0
        for c in reversed(p):
            r = self.mul(r, x) ^ c
        return r

    def systematic(self, G):
        F, k, n = self.F, len(G), len(G[0])
        M = [row[:] for row in G]
        piv = []
        r = 0
        for c in range(n):
            if r == k:
                break
            p = next((i for i in range(r, k) if M[i][c]), None)
            if p is None:
                continue
            M[r], M[p] = M[p], M[r]
            inv = F.inv(M[r][c])
            M[r] = [F.mul(inv, x) for x in M[r]]
            for i in range(k):
                if i != r and M[i][c]:
                    f = M[i][c]
                    M[i] = [x ^ F.mul(f, y) for x, y in zip(M[i], M[r])]
            piv.append(c)
            r += 1
        assert r == k
        return M, piv

    def encode(self, msg):
        c = [0] * self.n
        for j, mj in enumerate(msg):
            if mj:
                row = self.Gsys[j]
                for i in range(self.n):
                    c[i] ^= self.mul(mj, row[i])
        return c

    # ---------- decoding ----------
    def interp(self, r):
        """g1 with g1(a_i) = r_i / v_i, deg < n."""
        g = [0] * self.n
        E, L = self.EXP, self.LOG
        for ri, Pi in zip(r, self.P):
            if ri:
                lr = L[ri]
                for j, c in enumerate(Pi):
                    if c:
                        g[j] ^= E[lr + L[c]]
        return g

    def gao(self, g1, kk):
        """Gao's decoder for GRS_{n,kk}: returns message polynomial f (deg < kk) or None."""
        n = self.n
        r0, r1 = self.g0, g1
        u0, u1 = [0], [1]
        thr = (n + kk) / 2.0
        while deg(r1) >= thr:
            Q, R = self.pdivmod(r0, r1)
            r0, r1 = r1, R
            u0, u1 = u1, self.padd(u0, self.pmul(Q, u1))
        f, rem = self.pdivmod(r1, u1)
        if deg(rem) >= 0 or deg(f) >= kk:
            return None
        f = f + [0] * (kk - len(f))
        return f[:kk]

    def ev(self, f):
        return [self.mul(self.v[i], self.peval(f, a)) for i, a in enumerate(self.alpha)]

    def dist(self, a, b):
        return sum(1 for x, y in zip(a, b) if x != y)

    def member(self, F):
        """F has length k+1 (coeffs F_0..F_k): F_{k-1} == gamma * F_k."""
        return F[self.k - 1] == self.mul(self.gamma, F[self.k])

    def decode_both(self, r):
        """Runs MSS-MLD / (q+1)-candidate decoder and derives Algorithm 2 from the same calls.
        Returns (c_alg2, nu_alg2, c_full, nu_full). c = None means failure."""
        k, q = self.k, self.q
        g1 = self.interp(r)
        F = self.gao(g1, k + 1)                         # Step 1 / line 1 of Alg. 2
        first = None
        if F is not None and self.member(F):
            first = self.ev(F)
        # q decodings in GRS_{n,k-1} of r - mu*h  (interp is linear: g1 - mu*h_gamma)
        cands = []
        if first is not None:
            cands.append(first)                            # MSS-MLD Step 2: c_hat saved in Upsilon
        fb = []
        h = self.h
        for mu in range(q):
            gm = g1[:]
            if mu:
                for j, c in enumerate(h):
                    if c:
                        gm[j] ^= self.mul(mu, c)
            P = self.gao(gm, k - 1)
            if P is not None:
                c = self.ev(P)
                if mu:
                    c = [x ^ self.mul(mu, y) for x, y in zip(c, self.hvec)]
                fb.append(c)
        cands += fb
        def best(L):
            if not L:
                return None
            ds = [self.dist(r, c) for c in L]
            return L[ds.index(min(ds))]
        c_full = best(cands)
        if first is not None:
            return first, 1, c_full, q + 1
        return best(fb), q + 1, c_full, q + 1

def make_codes():
    """Codes of Table I used in Section V."""
    out = {}
    F16 = GF(4, 0b10011); F32 = GF(5, 0b100101); F8 = GF(3, 0b1011)
    for name, F, n, k in [("8_4", F16, 8, 4), ("16_12", F32, 16, 12)]:
        V = list(range(F.q // 2))            # F2-span of 1,b,..,b^{m-2} in the polynomial basis
        N = alg1(F, V, k)
        mds = [g for g in range(F.q) if N[g] == 0]
        nz = min(x for x in N if x > 0)
        nmds = [g for g in range(F.q) if N[g] == nz]
        gm = min(mds, key=lambda g: F.log[g] if g else -1)
        gn = min(nmds, key=lambda g: F.log[g] if g else -1)
        out[name + "_MDS"] = (F, V, [1] * n, k, gm, N[gm])
        out[name + "_NMDS"] = (F, V, [1] * n, k, gn, N[gn])
    # JCN (7,5) over F8: alpha=[g^2,g^6,g^3,g,g^5,1,g^4], u=[1,1,g,g^2,g,1,g^2], h4=0
    b = F8.b
    alpha = [b(2), b(6), b(3), b(1), b(5), 1, b(4)]
    v = [1, 1, b(1), b(2), b(1), 1, b(2)]
    N = alg1(F8, alpha, 5)
    out["7_5_MDS"] = (F8, alpha, v, 5, 0, N[0])
    return out
