class GF:
    def __init__(self, m, poly):
        self.m, self.q = m, 1 << m
        self.exp = [0]*(2*self.q); self.log = [0]*self.q
        x = 1
        for i in range(self.q-1):
            self.exp[i] = x; self.log[x] = i
            x <<= 1
            if x & self.q: x ^= poly
        for i in range(self.q-1, 2*self.q): self.exp[i] = self.exp[i-(self.q-1)]
    def mul(self, a, b): return 0 if a == 0 or b == 0 else self.exp[self.log[a]+self.log[b]]
    def inv(self, a): return self.exp[(self.q-1-self.log[a]) % (self.q-1)]
    def pw(self, a, e): return 1 if e == 0 else (0 if a == 0 else self.exp[(self.log[a]*e) % (self.q-1)])
    def b(self, i): return self.exp[i % (self.q-1)]
    def name(self, a): return "0" if a == 0 else ("1" if a == 1 else f"b^{self.log[a]}")
