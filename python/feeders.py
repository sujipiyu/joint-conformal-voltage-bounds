"""Radial feeders, batched backward-forward sweep, and the stochastic EV scenario model."""
import os, numpy as np, scipy.io as sio
from scipy.stats import qmc
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
EV_UTIL = np.array([.05,.04,.03,.03,.04,.06,.08,.15,.25,.30,.35,.40,.38,.35,.40,.55,.75,.90,1.,.95,.80,.60,.35,.15])
BASE_UTIL = np.array([.50,.45,.42,.40,.42,.50,.60,.75,.85,.88,.90,.92,.90,.88,.87,.88,.90,.92,.95,.93,.88,.80,.70,.58])
VLIM = {33: .93, 69: .93, 141: .93, 533: .95}
NOMINAL = dict(load=.03, common=0., soc=.10, z=.01, zbias=0., meas=.0005, heavy=False)
SHIFTS = {
 'Nominal': {},
 'Load noise doubled (6%)': dict(load=.06),
 'Common load error (5%)': dict(common=.05),
 'Heavy-tailed load noise (t3)': dict(heavy=True, load=.06),
 'Line impedance +5%': dict(zbias=.05),
 'Arrival SoC spread doubled': dict(soc=.20),
}

class Feeder:
    def __init__(self, n):
        self.n = n; self.vlim = VLIM[n]
        if n == 33:
            b = np.loadtxt(f'{D}/feeder33.csv', delimiter=','); S = 1.; Zb = 12.66**2/S
            ids = np.arange(1, 34); P = np.zeros(33); Q = np.zeros(33)
            t = b[:,1].astype(int)-1; P[t] = b[:,4]/1e6; Q[t] = b[:,5]/1e6
            br = np.c_[b[:,:2], b[:,2:4]/Zb]; root = 1; phases = 1
        else:
            m = sio.loadmat(f"{D}/{ {69:'case69',141:'case141',533:'case533mt_hi'}[n]}.mat")
            B, L, S = m['B'], m['L'], float(m['S'].item()); L = L[L[:,10] > 0]
            ids = B[:,0].astype(int); P = B[:,2]/S; Q = B[:,3]/S; br = L[:,:4]; root = int(B[B[:,1]==3][0,0])
            phases = 3 if n == 533 else 1          # the 533-bus file is per phase
        ix = {b: i for i, b in enumerate(ids)}; adj = [[] for _ in ids]
        for f, t, r, x in br:
            a, b = ix[int(f)], ix[int(t)]; adj[a].append((b, r, x)); adj[b].append((a, r, x))
        order = [ix[root]]; seen = set(order); F, T, R, X = [], [], [], []
        for u in order:
            for v, r, x in adj[u]:
                if v not in seen: seen.add(v); order.append(v); F.append(u); T.append(v); R.append(r); X.append(x)
        assert len(br) == len(ids)-1 == len(T), 'feeder must be radial and connected'
        self.ids, self.P, self.Q, self.S = ids, P, Q, S; self.root = ix[root]
        self.f, self.t, self.r, self.x, self.nl = F, T, np.array(R), np.array(X), len(T)
        self.nonslack = np.arange(len(ids)) != self.root
        self.p_station = 20*.022/phases/S           # 20 chargers of 22 kW
        if n == 33: st = [5,12,18,24,30]
        elif n == 69: st = [7,20,35,50,61]
        else:                                       # evenly spaced over load buses, in order from the substation
            ld = [ids[v] for v in order if P[v] > 0]; k = {141: 15, 533: 60}[n]
            st = [ld[i] for i in np.linspace(0, len(ld)-1, k).round().astype(int)]
        self.stations = st; self.ev = np.array([ix[s] for s in st]); self.group = np.arange(len(st)) % 5

    def solve(self, P, Q, r, x, tol=1e-6):
        """Rows are scenarios. Returns voltage magnitudes, same row order."""
        P, Q, r, x = P.T, Q.T, r.T, x.T; m = P.shape[1]; V = np.ones((self.n, m))
        Pb = np.empty((self.nl, m)); Qb = Pb.copy()
        for _ in range(100):
            V0 = V.copy(); Ps = P.copy(); Qs = Q.copy()
            for k in range(self.nl-1, -1, -1):
                i, j = self.f[k], self.t[k]; Pb[k] = Ps[j]; Qb[k] = Qs[j]
                s = (Pb[k]**2+Qb[k]**2)/np.maximum(V[j]**2, .25)
                Pb[k] += r[k]*s; Qb[k] += x[k]*s; Ps[i] += Pb[k]; Qs[i] += Qb[k]
            for k in range(self.nl):
                v = V[self.f[k]]**2
                V[self.t[k]] = np.sqrt(np.maximum(v-2*(r[k]*Pb[k]+x[k]*Qb[k])+(r[k]**2+x[k]**2)*(Pb[k]**2+Qb[k]**2)/v, .25))
            if np.abs(V-V0).max() < tol: break
        else: raise RuntimeError('load flow did not converge')
        return V.T

    def simulate(self, X, rng, noise=True, **kw):
        c = {**NOMINAL, **kw}; m = len(X); g = rng.standard_normal; z = float(noise)
        if c['heavy']: ln = lambda: rng.standard_t(3, (m, self.n))/np.sqrt(3)
        else:          ln = lambda: g((m, self.n))
        com = 1+z*c['common']*g((m, 1))
        P = self.P*X[:,3:4]*com*(1+z*c['load']*ln()); Q = self.Q*X[:,3:4]*com*(1+z*c['load']*ln())
        soc = np.clip(X[:,4]+z*c['soc']*g(m), .1, .9)
        pe = X[:,1]*self.p_station*X[:,2]*EV_UTIL[X[:,0].astype(int)]*(1-soc)
        E = (self.group[None] < X[:,5:6])*pe[:,None]
        P[:,self.ev] += E; Q[:,self.ev] += E*np.tan(np.arccos(.95))
        zf = lambda a: a*(1+z*c['zbias'])*(1+z*c['z']*g((m, self.nl)))
        V = self.solve(P, Q, zf(self.r), zf(self.x)) + z*c['meas']*g((m, self.n))
        V[:,self.root] = 1.; return V

def draw(m, rng):
    """hour, penetration, charging power fraction, base load, mean SoC, active station groups"""
    u = qmc.LatinHypercube(6, seed=rng).random(m)
    return np.c_[np.floor(24*u[:,0]), u[:,1], .2+.8*u[:,2], .3+.7*u[:,3], .2+.6*u[:,4], 1+np.floor(5*u[:,5])]

def day(pen=.30):
    return np.c_[np.arange(24), np.full(24, pen), np.full(24, .6), BASE_UTIL, np.full(24, .4), np.full(24, 5)]
