"""python study.py <feeder> <seeds>  -> results/main_<feeder>.json"""
import sys, json, time, os, numpy as np
from feeders import *; from learn import *
n, seeds = int(sys.argv[1]), int(sys.argv[2]); g = Feeder(n); ns = g.nonslack; os.makedirs('results', exist_ok=True); out = []
def mc_bands(Z, mr, m=500):
    """500 load flows at each known input: per-bus band, joint band, joint lower bound, mean, spread"""
    lo, hi, lj, hj, l1, mu, sg = out = [np.empty((len(Z), g.n)) for _ in range(7)]
    for i in range(len(Z)):
        V = g.simulate(np.repeat(Z[i:i+1], m, 0), mr); c = V.mean(0); d = V-c; sm = np.maximum(d.std(0), 1e-9)
        lo[i], hi[i] = np.quantile(V, [.025, .975], axis=0); mu[i], sg[i] = c, sm
        h = cq((np.abs(d)/sm)[:,ns].max(1)); lj[i], hj[i] = c-h*sm, c+h*sm; l1[i] = c-cq((-d/sm)[:,ns].max(1))*sm
    return out

for sd in range(seeds):
    t0 = time.time(); rng = np.random.default_rng(1000+sd); X = draw(10000, rng); Y = g.simulate(X, rng); p = rng.permutation(10000)
    fi, va, ca, te = p[:5400], p[5400:6000], p[6000:8000], p[8000:]
    f = train(X[fi], Y[fi], X[va], Y[va], sd); fq = train(X[fi], Y[fi], X[va], Y[va], sd, quantiles=(.025,.975))
    Rv = Y[va]-f(X[va]); s = np.maximum(Rv.std(0), 1e-5); Pc = f(X[ca]); Pt = f(X[te]); Rc = Y[ca]-Pc; inf = np.full_like(Pt, np.inf)
    lq, hq = fq(X[te]); lc, hc = fq(X[ca])
    B = {}
    q = cq(np.abs(Rc[:,ns]).max(1)); B['CP joint, uniform'] = (Pt-q, Pt+q)
    q = cq((np.abs(Rc)/s)[:,ns].max(1)); B['CP joint, scaled'] = (Pt-q*s, Pt+q*s)
    q = cq((-Rc/s)[:,ns].max(1)); B['CP joint, lower only'] = (Pt-q*s, inf)
    q = cq(np.abs(Rc)); B['CP per bus'] = (Pt-q, Pt+q)
    B['Surrogate only'] = (Pt, Pt)
    B['QRNN'] = (lq, hq); q = cq((np.maximum(lc-Y[ca], Y[ca]-hc)/s)[:,ns].max(1)); B['CQR joint, scaled'] = (lq-q*s, hq+q*s)
    # conditional Monte Carlo, 500 runs per test input, nominal noise model
    mr = np.random.default_rng(5000+sd)
    mc = mc_bands(X[te], mr); lo, hi, lj, hj, l1 = mc[:5]
    B['MC per bus'] = (lo, hi); B['MC joint, scaled'] = (lj, hj); B['MC joint, lower only'] = (l1, inf)
    if n == 33 and sd < 3:
        from sklearn.gaussian_process import GaussianProcessRegressor as GP; from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
        i = fi[:1000]; mx, sx = X[fi].mean(0), X[fi].std(0); a, b = np.array(Pt), np.array(Pt); tg = time.time()
        for j in np.where(ns)[0]:
            m = GP(ConstantKernel(1.)*RBF(np.ones(6)*3, (.05, 1e3))+WhiteKernel(.01, (1e-7, 1)), normalize_y=True).fit((X[i]-mx)/sx, Y[i,j])
            u, v = m.predict((X[te]-mx)/sx, return_std=True); a[:,j], b[:,j] = u-1.96*v, u+1.96*v
        B['GP (ARD)'] = (a, b)
    r = dict(seed=sd, rmse=1e3*np.sqrt(((Y[te]-Pt)[:,ns]**2).mean()), r2=1-((Y[te]-Pt)[:,ns]**2).sum()/((Y[te][:,ns]-Y[te][:,ns].mean())**2).sum(),
             methods={k: score(*b, Y[te], g.vlim, ns) for k, b in B.items()}, shift={}, ncal={}, levels={})
    for al in (.1, .05, .01):
        q = cq((np.abs(Rc)/s)[:,ns].max(1), al); r['levels'][str(al)] = score(Pt-q*s, Pt+q*s, Y[te], g.vlim, ns)
    # the field differs from the simulator: MC keeps the nominal noise model, CP is recalibrated on 500 field samples
    sr = np.random.default_rng(9000+sd); Xf = draw(2000, sr); mf, sf = mc_bands(Xf[:500], mr)[5:]; lf, hf = fq(Xf[:500])
    for nm, kw in SHIFTS.items():
        sr = np.random.default_rng(9100+sd); Yt = g.simulate(X[te], sr, **kw); Yf = g.simulate(Xf, sr, **kw); Rf = Yf-f(Xf)
        e = r['shift'][nm] = {'MC joint, nominal model': score(lj, hj, Yt, g.vlim, ns), 'MC lower, nominal model': score(l1, inf, Yt, g.vlim, ns),
                              'CP joint, not recalibrated': score(*B['CP joint, scaled'], Yt, g.vlim, ns)}
        q = cq((np.abs(Rf[:500])/s)[:,ns].max(1)); e['CP joint, recalibrated'] = score(Pt-q*s, Pt+q*s, Yt, g.vlim, ns)
        q = cq((-Rf[:500]/s)[:,ns].max(1)); e['CP lower, recalibrated'] = score(Pt-q*s, inf, Yt, g.vlim, ns)
        q = cq((np.abs(Yf[:500]-mf)/sf)[:,ns].max(1)); e['MC joint, recalibrated'] = score(mc[5]-q*mc[6], mc[5]+q*mc[6], Yt, g.vlim, ns)
        q = cq((np.maximum(lf-Yf[:500], Yf[:500]-hf)/s)[:,ns].max(1)); e['CQR joint, recalibrated'] = score(lq-q*s, hq+q*s, Yt, g.vlim, ns)
        if nm == 'Common load error (5%)':
            for nc in (20, 50, 100, 200, 500, 1000, 2000):
                q = cq((np.abs(Rf[:nc])/s)[:,ns].max(1)); r['ncal'][nc] = score(Pt-q*s, Pt+q*s, Yt, g.vlim, ns)
    out.append(r); json.dump(out, open(f'results/main_{n}.json', 'w')); print(n, sd, round(time.time()-t0), 's rmse %.3f' % r['rmse'], flush=True)
    if sd == 0: np.savez_compressed(f'results/seed0_{n}.npz', Yt=Y[te], Pt=Pt, Rc=Rc, s=s, Xt=X[te], day_true=g.simulate(day(), rng, noise=False), day_pred=f(day()), ns=ns)
