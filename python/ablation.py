"""33-bus: network size, dropout and training-set size. 5 seeds."""
import os; os.makedirs('results', exist_ok=True)
import json, numpy as np; from feeders import *; from learn import *
g = Feeder(33); ns = g.nonslack; res = {}
def run(name, N=10000, **kw):
    r = []
    for sd in range(5):
        rng = np.random.default_rng(1000+sd); X = draw(N, rng); Y = g.simulate(X, rng); Z = draw(4000, rng); W = g.simulate(Z, rng); k = int(.6*N); v = int(.1*k)
        f = train(X[v:k], Y[v:k], X[:v], Y[:v], sd, **kw); s = np.maximum((Y[:v]-f(X[:v])).std(0), 1e-5); P = f(Z)
        q = cq((np.abs(W-P)/s)[:2000][:,ns].max(1)); m = score(P[2000:]-q*s, P[2000:]+q*s, W[2000:], g.vlim, ns)
        r.append([1e3*np.sqrt(((W-P)[2000:][:,ns]**2).mean()), m['joint'], m['width']])
    res[name] = [np.mean(r, 0).tolist(), np.std(r, 0, ddof=1).tolist()]; print(name, np.round(res[name][0], 3), flush=True); json.dump(res, open('results/ablation.json', 'w'))
for h in [(128,), (128,128), (128,128,64), (128,128,64,32), (64,64,32), (256,256,128)]: run('layers '+'-'.join(map(str, h)), hidden=h)
for d in (.05, .15, .25): run(f'dropout {d:g}', dropout=d)
for N in (1000, 2000, 5000, 20000): run(f'N {N}', N=N)
