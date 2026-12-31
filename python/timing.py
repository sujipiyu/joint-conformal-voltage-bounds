"""Run on an idle machine. One thread."""
import os; os.makedirs('results', exist_ok=True)
import json, time, numpy as np, platform; from feeders import *; from learn import *
def med(f, k): 
    t = []
    for _ in range(k): a = time.perf_counter(); f(); t.append(time.perf_counter()-a)
    return 1e3*float(np.median(t))
out = {}
for n in (33, 69, 141, 533):
    g = Feeder(n); r = np.random.default_rng(0); X = draw(2000, r); Y = g.simulate(X, r); t = time.perf_counter()
    f = train(X[:1500], Y[:1500], X[1500:], Y[1500:], 0, epochs=5); x = X[:1]; f(x)
    out[n] = dict(surrogate=med(lambda: f(x), 200), one=med(lambda: g.simulate(x, r), 30), mc=med(lambda: g.simulate(np.repeat(x, 500, 0), r), 20))
    print(n, out[n])
json.dump(dict(times=out, cpu=platform.processor()), open('results/timing.json', 'w'))
