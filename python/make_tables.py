"""Prints Tables 2-11 of the paper from the result files. Run from the python folder: python make_tables.py"""
import json, re, subprocess, numpy as np; from feeders import SHIFTS
import pandas as pd, sys, os
RUN = EX = '../results/matlab'; PEND = False; FD = (33, 69, 141, 533)      # folder with the MATLAB results
_d = pd.read_csv(f'{RUN}/all_results.csv'); _c = dict(joint='joint', perbus='bus', width='width', missed='miss', precision='prec', recall='rec', f1='f1', violations='viol')
if PEND: _d = _d[_d.method != 'GP (ARD)']
M = {}
for n in FD:
    M[n] = []
    for sd, q in _d[_d.feeder == n].groupby('seed'):
        r = dict(seed=sd, methods={}, shift={}, ncal={})
        for w in q.to_dict('records'):
            v_ = {b: w[a] for a, b in _c.items()}
            if w['section'] == 'fit': r['rmse'] = w['joint']
            elif w['section'] == 'main': r['methods'][w['method']] = v_
            elif w['section'] == 'field': r['shift'].setdefault(w['condition'], {})[w['method']] = v_
            else: r['ncal'][str(int(w['condition']))] = v_
        M[n].append(r)
_t = pd.read_csv(f'{RUN}/timing.csv'); T = dict(times={str(int(a.buses)): dict(surrogate=a.surrogate_ms, one=a.one_loadflow_ms, mc=a.mc500_ms) for a in _t.itertuples()})
A = {a.configuration: ([a.rmse, a.joint, a.width], [a.rmse_sd, a.joint_sd, a.width_sd]) for a in pd.read_csv(f'{RUN}/ablation.csv').itertuples()}
_y = pd.read_csv(f'{RUN}/day.csv'); DY = dict(viol=int(_y.violation.sum()), alarm=int(_y.alarm.sum()), fn=int((_y.violation & (1-_y.alarm)).sum()), fp=int((_y.alarm & (1-_y.violation)).sum()))
P = {n: json.load(open(f'../results/python/main_{n}.json')) for n in FD}                    # independent Python run
_g = [abs(np.mean([r['methods'][m]['joint'] for r in P[n] if m in r['methods']])-np.mean([r['methods'][m]['joint'] for r in M[n] if m in r['methods']])) for n in FD for m in M[n][0]['methods']]
_g += [abs(np.mean([r['shift'][s_][m]['joint'] for r in P[n]])-np.mean([r['shift'][s_][m]['joint'] for r in M[n]])) for n in FD for s_ in SHIFTS for m in M[n][0]['shift'][s_]]
AGREE = max(_g); print('largest gap between implementations', AGREE)
S = {n: len(M[n]) for n in FD}
def v(n, m, k): a = [r['methods'][m][k] for r in M[n] if m in r['methods']]; return np.mean(a), np.std(a, ddof=1)
def sh(n, s, m, k='joint'): return np.mean([r['shift'][s][m][k] for r in M[n]])
def nc(n, i, k): a = [r['ncal'][str(i)][k] for r in M[n]]; return np.mean(a), np.std(a, ddof=1)
def rng(f, d=1): a = [f(n) for n in FD]; return f'{min(a):.{d}f}–{max(a):.{d}f}'
def table(h, rows, w): 
    return '|'+'|'.join(h)+'|\n|'+'|'.join((':' if i == 0 else ':')+'-'*x+('' if i == 0 else ':') for i, x in enumerate(w))+'|\n'+'\n'.join('|'+'|'.join(map(str, r))+'|' for r in rows)+'\n'
METH = ['CP per bus','MC per bus','QRNN','GP (ARD)','CP joint, uniform','CP joint, scaled','CQR joint, scaled','MC joint, scaled']
t_cov = table(['Method']+[f'{n} buses' for n in FD], [[m]+[('%.1f / %.2f' % (v(n,m,'joint')[0], v(n,m,'width')[0])) if any(m in r['methods'] for r in M[n]) else '–' for n in FD] for m in METH], [26,16,16,16,16])
AM = ['Surrogate only','CP per bus','CP joint, uniform','CP joint, scaled','CP joint, lower only','CQR joint, scaled','MC joint, lower only']
t_al = table(['Method','33: missed (%)','33: precision','33: F1','141: missed (%)','141: precision','141: F1'], [[m]+[x for n in (33,141) for x in ('%.2f' % v(n,m,'miss')[0], '%.3f' % v(n,m,'prec')[0], '%.3f' % v(n,m,'f1')[0])] for m in AM], [24,14,12,10,14,12,10])
SM = ['MC joint, nominal model','CP joint, not recalibrated','CP joint, recalibrated','CQR joint, recalibrated','MC joint, recalibrated']
t_sh = table(['Condition in the field','MC, nominal model','CP, not recalibrated','CP, recalibrated','CQR, recalibrated','MC, recalibrated'], [[s]+['%.1f / %.1f' % (np.mean([sh(n,s,m) for n in FD]), np.mean([sh(n,s,m,'width') for n in FD])) for m in SM] for s in SHIFTS], [28,14,14,14,14,14])
t_fd = table(['Feeder','Source','Load (MW)','Lowest base-case voltage (pu)','EV stations','EV capacity (MW)','Limit (pu)','Scenarios with a violation (%)'],
  [[f'{n} buses',src,ld,mv,ev,cap,lim,'%.1f' % v(n,'CP joint, scaled','viol')[0]] for n,src,ld,mv,ev,cap,lim in ((33,'Baran and Wu, 1989','3.72','0.9131','5','2.2','0.93'),(69,'Baran and Wu, 1989','3.80','0.9092','5','2.2','0.93'),(141,'Khodr et al., 2008','11.94','0.9279','15','6.6','0.93'),(533,'Malmer and Thorin, 2023','44.62','0.9587','60','26.4','0.95'))], [12,10,10,16,10,12,10,16])
tm = T['times']; t_tm = table(['Feeder','Surrogate, one input (ms)','One load flow (ms)','500 load flows, batched (ms)'], [[f'{n} buses']+['%.2f' % tm[str(n)]['surrogate'],'%.2f' % tm[str(n)]['one'],'%.1f' % tm[str(n)]['mc']] for n in FD], [14,20,20,22])
lab = {'layers 128':'One hidden layer, 128','layers 128-128':'Two, 128-128','layers 128-128-64':'Three, 128-128-64 (used)','layers 128-128-64-32':'Four, 128-128-64-32','layers 64-64-32':'Three, 64-64-32','layers 256-256-128':'Three, 256-256-128','dropout 0.05':'Dropout 5%','dropout 0.15':'Dropout 15%','dropout 0.25':'Dropout 25%','N 1000':'1,000 scenarios','N 2000':'2,000 scenarios','N 5000':'5,000 scenarios','N 20000':'20,000 scenarios'}
t_ab = table(['Configuration','RMSE (mpu)','Joint coverage (%)','Mean width (mpu)'], [[lab[k],'%.2f ± %.2f' % (a[0],b[0]),'%.1f ± %.1f' % (a[1],b[1]),'%.2f ± %.2f' % (a[2],b[2])] for k,(a,b) in A.items()], [28,16,18,18])
rm = {n: np.mean([r['rmse'] for r in M[n]]) for n in FD}
sav = lambda n: 100*(1-v(n,'CP joint, scaled','width')[0]/v(n,'CP joint, uniform','width')[0])
allrec = [sh(n,s,'CP joint, recalibrated') for n in FD for s in SHIFTS]; mis = [s for s in SHIFTS if s != 'Nominal']
mcm = [(sh(n,s,'MC joint, nominal model'),n,s) for n in FD for s in mis]; lo = min(mcm); hi = max(mcm)
mslo = [100*0+v(n,'CP joint, lower only','miss')[0] for n in FD]; msp = [v(n,'Surrogate only','miss')[0] for n in FD]
imp = 'Line impedance +5%'; com = 'Common load error (5%)'
_pb = [v(n,m,'joint')[0] for n in FD for m in ('CP per bus','MC per bus','QRNN','GP (ARD)') if any(m in r['methods'] for r in M[n])]; D = dict(perbus_lo=min(_pb), perbus_hi=max(_pb))
import csv
RR = {}
for w in csv.reader(open(f'{RUN}/real_results.csv')):
    if w[0] == 'predictor': continue
    RR.setdefault(w[1], {})[w[0]] = [float(z) for z in w[2:]]
_ix = dict(joint=0, worst=1, width=2, inf=3, missed=4, point=5, alarm=6, false=7)
def rl(b, k, how='mean', who='Network'):
    a = [z[_ix[k]] for n_, z in RR[b].items() if n_.startswith(who)]; return dict(mean=np.mean, min=np.min, max=np.max)[how](a)
ONCE, DAY, ADA, PB = 'Joint, calibrated once', 'Joint, daily, last 500', 'Joint, daily, last 500, adaptive level', 'Per bus, daily, last 500'
rms = lambda who, i: np.mean([z[i] for n_, z in RR['RMSE'].items() if n_.startswith(who)])
t_real = table(['Predictor and band','Joint coverage (%)','Worst week (%)','Mean width (mpu)','Missed (%)','False alarms (%)'],
  [[f'{lb}: {bn}', '%.1f' % rl(b,'joint',who=w), '%.1f' % rl(b,'worst','min',who=w), '%.2f' % rl(b,'width',who=w), '%.2f' % rl(b,'missed',who=w), '%.1f' % rl(b,'false',who=w)]
   for lb, w in (('Network','Network'),('Ridge','Ridge')) for b, bn in ((PB,'per bus, daily'),(ONCE,'joint, once'),(DAY,'joint, daily'),(ADA,'joint, adaptive'))], [30,16,14,14,12,16])
print('width saving', {n: round(sav(n),1) for n in FD}); print('MC mismatch', lo, hi); print('rec', min(allrec), max(allrec)); print('rmse', rm)

X = pd.read_csv(f'{EX}/extra.csv', dtype={'setting': str}); XA = X[X.part == 'A']; XB = X[X.part == 'B']
NS = {k: w for k, w in zip((2, 3, 4, 5, 10), ('two', 'three', 'four', 'five', 'ten'))}[XA.seed.nunique()]
def ex(n, an, st, m, c='joint'):
    q = XA[(XA.feeder == n) & (XA.analysis == an) & (XA.setting == st) & (XA.method == m)][c]; assert len(q) == XA.seed.nunique(), (n, an, st, m, len(q)); return q.mean()
def bx(an, st, m, c='joint'):
    q = XB[(XB.analysis == an) & (XB.setting == st) & (XB.method == m)][c]; assert len(q) in (1, XB.seed.max()), (an, st, m); return q.mean()
co = lambda n, c: ex(n, 'correlation', 'mean', 'errors', c); hb = lambda an, h: bx(an, str(h), 'Network')
def rg(a, d=0, s='–'): a = [f'{z:.{d}f}' for z in (min(a), max(a))]; return a[0] if a[0] == a[1] else s.join(a)
evr = lambda m: rg([ex(n, 'ev power', '0.12-1', m) for n in FD]); wd = lambda n: 100*(ex(n, 'overall', 'all', 'Grouped', 'width')/ex(n, 'overall', 'all', 'Joint', 'width')-1)
cell = lambda a, b: '–' if not np.isfinite(b) else '%.1f / %.2f' % (a, b)
t_noise = table(['Quantity','Nominal model','Changed field condition'], [['Independent load error, standard deviation','3%','6%'],['Load error common to all loads, standard deviation','None','5%'],['Shape of the load error','Gaussian','Student, 3 degrees of freedom, scale as for 6%'],
 ['Line impedance error','1% (random)','All lines 5% higher'],['State-of-charge deviation','0.10','0.20'],['Measurement error, standard deviation','0.5 mpu','Unchanged']], [34,18,34])
_w = pd.read_csv(f'{EX}/week.csv').half_width; _f = _w[np.isfinite(_w)]; _i = int(np.isinf(_w).sum()); _k = int(np.argmax(np.isinf(_w)))
assert _i and np.isinf(_w[_k:_k+_i]).all() and _k // 96 == 2      # wording below describes one unbounded spell late on the third day
WK = f'Near the end of the third day a series of errors made it unbounded for {_i} intervals, or {_i/4:g} hours. It then returned at a half-width of {1e3*_w[_k+_i]:.1f} mpu, against {1e3*_w[0]:.1f} mpu at the start of the week, and narrowed slowly.'
LV = ('80','90','95','98','99')
t_lev = table(['Level (%)']+[f'{n}: {b}' for n in (33, 533) for b in ('joint','per bus','Bonferroni')], [[l]+[cell(ex(n,'level',l,m), ex(n,'level',l,m,'width')) for n in (33,533) for m in ('Joint','Per bus','Bonferroni')] for l in LV], [10,15,15,15,15,15,15])
EL = (('0-0.01','Below 1%'),('0.01-0.03','1–3%'),('0.03-0.06','3–6%'),('0.06-0.12','6–12%'),('0.12-1','Above 12%'))
t_ev = table(['Feeder and calibration']+[b for _, b in EL]+['All'], [[f'{n}: {lb}']+['%.1f / %.1f' % (ex(n,'ev power',e,m), ex(n,'ev power',e,m,'width')) for e, _ in EL]+['%.1f / %.1f' % (ex(n,'overall','all',m), ex(n,'overall','all',m,'width'))] for n in FD for m, lb in (('Joint','one quantile'),('Grouped','by charging level'))], [26,13,13,13,13,13,13])
sr_ = lambda an, st: ['%.1f' % bx(an,st,'Network'), '%.2f' % bx(an,st,'Network','width'), '%.1f' % bx(an,st,'Network','share'), '%.1f' % bx(an,st,'Ridge'), '%.2f' % bx(an,st,'Ridge','width'), '%.1f' % bx(an,st,'Ridge','share')]
t_step = table(['Setting','Networks: coverage (%)','width (mpu)','unbounded (%)','Ridge: coverage (%)','width (mpu)','unbounded (%)'], [[f'*γ* = {g}']+sr_('step',g) for g in ('0','0.001','0.002','0.005','0.01','0.02','0.05')]+[[f'Level {l}%']+sr_('adaptive level',l) for l in LV], [16,15,12,14,15,12,14])

out = ''
for k, (nm, t) in enumerate((('Feeders',t_fd),('Nominal noise model and field conditions',t_noise),('Joint coverage (%) / mean width (mpu), nominal noise',t_cov),('Confidence levels',t_lev),('Coverage / width by expected EV charging power',t_ev),
    ('Alarms',t_al),('Field differs from the simulator, mean of four feeders',t_sh),('Surrogate design, 33 buses',t_ab),('Measured voltages',t_real),('Adaptive band: step size and level',t_step)), 2): out += f'## Table {k}. {nm}\n\n{t}\n'
out += '## Computing time (Section 5.7)\n\n'+t_tm
open('../results/tables.md', 'w', encoding='utf8').write('# Tables 2 to 11\n\nTable 1 is a literature comparison and has no data.\n\n'+out); print(out)
