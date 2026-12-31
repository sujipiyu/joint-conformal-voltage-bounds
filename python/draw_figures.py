"""Draws Figures 1, 2, 5, 6 and 11. Run from the python folder: python draw_figures.py  (the other figures are drawn by MATLAB)"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch; from matplotlib.colors import LinearSegmentedColormap
from feeders import Feeder
EX = '../results/matlab'; B, O, G, K = '#1f5fa6', '#d9601a', '#1a8f6a', '#555555'; FD = (33, 69, 141, 533)
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','Times New Roman'],'mathtext.fontset':'stix','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'grid.color':'#e3e3e3','grid.linewidth':.6,'axes.axisbelow':True,'legend.frameon':False,'savefig.dpi':300})
NUM = dict(framework=1, feeders=2, whyjoint=5, evlevel=6, week=11)
def save(f, k): f.savefig(f'../figures/Fig{NUM[k]}.png', bbox_inches='tight'); plt.close(f)
x = pd.read_csv(f'{EX}/extra.csv', dtype={'setting': str}); A = x[x.part == 'A']; Bx = x[x.part == 'B']

f, a = plt.subplots(figsize=(7, 2.9)); a.set_xlim(0, 100); a.set_ylim(0, 41); a.axis('off')
def box(X, Y, w, h, t, s, c):
    a.add_patch(FancyBboxPatch((X, Y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc='white', ec=c, lw=1.3)); a.text(X+w/2, Y+h-3, t, ha='center', va='center', weight='bold', fontsize=9); a.text(X+w/2, Y+(h-5)/2, s, ha='center', va='center', fontsize=8, linespacing=1.25)
def arr(p, q): a.annotate('', q, p, arrowprops=dict(arrowstyle='-|>', color=K, lw=1.1, shrinkA=0, shrinkB=0))
box(0, 24, 27, 16, 'Training data', 'load-flow scenarios or\npast measurements', K); box(36.5, 24, 27, 16, 'Surrogate', 'operating inputs to all\nbus voltages', B); box(73, 24, 27, 16, 'Joint band', 'one band for all buses', G)
box(0, 1, 27, 16, 'Field measurements', 'recent metered\nvoltages', K); box(36.5, 1, 27, 16, 'Joint calibration', 'largest scaled residual,\nby EV charging level;\nlevel adjusted online', O); box(73, 1, 27, 16, 'Voltage alarm', 'band crosses a limit\nat any bus', G)
for p, q in (((27, 32), (36.5, 32)), ((63.5, 32), (73, 32)), ((27, 9), (36.5, 9)), ((63.5, 11), (73, 26)), ((50, 24), (50, 17)), ((86.5, 24), (86.5, 17))): arr(p, q)
save(f, 'framework')

f, ax = plt.subplots(2, 2, figsize=(7, 5.2))
for a, n in zip(ax.ravel(), FD):
    g = Feeder(n); ch = [[] for _ in range(n)]
    for i, j in zip(g.f, g.t): ch[i].append(j)
    dep = np.zeros(n)
    for i, j in zip(g.f, g.t): dep[j] = dep[i]+1
    size = np.ones(n)
    for i, j in zip(g.f[::-1], g.t[::-1]): size[i] += size[j]
    y = np.zeros(n); nxt = [0.]; st = [(g.root, None)]
    def place(r):
        stack = [r]; order = []
        while stack:
            u = stack.pop(); order.append(u); c = sorted(ch[u], key=lambda k: size[k]); stack.extend(c)     # largest branch first
        line = {}; cur = 0
        for u in order:
            if u == r: line[u] = 0; continue
            p = par[u]; big = max(ch[p], key=lambda k: size[k])
            if u == big: line[u] = line[p]
            else: cur += 1; line[u] = cur
        return line
    par = {j: i for i, j in zip(g.f, g.t)}; L = place(g.root); y = np.array([-L[i] for i in range(n)], float)
    for i, j in zip(g.f, g.t): a.plot([dep[i], dep[i], dep[j]], [y[i], y[j], y[j]], color='#9a9a9a', lw=.8 if n < 500 else .5, zorder=1)
    a.plot(dep, y, 'o', ms={33:3.2,69:2.6,141:2.2,533:1.1}[n], color=K, zorder=2); a.plot(dep[g.ev], y[g.ev], 's', ms=5 if n < 500 else 2.8, color=O, zorder=3); a.plot(dep[g.root], y[g.root], 'D', ms=6, color=B, zorder=4)
    a.set_title(f'{n} buses', fontsize=9); a.axis('off')
h = [plt.Line2D([], [], ls='', marker=m, color=c, ms=5) for m, c in (('D', B), ('o', K), ('s', O))]; f.legend(h, ['Substation', 'Bus', 'EV charging station'], ncol=3, loc='lower center', fontsize=9); f.tight_layout(rect=(0, .05, 1, 1)); save(f, 'feeders')

R = np.loadtxt(f'{EX}/corr33.csv', delimiter=','); f, ax = plt.subplots(1, 2, figsize=(7, 2.8), gridspec_kw=dict(width_ratios=[1, 1.35])); a = ax[0]
im = a.imshow(R, cmap=LinearSegmentedColormap.from_list('d', [O, '#f4f4f4', B]), vmin=-1, vmax=1, extent=(1.5, 33.5, 33.5, 1.5)); a.grid(False); a.set(xlabel='Bus', ylabel='Bus', title='(a)'); f.colorbar(im, ax=a, shrink=.85, label='Correlation')
a = ax[1]; m = np.unique(np.round(np.logspace(0, np.log10(532), 60))); a.plot(m, 100*.95**m, color=K, ls='--', lw=1.1, label='Independent errors')
for n, c, k in zip(FD, (B, O, G, '#8a5fb0'), 'os^D'):
    q = A[(A.analysis == 'buses') & (A.feeder == n)].groupby(A.setting.astype(str).where(A.analysis == 'buses')).joint.mean(); i = np.argsort([int(z) for z in q.index]); a.plot([int(q.index[z]) for z in i], q.values[i], '-'+k, ms=3.5, lw=1.3, color=c, label=f'{n} buses')
a.set_xscale('log'); a.set_xticks([1, 2, 5, 10, 32, 100, 532], ['1', '2', '5', '10', '32', '100', '532']); a.minorticks_off(); a.set(xlabel='Number of buses considered together', ylabel='All covered at once (%)', title='(b)', ylim=(0, 101)); a.legend(fontsize=7.5); f.tight_layout(); save(f, 'whyjoint')

E = ['0-0.01','0.01-0.03','0.03-0.06','0.06-0.12','0.12-1']; f, ax = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
for a, n in zip(ax, FD):
    for m, c, k, l in (('Joint', K, ':s', 'One quantile'), ('CQR', O, '--^', 'Quantile regression'), ('Grouped', B, '-o', 'By EV charging level')):
        q = A[(A.analysis == 'ev power') & (A.feeder == n) & (A.method == m)].groupby('setting').joint.mean(); a.plot(range(5), [q[e] for e in E], k, color=c, ms=4, lw=1.4, label=l)
    a.axhline(95, color='#b0b0b0', lw=.9); a.set_title(f'{n} buses', fontsize=9); a.set_xticks(range(5), ['<1', '1–3', '3–6', '6–12', '>12'], fontsize=7.5); a.set_ylim(40, 101)
ax[0].set_ylabel('All buses covered at once (%)'); f.supxlabel('Expected EV charging power (% of station capacity)', fontsize=9, y=.09); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc='lower center', fontsize=8, bbox_to_anchor=(.5, -.05)); f.tight_layout(rect=(0, .06, 1, 1)); save(f, 'evlevel')

w = pd.read_csv(f'{EX}/week.csv'); f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.7, 1])); a = ax[0]
hw = w.half_width.replace(np.inf, np.nan); hw = hw.fillna(.05); a.fill_between(w.day, w.predicted-hw, w.predicted+hw, color='#bcd3ec', lw=0, label='Adaptive joint band'); a.plot(w.day, w.measured, color=G, lw=.9, label='Measured'); a.axhline(1.05, color=O, ls='--', lw=1, label='1.05 pu limit')
a.set_ylim(w.measured.min()-.006, w.measured.max()+.012); a.set(xlabel='Days from 5 May 2025', ylabel='Voltage (pu)', title='(a)', xlim=(0, 7)); a.legend(fontsize=7.5, ncol=3, loc='upper center', columnspacing=1, handlelength=1.5)
a = ax[1]
for k, c, s, l in (('hour daily', O, '--^', 'Daily'), ('hour adaptive', B, '-o', 'Adaptive')):
    q = Bx[(Bx.analysis == k) & (Bx.method == 'Network')].groupby('setting').joint.mean(); a.plot(range(24), [q[str(i)] for i in range(24)], s, color=c, ms=3, lw=1.2, label=l)
a.axhline(95, color='#b0b0b0', lw=.9); a.set(xlabel='Hour of day (UTC−8)', ylabel='All covered at once (%)', title='(b)', ylim=(80, 101), xticks=[0, 6, 12, 18, 23]); a.legend(fontsize=7.5, loc='lower left'); f.tight_layout(); save(f, 'week')
print('ok')
