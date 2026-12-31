"""Surrogates and conformal calibration."""
import numpy as np, torch
torch.set_num_threads(1)

def train(X, Y, Xv, Yv, seed, hidden=(128,128,64), dropout=0., epochs=300, quantiles=None):
    torch.manual_seed(seed); mx, sx = X.mean(0), X.std(0)+1e-8
    my = Y.mean(0); sy = np.maximum(np.ptp(Y, 0), .005); d = Y.shape[1]; k = 1 if quantiles is None else 2
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    A, B, Av, Bv = T((X-mx)/sx), T((Y-my)/sy), T((Xv-mx)/sx), T((Yv-my)/sy)
    L, i = [], X.shape[1]
    for h in hidden:
        L += [torch.nn.Linear(i, h), torch.nn.ReLU()] + ([torch.nn.Dropout(dropout)] if dropout else []); i = h
    net = torch.nn.Sequential(*L, torch.nn.Linear(i, d*k))
    opt = torch.optim.Adam(net.parameters(), 1e-3); bs = 256; steps = epochs*max(len(A)//bs, 1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    def loss(o, y):
        if quantiles is None: return ((o-y)**2).mean()
        o = o.view(-1, 2, d); return sum(torch.maximum(q*(y-o[:,j]), (q-1)*(y-o[:,j])).mean() for j, q in enumerate(quantiles))
    best = np.inf
    for e in range(epochs):
        net.train(); p = torch.randperm(len(A))
        for b in range(max(len(A)//bs, 1)):
            j = p[b*bs:(b+1)*bs]; opt.zero_grad(); loss(net(A[j]), B[j]).backward(); opt.step(); sch.step()
        if e % 5 == 4:
            net.eval()
            with torch.no_grad(): v = loss(net(Av), Bv).item()
            if v < best: best = v; keep = {a: t.clone() for a, t in net.state_dict().items()}
    net.load_state_dict(keep); net.eval()
    def f(Z):
        with torch.no_grad(): o = net(T((Z-mx)/sx)).numpy().astype(float)
        if quantiles is None: return o*sy+my
        o = np.sort(o.reshape(-1, 2, d), 1); return o[:,0]*sy+my, o[:,1]*sy+my
    return f

def cq(S, a=.05):
    """ceil((n+1)(1-a))-th smallest score, per column; infinite if the calibration set is too small"""
    S = np.sort(S, 0); k = int(np.ceil((len(S)+1)*(1-a)))
    return S[k-1] if k <= len(S) else np.full(S.shape[1:], np.inf)

def score(lo, hi, Y, vlim, ns):
    lo, hi, Y = lo[:,ns], hi[:,ns], Y[:,ns]; one = np.isinf(hi).any()
    ok = (Y >= lo) & (Y <= hi); a = (lo < vlim).any(1); t = (Y < vlim).any(1); tp = (a & t).sum()
    pr, re = tp/max(a.sum(), 1), tp/max(t.sum(), 1)
    return dict(joint=100*ok.all(1).mean(), bus=100*ok.mean(), width=np.nan if one else 1e3*(hi-lo).mean(),
                miss=100*(t & ~a).mean(), prec=pr, rec=re, f1=2*pr*re/max(pr+re, 1e-12), viol=100*t.mean())
