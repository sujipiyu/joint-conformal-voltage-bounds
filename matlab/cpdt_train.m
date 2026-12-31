function net = cpdt_train(X, Y, Xv, Yv, epochs, hidden, dropout, tau)
%CPDT_TRAIN  Feedforward ReLU network, Adam, cosine learning rate. No toolbox needed.
% tau = [] trains on squared error; tau = [lo hi] trains two quantile outputs.
% The epoch with the lowest validation loss is kept (checked every 5 epochs).
if nargin < 6 || isempty(hidden), hidden = [128 128 64]; end
if nargin < 7, dropout = 0; end
if nargin < 8, tau = []; end
net.mx = mean(X,1);  net.sx = std(X,1,1) + 1e-8;  net.my = mean(Y,1);
net.sy = max(max(Y,[],1) - min(Y,[],1), .005);  net.d = size(Y,2);  net.tau = tau;
f = @(A,m,s) single(bsxfun(@rdivide, bsxfun(@minus, A, m), s))';
A = f(X,net.mx,net.sx);  B = f(Y,net.my,net.sy);  Av = f(Xv,net.mx,net.sx);  Bv = f(Yv,net.my,net.sy);
if ~isempty(tau), B = [B;B];  Bv = [Bv;Bv]; end
sz = [size(A,1) hidden size(B,1)];  L = numel(sz)-1;  W = cell(1,L);  b = W;
for l = 1:L                                      % uniform initialisation, +-1/sqrt(inputs)
    h = 1/sqrt(sz(l));  W{l} = single(h*(2*rand(sz(l+1),sz(l))-1));  b{l} = single(h*(2*rand(sz(l+1),1)-1));
end
zr = @(c) cellfun(@(w) zeros(size(w),'single'), c, 'UniformOutput', false);
mW = zr(W);  vW = mW;  mb = zr(b);  vb = mb;
N = size(A,2);  bs = min(256,N);  nb = floor(N/bs);  T = epochs*nb;  t = 0;  best = inf;
for e = 1:epochs
    p = randperm(N);
    for k = 1:nb
        j = p((k-1)*bs+1:k*bs);  a = cell(1,L+1);  a{1} = A(:,j);  D = cell(1,L);
        for l = 1:L
            a{l+1} = bsxfun(@plus, W{l}*a{l}, b{l});
            if l < L
                D{l} = single(a{l+1} > 0);
                if dropout > 0, D{l} = D{l}.*single(rand(size(D{l})) >= dropout)/(1-dropout); end
                a{l+1} = a{l+1}.*D{l};
            end
        end
        [~, G] = lossfun(a{L+1}, B(:,j), tau, net.d);
        lr = 1e-3*0.5*(1 + cos(pi*t/T));  t = t + 1;
        c1 = 1/(1-0.9^t);  c2 = 1/(1-0.999^t);
        for l = L:-1:1
            gW = G*a{l}';  gb = sum(G,2);
            if l > 1, G = (W{l}'*G).*D{l-1}; end
            mW{l} = .9*mW{l} + .1*gW;  vW{l} = .999*vW{l} + .001*gW.^2;
            mb{l} = .9*mb{l} + .1*gb;  vb{l} = .999*vb{l} + .001*gb.^2;
            W{l} = W{l} - lr*c1*mW{l}./(sqrt(c2*vW{l}) + 1e-8);
            b{l} = b{l} - lr*c1*mb{l}./(sqrt(c2*vb{l}) + 1e-8);
        end
    end
    if mod(e,5) == 0 || e == epochs
        v = lossfun(forward(W,b,Av), Bv, tau, net.d);
        if v < best, best = v;  net.W = W;  net.b = b; end
    end
end
end
function o = forward(W, b, o)
for l = 1:numel(W), o = bsxfun(@plus, W{l}*o, b{l});  if l < numel(W), o = max(o,0); end, end
end
function [v, G] = lossfun(o, y, tau, d)
m = d*size(y,2);
if isempty(tau), e = o - y;  v = sum(e(:).^2)/m;  G = 2*e/m;  return, end
q = single([repmat(tau(1),d,1); repmat(tau(2),d,1)]);  e = y - o;
v = sum(sum(max(bsxfun(@times,q,e), bsxfun(@times,q-1,e))))/m;
G = -(bsxfun(@times, single(e > 0), q) + bsxfun(@times, single(e < 0), q-1))/m;
end
