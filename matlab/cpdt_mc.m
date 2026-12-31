function b = cpdt_mc(g, Z, c, m)
%CPDT_MC  Monte Carlo at each known input: per-bus band, joint band, joint lower bound.
k = size(Z,1);  [b.lo,b.hi,b.jlo,b.jhi,b.low1,b.mu,b.sd] = deal(zeros(k,g.n));
for i = 1:k
    V = cpdt_simulate(g, repmat(Z(i,:),m,1), c);  mu = mean(V,1);  D = bsxfun(@minus,V,mu);
    sd = max(sqrt(mean(D.^2,1)), 1e-9);  S = bsxfun(@rdivide, D, sd);
    Vs = sort(V,1);  b.lo(i,:) = quant(Vs,.025);  b.hi(i,:) = quant(Vs,.975);
    h = cpdt_quantile(max(abs(S(:,g.ns)),[],2), .05);  h1 = cpdt_quantile(max(-S(:,g.ns),[],2), .05);
    b.jlo(i,:) = mu - h*sd;  b.jhi(i,:) = mu + h*sd;  b.low1(i,:) = mu - h1*sd;  b.mu(i,:) = mu;  b.sd(i,:) = sd;
end
end
function q = quant(Vs, p)
u = 1 + p*(size(Vs,1)-1);  k = floor(u);  q = Vs(k,:) + (u-k)*(Vs(k+1,:) - Vs(k,:));
end
