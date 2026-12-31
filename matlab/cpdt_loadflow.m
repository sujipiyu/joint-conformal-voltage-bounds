function V = cpdt_loadflow(g, P, Q, r, x)
%CPDT_LOADFLOW  Backward-forward sweep. Each row is one scenario, all solved together.
% Unlike the older bfs_pu, each branch flow includes the loss of that branch.
m = size(P,1);  nl = numel(g.f);  V = ones(m, g.n);  Pb = zeros(m,nl);  Qb = Pb;
for it = 1:100
    V0 = V;  Ps = P;  Qs = Q;
    for k = nl:-1:1
        i = g.f(k);  j = g.t(k);
        s = (Ps(:,j).^2 + Qs(:,j).^2) ./ max(V(:,j).^2, 0.25);
        Pb(:,k) = Ps(:,j) + r(:,k).*s;  Qb(:,k) = Qs(:,j) + x(:,k).*s;
        Ps(:,i) = Ps(:,i) + Pb(:,k);    Qs(:,i) = Qs(:,i) + Qb(:,k);
    end
    for k = 1:nl
        v = V(:,g.f(k)).^2;  p = Pb(:,k);  q = Qb(:,k);  a = r(:,k);  b = x(:,k);
        V(:,g.t(k)) = sqrt(max(v - 2*(a.*p + b.*q) + (a.^2 + b.^2).*(p.^2 + q.^2)./v, 0.25));
    end
    if max(abs(V(:) - V0(:))) < 1e-6, return, end
end
error('Load flow did not converge.');
end
