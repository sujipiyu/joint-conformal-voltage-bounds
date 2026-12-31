function V = cpdt_simulate(g, X, c, noisy)
%CPDT_SIMULATE  Random bus voltages for the inputs in X.
% X columns: hour, penetration, charging power fraction, base load, mean SoC, active station groups
% c: noise model from cpdt_conditions
if nargin < 4, noisy = true; end
z = double(noisy);  m = size(X,1);  n = g.n;  nl = numel(g.f);
eu = [.05 .04 .03 .03 .04 .06 .08 .15 .25 .30 .35 .40 .38 .35 .40 .55 .75 .90 1 .95 .80 .60 .35 .15];
com = 1 + z*c.common*randn(m,1);  bl = X(:,4).*com;
P = bsxfun(@times, bl, 1 + z*c.load*unit_noise(m,n,c.heavy));  P = bsxfun(@times, P, g.P);
Q = bsxfun(@times, bl, 1 + z*c.load*unit_noise(m,n,c.heavy));  Q = bsxfun(@times, Q, g.Q);
soc = min(max(X(:,5) + z*c.soc*randn(m,1), 0.1), 0.9);
pe = X(:,2)*g.pst.*X(:,3).*reshape(eu(X(:,1)+1),[],1).*(1-soc);
E = bsxfun(@times, bsxfun(@lt, g.group, X(:,6)), pe);
P(:,g.ev) = P(:,g.ev) + E;  Q(:,g.ev) = Q(:,g.ev) + E*tan(acos(0.95));
r = bsxfun(@times, (1+z*c.zbias)*(1 + z*c.z*randn(m,nl)), g.r);
x = bsxfun(@times, (1+z*c.zbias)*(1 + z*c.z*randn(m,nl)), g.x);
V = cpdt_loadflow(g, P, Q, r, x) + z*c.meas*randn(m,n);
V(:,g.root) = 1;
end
function e = unit_noise(m, n, heavy)
e = randn(m,n);
if heavy, e = e ./ sqrt((randn(m,n).^2 + randn(m,n).^2 + randn(m,n).^2)/3) / sqrt(3); end   % Student t, 3 d.f., unit variance
end
