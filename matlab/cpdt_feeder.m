function g = cpdt_feeder(n)
%CPDT_FEEDER  Load a radial feeder (33, 69, 141 or 533 buses), per unit.
d = fullfile(fileparts(mfilename('fullpath')), 'data');
rd = @(s) dlmread(fullfile(d, sprintf('%s%d.csv', s, n)), ',', 1, 0);
b = rd('bus');  l = rd('branch');  s = rd('station');
g.n = n;  g.id = b(:,1)';  g.P = b(:,2)';  g.Q = b(:,3)';
g.f = l(:,1)';  g.t = l(:,2)';  g.r = l(:,3)';  g.x = l(:,4)';     % ordered outward from the substation
g.ev = s(:,1)';  g.group = s(:,2)';  g.pst = s(1,3);
g.root = g.f(1);  g.ns = setdiff(1:n, g.root);
g.vlim = 0.93;  if n == 533, g.vlim = 0.95; end
end
