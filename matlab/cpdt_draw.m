function X = cpdt_draw(m)
%CPDT_DRAW  Latin hypercube sample of operating conditions.
u = zeros(m,6);  for j = 1:6, u(:,j) = (randperm(m)' - rand(m,1))/m; end
X = [floor(24*u(:,1)), u(:,2), .2+.8*u(:,3), .3+.7*u(:,4), .2+.6*u(:,5), 1+floor(5*u(:,6))];
end
