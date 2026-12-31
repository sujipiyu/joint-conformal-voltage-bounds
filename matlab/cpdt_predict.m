function [Y, U] = cpdt_predict(net, X)
%CPDT_PREDICT  Voltages in pu; two outputs (lower, upper) for a quantile network.
o = single(bsxfun(@rdivide, bsxfun(@minus, X, net.mx), net.sx))';
for l = 1:numel(net.W), o = bsxfun(@plus, net.W{l}*o, net.b{l});  if l < numel(net.W), o = max(o,0); end, end
o = double(o)';  un = @(a) bsxfun(@plus, bsxfun(@times, a, net.sy), net.my);
if isempty(net.tau), Y = un(o);  U = [];
else, a = o(:,1:net.d);  b = o(:,net.d+1:end);  Y = un(min(a,b));  U = un(max(a,b)); end
end
