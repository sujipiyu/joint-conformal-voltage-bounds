function q = cpdt_quantile(S, alpha)
%CPDT_QUANTILE  Conformal quantile: the ceil((m+1)(1-alpha))-th smallest score, per column.
S = sort(S,1);  k = ceil((size(S,1)+1)*(1-alpha) - 1e-9);
if k > size(S,1), q = inf(1,size(S,2)); else, q = S(k,:); end
end
