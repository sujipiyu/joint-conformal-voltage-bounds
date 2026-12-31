function [lo, hi] = cpdt_gp(X, Y, Xt, ns)
%CPDT_GP  Gaussian process per bus (ARD kernel, first 1,000 rows), 95% prediction intervals.
% Voltages are standardised first. fitrgp keeps its noise estimate above an absolute
% floor of about 1e-3, which is too large for voltages given in per unit.
mx = mean(X,1);  sx = std(X,1,1) + 1e-8;  i = 1:1000;
Z = bsxfun(@rdivide, bsxfun(@minus,X(i,:),mx), sx);  Zt = bsxfun(@rdivide, bsxfun(@minus,Xt,mx), sx);
lo = ones(size(Xt,1), size(Y,2));  hi = lo;
for j = ns
    m = mean(Y(i,j));  s = std(Y(i,j));
    gp = fitrgp(Z, (Y(i,j)-m)/s, 'KernelFunction','ardsquaredexponential', 'Standardize',false);
    [~,~,ci] = predict(gp, Zt, 'Alpha', .05);  lo(:,j) = m + s*ci(:,1);  hi(:,j) = m + s*ci(:,2);
end
end
