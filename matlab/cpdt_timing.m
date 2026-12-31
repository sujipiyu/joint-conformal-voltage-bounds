function cpdt_timing(out)
%CPDT_TIMING  Median times on one thread. Close other programs first.
old = [];  if exist('maxNumCompThreads') > 0, old = maxNumCompThreads(1); end %#ok<EXIST>
[~,C] = cpdt_conditions();  fid = fopen(fullfile(out,'timing.csv'),'w');  fprintf(fid,'buses,surrogate_ms,one_loadflow_ms,mc500_ms\n');
for n = [33 69 141 533]
    g = cpdt_feeder(n);  X = cpdt_draw(2000);  Y = cpdt_simulate(g,X,C(1));  net = cpdt_train(X(1:1500,:),Y(1:1500,:),X(1501:end,:),Y(1501:end,:),5);
    x = X(1,:);  Z = repmat(x,500,1);  a = zeros(1,1000);  b = zeros(1,500);  c = zeros(1,50);
    for i = 1:300, cpdt_predict(net,x);  cpdt_simulate(g,x,C(1)); end      % warm-up, not timed
    for i = 1:10, cpdt_simulate(g,Z,C(1)); end
    for i = 1:1000, t = tic;  cpdt_predict(net,x);          a(i) = toc(t); end
    for i = 1:500, t = tic;  cpdt_simulate(g,x,C(1));      b(i) = toc(t); end
    for i = 1:50,  t = tic;  cpdt_simulate(g,Z,C(1));      c(i) = toc(t); end
    r = 1e3*[median(a) median(b) median(c)];  fprintf(fid,'%d,%.5g,%.5g,%.5g\n',n,r);  fprintf('%d buses: surrogate %.3f, one load flow %.2f, 500 load flows %.1f ms\n',n,r);
end
fclose(fid);  if ~isempty(old), maxNumCompThreads(old); end
end
