function cpdt_extra(zipfile, seeds, epochs)
%CPDT_EXTRA  Additional analyses for the full-length paper.
%   cpdt_extra('socal_15min.zip')      results in "results_extra"
% Part A (simulated, four feeders): confidence levels, Bonferroni, coverage by EV penetration and base load,
%                                   coverage against number of buses, correlation of the errors.
% Part B (measured): confidence levels, step size, hour of day, an example week.
if nargin < 2, seeds = 5; end
if nargin < 3, epochs = 300; end
out = 'results_extra';  if ~exist(out,'dir'), mkdir(out); end
fid = fopen(fullfile(out,'extra.csv'),'w');  fprintf(fid,'part,feeder,seed,analysis,setting,method,joint,width,share\n');
[~,C] = cpdt_conditions();  over = @(A,b) bsxfun(@rdivide,A,b);
for n = [33 69 141 533]
    g = cpdt_feeder(n);  ns = g.ns;  t0 = tic;
    for sd = 1:seeds
        rng(2000+sd);  X = cpdt_draw(16000);  Y = cpdt_simulate(g,X,C(1));  p = randperm(16000);
        fi = p(1:5400);  va = p(5401:6000);  ca = p(6001:8000);  te = p(8001:16000);
        net = cpdt_train(X(fi,:),Y(fi,:),X(va,:),Y(va,:),epochs);  qn = cpdt_train(X(fi,:),Y(fi,:),X(va,:),Y(va,:),epochs,[],0,[.025 .975]);
        s = max(std(Y(va,:)-cpdt_predict(net,X(va,:)),1,1),1e-5);
        Ec = Y(ca,:)-cpdt_predict(net,X(ca,:));  Et = Y(te,:)-cpdt_predict(net,X(te,:));
        Jc = max(abs(over(Ec(:,ns),s(ns))),[],2);  Jt = max(abs(over(Et(:,ns),s(ns))),[],2);  A = abs(Ec(:,ns));  At = abs(Et(:,ns));
        [lc,hc] = cpdt_predict(qn,X(ca,:));  [lt,ht] = cpdt_predict(qn,X(te,:));
        Kc = max(over(max(lc(:,ns)-Y(ca,ns),Y(ca,ns)-hc(:,ns)),s(ns)),[],2);  Kt = max(over(max(lt(:,ns)-Y(te,ns),Y(te,ns)-ht(:,ns)),s(ns)),[],2);
        put = @(an,set,m,ok,w,sh) fprintf(fid,'A,%d,%d,%s,%s,%s,%.6g,%.6g,%.6g\n',n,sd,an,set,m,100*mean(ok),w,sh);
        for a = [.20 .10 .05 .02 .01]
            q = cpdt_quantile(Jc,a);  put('level',sprintf('%g',100*(1-a)),'Joint',Jt<=q,2e3*q*mean(s(ns)),100);
            b = cpdt_quantile(A,a);  put('level',sprintf('%g',100*(1-a)),'Per bus',all(bsxfun(@le,At,b),2),2e3*mean(b),100);
            b = cpdt_quantile(A,a/numel(ns));  put('level',sprintf('%g',100*(1-a)),'Bonferroni',all(bsxfun(@le,At,b),2),2e3*mean(b),100);
        end
        q = cpdt_quantile(Jc,.05);  k = cpdt_quantile(Kc,.05);  ok = Jt<=q;  okc = Kt<=k;
        % Grouped calibration: a separate quantile for each range of expected EV charging power
        ge = [0 .01 .03 .06 .12 1.0001];  pw = @(Z) Z(:,2).*Z(:,3).*evu(Z(:,1)).*(1-Z(:,5)).*Z(:,6)/5;  gc = pw(X(ca,:));  gt = pw(X(te,:));  qg = zeros(numel(te),1);
        for i = 1:5, qg(gt>=ge(i) & gt<ge(i+1)) = cpdt_quantile(Jc(gc>=ge(i) & gc<ge(i+1)),.05); end
        okg = Jt<=qg;  wg = 2e3*qg*mean(s(ns));  Pt = cpdt_predict(net,X(te,:));  tv = any(Y(te,ns) < g.vlim,2);
        wq = 2e3*q*mean(s(ns))*ones(numel(te),1);  wc = 1e3*mean(bsxfun(@plus,ht(:,ns)-lt(:,ns),2*k*s(ns)),2);
        F = {'penetration',X(te,2),0:.2:1; 'base load',X(te,4),.3:.14:1; 'ev power',X(te,2).*X(te,3).*evu(X(te,1)).*(1-X(te,5)).*X(te,6)/5,[0 .01 .03 .06 .12 1]};
        for f = 1:3
            e = F{f,3};
            for i = 1:numel(e)-1
                in = F{f,2} >= e(i) & (F{f,2} < e(i+1) | (i == numel(e)-1 & F{f,2} <= e(i+1)));  st = sprintf('%g-%g',e(i),e(i+1));  sh = 100*mean(in);
                put(F{f,1},st,'Joint',ok(in),mean(wq(in)),sh);  put(F{f,1},st,'CQR',okc(in),mean(wc(in)),sh);  put(F{f,1},st,'Grouped',okg(in),mean(wg(in)),sh);
            end
        end
        W = {'Joint',ok,wq,Pt(:,ns)-q*ones(numel(te),1)*s(ns); 'CQR',okc,wc,lt(:,ns)-k*ones(numel(te),1)*s(ns); 'Grouped',okg,wg,Pt(:,ns)-qg*s(ns)};
        for i = 1:3
            al = any(W{i,4} < g.vlim,2);  put('overall','all',W{i,1},W{i,2},mean(W{i,3}),100);
            put('false alarm','all',W{i,1},al & ~tv,NaN,100);  put('missed','all',W{i,1},tv & ~al,NaN,100);
        end
        b = cpdt_quantile(A,.05);  I = bsxfun(@le,At,b);  o = randperm(numel(ns));
        for m = unique(min([1 2 5 10 20 32 50 68 100 140 200 300 532],numel(ns))), put('buses',sprintf('%d',m),'Per bus',all(I(:,o(1:m)),2),NaN,100); end
        R = corrcoef(over(Et(:,ns),s(ns)));  ev = sort(eig((R+R')/2),'descend');  u = triu(true(size(R)),1);
        fprintf(fid,'A,%d,%d,correlation,mean,errors,%.6g,%.6g,%.6g\n',n,sd,mean(R(u)),sum(ev)^2/sum(ev.^2),100*ev(1)/sum(ev));
        if n == 33 && sd == 1, dlmwrite(fullfile(out,'corr33.csv'),R,'precision','%.5f'); end
    end
    fprintf('%d buses done, %.0f s\n', n, toc(t0));
end
% Part B: same data, split and predictors as cpdt_real
Z = cpdt_real_data(zipfile);  te = Z.te;  day = floor(Z.t(te));
for s0 = 0:seeds
    if s0 == 0, P = Z.ridge;  nm = 'Ridge'; else, rng(s0);  net = cpdt_train(Z.X(Z.tr,:),Z.Y(Z.tr,:),Z.X(Z.va,:),Z.Y(Z.va,:),epochs);  P = cpdt_predict(net,Z.X);  nm = 'Network'; end
    E = Z.Y-P;  sc = max(std(E(Z.va,:),1,1),1e-5);  J = max(abs(over(E,sc)),[],2);
    put = @(an,set,ok,q) fprintf(fid,'B,0,%d,%s,%s,%s,%.6g,%.6g,%.6g\n',s0,an,set,nm,100*mean(ok),2e3*mean(q(isfinite(q)))*mean(sc),100*mean(isinf(q)));
    for a = [.20 .10 .05 .02 .01]
        q = adaptive(J,te,day,500,a,0);      put('daily level',sprintf('%g',100*(1-a)),J(te)<=q,q);
        q = adaptive(J,te,day,500,a,.005);   put('adaptive level',sprintf('%g',100*(1-a)),J(te)<=q,q);
    end
    for g0 = [0 .001 .002 .005 .01 .02 .05], q = adaptive(J,te,day,500,.05,g0);  put('step',sprintf('%g',g0),J(te)<=q,q); end
    q = adaptive(J,te,day,500,.05,.005);  qd = adaptive(J,te,day,500,.05,0);  hr = floor(mod(Z.t(te)-8/24,1)*24+1e-6);   % local standard time
    for h = 0:23, in = hr == h;  put('hour adaptive',sprintf('%d',h),J(te(in))<=q(in),q(in));  put('hour daily',sprintf('%d',h),J(te(in))<=qd(in),qd(in)); end
    if s0 == 1
        [~,j] = max(mean(Z.Y(te,:) > 1.05,1));  w = Z.t(te) >= datenum(2025,5,5) & Z.t(te) < datenum(2025,5,12);
        M = [Z.t(te(w))-datenum(2025,5,5), Z.Y(te(w),j), P(te(w),j), q(w)*sc(j)];  f2 = fopen(fullfile(out,'week.csv'),'w');
        fprintf(f2,'day,measured,predicted,half_width\n');  fprintf(f2,'%.5f,%.6f,%.6f,%.6f\n',M');  fclose(f2);  fprintf('Example week: %s\n',Z.lab{j});
    end
end
fclose(fid);
fprintf('\nFinished. Results are in "%s".\n', out);
end

function u = evu(h)
e = [.05 .04 .03 .03 .04 .06 .08 .15 .25 .30 .35 .40 .38 .35 .40 .55 .75 .90 1 .95 .80 .60 .35 .15];  u = reshape(e(h+1),[],1);
end

function q = adaptive(S, te, day, w, a, g)
q = zeros(numel(te),1);  at = a;  last = -1;
for k = 1:numel(te)
    if day(k) ~= last, last = day(k);  C = sort(S(te(k)-w:te(k)-1)); end
    r = ceil((w+1)*(1-at) - 1e-9);  if r > w, q(k) = inf; elseif r < 1, q(k) = 0; else, q(k) = C(r); end
    at = at + g*(a - (S(te(k)) > q(k)));
end
end
