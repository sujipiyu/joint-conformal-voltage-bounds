function cpdt_study(n, seeds, epochs, ntest, out)
%CPDT_STUDY  Main experiment on one feeder. One result file per seed.
if ~exist(out,'dir'), mkdir(out); end
g = cpdt_feeder(n);  ns = g.ns;  [cn, C] = cpdt_conditions();
plus_ = @(A,b) bsxfun(@plus,A,b);  minus_ = @(A,b) bsxfun(@minus,A,b);  over = @(A,b) bsxfun(@rdivide,A,b);
for sd = 1:seeds
    file = fullfile(out, sprintf('main_%d_seed%02d.mat', n, sd));
    if exist(file,'file'), fprintf('%d buses, seed %d: already done\n', n, sd);  continue, end
    t0 = tic;  rng(1000+sd);  X = cpdt_draw(10000);  Y = cpdt_simulate(g, X, C(1));  p = randperm(10000);
    fi = p(1:5400);  va = p(5401:6000);  ca = p(6001:8000);  te = p(8001:8000+ntest);
    net = cpdt_train(X(fi,:),Y(fi,:),X(va,:),Y(va,:),epochs);
    qn  = cpdt_train(X(fi,:),Y(fi,:),X(va,:),Y(va,:),epochs,[],0,[.025 .975]);
    s = max(std(Y(va,:) - cpdt_predict(net,X(va,:)), 1, 1), 1e-5);
    Pt = cpdt_predict(net,X(te,:));  Rc = Y(ca,:) - cpdt_predict(net,X(ca,:));  Yt = Y(te,:);  Inf_ = inf(size(Pt));
    [lq,hq] = cpdt_predict(qn,X(te,:));  [lc,hc] = cpdt_predict(qn,X(ca,:));
    E = Yt(:,ns) - Pt(:,ns);  R = {};             % rows: section, condition, method, metrics
    R(end+1,:) = {'fit','','RMSE (mpu)',1e3*sqrt(mean(E(:).^2))};
    mx = @(A) max(A(:,ns),[],2);
    add = @(R,sec,con,m,lo,hi,Yx) [R; {sec,con,m,cpdt_score(lo,hi,Yx,g)}];

    q = cpdt_quantile(mx(abs(Rc)),.05);          R = add(R,'main','','CP joint, uniform',Pt-q,Pt+q,Yt);
    q = cpdt_quantile(mx(over(abs(Rc),s)),.05);  cplo = minus_(Pt,q*s);  cphi = plus_(Pt,q*s);
    R = add(R,'main','','CP joint, scaled',cplo,cphi,Yt);
    q = cpdt_quantile(mx(over(-Rc,s)),.05);      R = add(R,'main','','CP joint, lower only',minus_(Pt,q*s),Inf_,Yt);
    q = cpdt_quantile(abs(Rc),.05);              R = add(R,'main','','CP per bus',minus_(Pt,q),plus_(Pt,q),Yt);
    R = add(R,'main','','Surrogate only',Pt,Pt,Yt);
    R = add(R,'main','','QRNN',lq,hq,Yt);
    q = cpdt_quantile(mx(over(max(lc-Y(ca,:),Y(ca,:)-hc),s)),.05);
    R = add(R,'main','','CQR joint, scaled',minus_(lq,q*s),plus_(hq,q*s),Yt);
    mc = cpdt_mc(g, X(te,:), C(1), 500);
    R = add(R,'main','','MC per bus',mc.lo,mc.hi,Yt);  R = add(R,'main','','MC joint, scaled',mc.jlo,mc.jhi,Yt);
    R = add(R,'main','','MC joint, lower only',mc.low1,Inf_,Yt);
    if n == 33 && sd <= 3 && exist('fitrgp') > 0 && epochs >= 300 %#ok<EXIST>
        [a,b] = cpdt_gp(X(fi,:), Y(fi,:), X(te,:), ns);
        R = add(R,'main','','GP (ARD)',a,b,Yt);
    end

    % Field conditions: Monte Carlo keeps the nominal model; recalibrated methods use 500 field samples
    Xf = cpdt_draw(2000);  Pf = cpdt_predict(net,Xf);  h = 1:500;  mf = cpdt_mc(g, Xf(h,:), C(1), 500);  [lf,hf] = cpdt_predict(qn,Xf(h,:));
    for k = 1:numel(cn)
        Yk = cpdt_simulate(g, X(te,:), C(k));  Yf = cpdt_simulate(g, Xf, C(k));  Rf = Yf - Pf;
        R = add(R,'field',cn{k},'MC joint, nominal model',mc.jlo,mc.jhi,Yk);
        R = add(R,'field',cn{k},'CP joint, not recalibrated',cplo,cphi,Yk);
        q = cpdt_quantile(mx(over(abs(Rf(h,:)),s)),.05);  R = add(R,'field',cn{k},'CP joint, recalibrated',minus_(Pt,q*s),plus_(Pt,q*s),Yk);
        q = cpdt_quantile(mx(over(-Rf(h,:),s)),.05);      R = add(R,'field',cn{k},'CP lower, recalibrated',minus_(Pt,q*s),Inf_,Yk);
        q = cpdt_quantile(mx(over(max(lf-Yf(h,:),Yf(h,:)-hf),s)),.05);  R = add(R,'field',cn{k},'CQR joint, recalibrated',minus_(lq,q*s),plus_(hq,q*s),Yk);
        q = cpdt_quantile(mx(abs(Yf(h,:)-mf.mu)./mf.sd),.05);  R = add(R,'field',cn{k},'MC joint, recalibrated',mc.mu-q*mc.sd,mc.mu+q*mc.sd,Yk);
        if k == 3
            for m = [20 50 100 200 500 1000 2000]
                q = cpdt_quantile(mx(over(abs(Rf(1:m,:)),s)),.05);  R = add(R,'samples',sprintf('%d',m),'CP joint, recalibrated',minus_(Pt,q*s),plus_(Pt,q*s),Yk);
            end
        end
    end
    F = [];
    if sd == 1 && n == 33
        F = struct('Yt',Yt,'Pt',Pt,'Rc',Rc,'s',s,'dayV',cpdt_simulate(g,cpdt_day(),C(1),false),'dayP',cpdt_predict(net,cpdt_day()));
    end
    save(file, 'R', 'F');
    fprintf('%d buses, seed %d: RMSE %.3f mpu, %.0f s\n', n, sd, R{1,4}, toc(t0));
end
end
