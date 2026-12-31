function cpdt_real(zipfile, out, seeds, epochs)
%CPDT_REAL  Test on measured voltages (SoCal 28-Bus dataset). See REAL_DATA_PLAN.txt.
%   cpdt_real('socal_15min.zip')
if nargin < 2, out = 'results_real'; end
if nargin < 3, seeds = 5; end
if nargin < 4, epochs = 300; end
if ~exist(out,'dir'), mkdir(out); end
[t, D, nm] = read_zip(zipfile);  col = @(s) find(strcmp(nm,s));
tg = [];  lab = {};
for m = [3:14 16 22], for p = 1:3, lab{end+1} = sprintf('egauge_%d-L%d',m,p);  tg(end+1) = col(lab{end}); end, end %#ok<AGROW>
sv = {'egauge_17-V_ab','egauge_17-V_bc','egauge_18-V_ab','egauge_18-V_bc','egauge_19-L1','egauge_19-L2','egauge_19-L3', ...
      'egauge_20-L1','egauge_20-L2','egauge_20-L3','egauge_21-L1','egauge_21-L2','egauge_21-L3'};
vb = [2400 2400 2400 2400 repmat(16500/sqrt(3),1,9)];  s1 = cellfun(col, sv);
pw = [arrayfun(@(m) sprintf('egauge_%d-Mains_Power',m), [3:14 16 19:22 24], 'UniformOutput',false), {'egauge_16-SouthPV_Power','egauge_16-NorthPV_Power'}];
s2 = cellfun(col, pw);
Y = D(:,tg)/277.128;  Vs = abs(bsxfun(@rdivide, D(:,s1), vb));  h = mod(t,1)*2*pi;
X = [Vs D(:,s2) cos(h) sin(h)];
miss = any(isnan([X Y]),2);  off = ~miss & (any(Y < .8,2) | any(Vs < .8,2));  ok = ~miss & ~off;
d0 = @(y,m,d) datenum(y,m,d);
fprintf('Intervals %d, missing %d, de-energised %d, used %d\n', numel(t), sum(miss), sum(off), sum(ok));
X = X(ok,:);  Y = Y(ok,:);  t = t(ok);
tr = find(t < d0(2024,11,1));  va = find(t >= d0(2024,11,1) & t < d0(2024,11,16));  ca = find(t >= d0(2024,11,16) & t < d0(2024,12,1));  te = find(t >= d0(2024,12,1));
fprintf('Train %d, validate %d, first calibration %d, test %d\n', numel(tr), numel(va), numel(ca), numel(te));
viol = any(Y(te,:) < .95 | Y(te,:) > 1.05, 2);  fprintf('Test intervals with a voltage outside 0.95-1.05 pu: %.1f%%\n', 100*mean(viol));
R = {};  mon = str2num(datestr(t(te),'yyyymm'));  day = floor(t(te));  wk = floor((day - d0(2024,12,1))/7); %#ok<ST2NM>
for s = 0:seeds
    if s == 0, name = 'Ridge regression';  P = ridge(X(tr,:), Y(tr,:), X(va,:), Y(va,:), X);
    else, name = sprintf('Network %d', s);  rng(s);  net = cpdt_train(X(tr,:), Y(tr,:), X(va,:), Y(va,:), epochs);  P = cpdt_predict(net, X); end
    E = Y - P;  sc = max(sqrt(mean(bsxfun(@minus,E(va,:),mean(E(va,:),1)).^2,1)), 1e-5);  J = max(abs(bsxfun(@rdivide,E,sc)),[],2);
    rm = 1e3*sqrt(mean(mean(E(te,:).^2)));  rv = 1e3*sqrt(mean(mean(E(va,:).^2)));  fprintf('%s: RMSE %.2f mpu in validation, %.2f mpu in test\n', name, rv, rm);
    R(end+1,:) = {name,'RMSE validation / test (mpu)',[rv rm]}; %#ok<*AGROW>
    B = {'Joint, calibrated once', cpdt_quantile(J(ca),.05)*ones(numel(te),1)};
    for w = [250 500 1000 2000], B(end+1,:) = {sprintf('Joint, daily, last %d',w), rolling(J, te, day, w, .05)}; end
    B(end+1,:) = {'Joint, daily, last 500, adaptive level', adaptive(J, te, day, 500, .05, .005)};
    for b = 1:size(B,1)
        q = B{b,2};  H = q*sc;  R(end+1,:) = {name, B{b,1}, summary(J(te) <= q, H, P(te,:), Y(te,:), viol, mon, wk)};
        if s == 1 && b == 3, keep = struct('q',q,'J',J(te),'t',t(te),'sc',sc,'H',H,'P',P(te,:),'Y',Y(te,:),'q0',B{1,2}(1),'lab',{lab}); end
    end
    A = rolling(abs(E), te, day, 500, .05);  in = abs(E(te,:)) <= A;
    r = summary(all(in,2), A, P(te,:), Y(te,:), viol, mon, wk);  r.perbus = 100*mean(in(:));  R(end+1,:) = {name,'Per bus, daily, last 500',r};
end
save(fullfile(out,'real.mat'), 'R', 'keep');
write_tables(R, out);  draw(R, out);
fprintf('\nFinished. Results are in "%s".\n', out);
end

function q = rolling(S, te, day, w, a)
q = zeros(numel(te), size(S,2));
for d = unique(day)', i = find(day == d);  j = te(i(1));  q(i,:) = repmat(cpdt_quantile(S(j-w:j-1,:),a), numel(i), 1); end
end

function q = adaptive(S, te, day, w, a, g)
q = zeros(numel(te),1);  at = a;  last = -1;
for k = 1:numel(te)
    if day(k) ~= last, last = day(k);  C = sort(S(te(k)-w:te(k)-1)); end
    r = ceil((w+1)*(1-at));  if r > w, q(k) = inf; elseif r < 1, q(k) = 0; else, q(k) = C(r); end
    at = at + g*(a - (S(te(k)) > q(k)));
end
end

function r = summary(in, H, P, Y, viol, mon, wk)
r.cover = 100*mean(in);  w = 2e3*mean(H,2);  r.width = mean(w(isfinite(w)));  r.inf = 100*mean(isinf(w));
u = unique(mon)';  r.month = arrayfun(@(m) 100*mean(in(mon==m)), u);  r.months = u;
v = unique(wk)';   c = arrayfun(@(k) 100*mean(in(wk==k)), v);  r.weeks = c;  r.worst = min(c);
al = any(P-H < .95 | P+H > 1.05, 2);  r.missed = 100*mean(viol & ~al);  r.alarm = 100*mean(al);  r.false = 100*mean(al & ~viol);
r.point = 100*mean(viol & ~any(P < .95 | P > 1.05, 2));
end

function P = ridge(X, Y, Xv, Yv, Xa)
mx = mean(X,1);  sx = std(X,1,1)+1e-8;  z = @(A) [bsxfun(@rdivide,bsxfun(@minus,A,mx),sx) ones(size(A,1),1)];
Z = z(X);  best = inf;
for l = 10.^(-3:4)
    B = (Z'*Z + l*diag([ones(1,size(X,2)) 0]))\(Z'*Y);  e = z(Xv)*B - Yv;  if mean(e(:).^2) < best, best = mean(e(:).^2);  K = B; end
end
P = z(Xa)*K;
end

function write_tables(R, out)
fid = fopen(fullfile(out,'real_tables.txt'),'w');  c = fopen(fullfile(out,'real_results.csv'),'w');
fprintf(c,'predictor,band,joint,worst_week,width,infinite,missed,missed_point,alarm,false_alarm,months...\n');
for i = 1:size(R,1)
    r = R{i,3};
    if ~isstruct(r), fprintf('\n%s  RMSE %.2f / %.2f mpu\n', R{i,1}, r);  fprintf(fid,'\n%s  RMSE %.2f / %.2f mpu\n', R{i,1}, r);  fprintf(c,'%s,RMSE,%.6g,%.6g\n',R{i,1},r);  continue, end
    s = sprintf('  %-40s joint %5.1f  worst week %5.1f  width %6.2f  inf %4.1f  missed %5.2f (point %5.2f)  false %5.1f | %s\n', R{i,2}, r.cover, r.worst, r.width, r.inf, r.missed, r.point, r.false, sprintf('%5.1f',r.month));
    fprintf('%s',s);  fprintf(fid,'%s',s);
    fprintf(c,'%s,"%s",%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g%s\n', R{i,1}, R{i,2}, r.cover, r.worst, r.width, r.inf, r.missed, r.point, r.alarm, r.false, sprintf(',%.6g',r.month));
end
fclose(fid);  fclose(c);
end

function [t, D, nm] = read_zip(z)
d = tempname;  mkdir(d);  unzip(z, d);  f = dir(fullfile(d,'*.csv'));  f = sort({f.name});  t = [];  D = [];
for i = 1:numel(f)
    fid = fopen(fullfile(d,f{i}));  h = strsplit(strtrim(fgetl(fid)), ',');  nm = h(2:end);
    c = textscan(fid, ['%s' repmat('%f',1,numel(nm))], 'Delimiter', ',', 'EmptyValue', NaN);  fclose(fid);
    s = char(c{1});  p = @(j) sscanf(s(:,j)', ['%' int2str(numel(j)) 'd']);
    t = [t; datenum([p(1:4) p(6:7) p(9:10) p(12:13) p(15:16) p(18:19)])];  D = [D; [c{2:end}]];
end
rmdir(d,'s');
end

function draw(R, out)
% Weekly joint coverage: mean over the networks (a) and ridge regression (b)
N = {'Joint, calibrated once','Joint, daily, last 500','Joint, daily, last 500, adaptive level'};
co = {[.33 .33 .33],[217 96 26]/255,[31 95 166]/255};  sty = {':s','--^','-o'};
f = figure('Color','w','Units','centimeters','Position',[2 2 17.5 7.5],'PaperUnits','centimeters','PaperPosition',[0 0 17.5 7.5]);
for a = 1:2
    axes('Position',[.08+.5*(a-1) .30 .40 .58]);  hold on;
    for b = 1:3
        i = find(strcmp(R(:,2),N{b}) & (strncmp(R(:,1),'Ridge',5) == (a==2)));  w = [];
        for k = i', w = [w; R{k,3}.weeks]; end %#ok<AGROW>
        plot(1:size(w,2), mean(w,1), sty{b}, 'Color', co{b}, 'LineWidth', 1.2, 'MarkerSize', 3.5);
    end
    plot([0 36],[95 95],'-','Color',[.7 .7 .7]);  ylim([0 118]);  set(gca,'YTick',0:20:100);  xlim([0 36]);  grid on;
    set(gca,'FontName','Times New Roman','FontSize',9,'Box','off');  xlabel('Week from 1 December 2024');
    if a == 1, ylabel('All voltages covered at once (%)');  title('(a) Neural networks','FontWeight','normal'); else, title('(b) Ridge regression','FontWeight','normal'); end
end
axes('Position',[.05 .02 .93 .09]);  hold on;  axis([0 3 0 1]);  axis off;  T = {'Calibrated once','Recalibrated daily','Daily, adaptive level'};
for b = 1:3, plot(b-[.95 .85],[.5 .5],sty{b},'Color',co{b},'LineWidth',1.2,'MarkerSize',3.5);  text(b-.8,.5,T{b},'FontName','Times New Roman','FontSize',9); end
print(f, fullfile(out,'Fig7.png'), '-dpng', '-r300');  close(f);
end
