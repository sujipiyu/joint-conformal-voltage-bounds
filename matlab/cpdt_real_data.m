function Z = cpdt_real_data(zipfile)
%CPDT_REAL_DATA  Reads the measured data and applies the split of REAL_DATA_PLAN.txt (same as cpdt_real).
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
Z = struct('X',X,'Y',Y,'t',t,'tr',tr,'va',va,'ca',ca,'te',te,'lab',{lab});
Z.ridge = ridge(X(tr,:), Y(tr,:), X(va,:), Y(va,:), X);
end

function P = ridge(X, Y, Xv, Yv, Xa)
mx = mean(X,1);  sx = std(X,1,1)+1e-8;  z = @(A) [bsxfun(@rdivide,bsxfun(@minus,A,mx),sx) ones(size(A,1),1)];
Z = z(X);  best = inf;
for l = 10.^(-3:4)
    B = (Z'*Z + l*diag([ones(1,size(X,2)) 0]))\(Z'*Y);  e = z(Xv)*B - Yv;  if mean(e(:).^2) < best, best = mean(e(:).^2);  K = B; end
end
P = z(Xa)*K;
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
