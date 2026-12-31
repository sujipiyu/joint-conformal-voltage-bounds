function get_socal_data(mode)
%GET_SOCAL_DATA  15-minute voltages and powers from the SoCal 28-Bus dataset (Caltech, CC BY 4.0).
%   get_socal_data test    one day, to check access -> socal_test.csv
%   get_socal_data         September 2024 to July 2025 -> socal_15min.zip
% Python is not needed. You sign in to GitHub in your browser; the login is kept only
% until MATLAB is closed and is not written to disk. If a run stops, start it again:
% finished months are kept.
if nargin < 1, mode = 'full'; end
reg = registers();  key = sign_in();
if strcmpi(mode,'test')
    ok = one_file(key, reg, [2024 11 14], [2024 11 15], 'socal_test.csv');
    fprintf('\nSaved socal_test.csv with %d of %d registers.\n', ok, numel(reg));  return
end
files = cell(1,11);
for m = 1:11
    a = [2024 8+m 1];  b = [2024 9+m 1];                       % datenum carries months above 12 into 2025
    d = datevec(datenum(a(1),a(2),a(3)));  files{m} = sprintf('socal_%04d_%02d.csv', d(1), d(2));
    if exist(files{m},'file'), fprintf('%s already downloaded\n', files{m});  continue, end
    fprintf('Downloading %04d-%02d (this can take several minutes) ...\n', d(1), d(2));
    ok = one_file(key, reg, a, b, files{m});  fprintf('   %d of %d registers\n', ok, numel(reg));
end
zip('socal_15min.zip', files);
fprintf('\nSaved socal_15min.zip.\n');
end

function ok = one_file(key, reg, a, b, out)
t0 = datenum(a(1),a(2),a(3));  t1 = datenum(b(1),b(2),b(3));  n = round((t1-t0)*96);
V = fetch(key, reg, t0, t1);  ok = sum(any(~isnan(V),1));
if ok == 0, error('No data came back for this period.'); end
fid = fopen(out,'w');  fprintf(fid,'time_utc');  fprintf(fid,',%s',reg{:});  fprintf(fid,'\n');
T = datestr(t0 + (0:n-1)'/96, 'yyyy-mm-dd HH:MM:SS');
for j = 1:n
    fprintf(fid,'%s',T(j,:));
    for i = 1:numel(reg), if isnan(V(j,i)), fprintf(fid,','); else, fprintf(fid,',%.3f',V(j,i)); end, end
    fprintf(fid,'\n');
end
fclose(fid);
end

function V = fetch(key, reg, t0, t1)
% One request. If the reply is cut off: try again, then halve the meters, then halve the days.
for attempt = 1:2
    [V, msg] = request(key, reg, t0, t1);
    if isempty(msg), return, end
    pause(5);
end
m = numel(reg);  days = round(t1-t0);
if m > 1
    fprintf('   Reply incomplete, asking for smaller pieces (%d registers) ...\n', m);  h = floor(m/2);
    V = [fetch(key, reg(1:h), t0, t1), fetch(key, reg(h+1:end), t0, t1)];
elseif days > 1
    tm = t0 + floor(days/2);  V = [fetch(key, reg, t0, tm); fetch(key, reg, tm, t1)];
else
    fprintf('   Skipped %s on %s: %s\n', reg{1}, datestr(t0,'yyyy-mm-dd'), msg);  V = nan(96,1);
end
end

function [V, msg] = request(key, reg, t0, t1)
n = round((t1-t0)*96);  V = nan(n, numel(reg));  msg = '';  iso = @(t) [datestr(t,'yyyy-mm-dd') 'T00:00:00'];
body = sprintf('{"magnitudes_for":%s,"phasors_for":[],"waveforms_for":[],"time_range":["%s","%s"],"resolution":900}', ...
    ['["' strjoin(reg,'","') '"]'], iso(t0), iso(t1));
o = weboptions('MediaType','application/json', 'ContentType','binary', 'Timeout',3600, 'HeaderFields',{'Authorization',['Bearer ' key]});
d = tempname;  mkdir(d);  f = fullfile(d,'data.zip');
try
    z = webwrite('https://socal28bus.caltech.edu/api/data', body, o);
    fid = fopen(f,'w');  fwrite(fid, uint8(z), 'uint8');  fclose(fid);  unzip(f, d);
catch e
    msg = strtok(e.message, sprintf('\n'));  rmdir(d,'s');
    if ~isempty(regexp(e.identifier,'HTTP40[13]','once'))
        setappdata(0,'socal_login',[]);
        error('The server refused access or the sign-in expired. Run the command again and sign in.\n%s', e.message);
    end
    if ~isempty(strfind(e.identifier,'HTTP429')), fprintf('   Too many requests, waiting one minute ...\n');  pause(60); end %#ok<STREMP>
    return
end
list = all_files(d);
for i = 1:numel(reg)
    k = find(strcmp(list(:,2), [reg{i} '.csv']), 1);
    if isempty(k), continue, end
    fid = fopen(list{k,1});  h = fgetl(fid);
    if ~ischar(h), fclose(fid);  continue, end
    if ~strcmp(strtrim(h),'t,v'), fclose(fid);  error('Unexpected file layout in %s: "%s".', reg{i}, h); end
    c = textscan(fid, '%s %f', 'Delimiter', ',');  fclose(fid);
    if isempty(c{2}), continue, end
    s = char(c{1}(1:numel(c{2})));  p = @(j) sscanf(s(:,j)', ['%' int2str(numel(j)) 'd']);
    t = datenum([p(1:4) p(6:7) p(9:10) p(12:13) p(15:16) p(18:19)]);
    r = round((t-t0)*96) + 1;  g = r >= 1 & r <= n;  V(r(g),i) = c{2}(g);
end
rmdir(d,'s');
end

function L = all_files(d)
L = cell(0,2);  q = dir(d);
for i = 1:numel(q)
    if q(i).name(1) == '.', continue, end
    f = fullfile(d,q(i).name);
    if q(i).isdir, L = [L; all_files(f)]; else, L(end+1,:) = {f, q(i).name}; end %#ok<AGROW>
end
end

function key = sign_in()
s = [];  if isappdata(0,'socal_login'), s = getappdata(0,'socal_login'); end
if ~isempty(s) && now < s.until, key = s.key;  return, end
id = 'Iv23liatKIFoXYtBW2eU';                                   % the dataset's own GitHub app
r = github('https://github.com/login/device/code', ['{"client_id":"' id '"}']);
fprintf('\n1. Your browser opens %s\n2. Sign in with the approved GitHub account.\n3. Enter this code:   %s\n\nWaiting ...\n', r.verification_uri, r.user_code);
try, clipboard('copy', r.user_code);  fprintf('(The code is also on your clipboard: Ctrl+V)\n'); catch, end
web(r.verification_uri, '-browser');
w = num(r.interval) + 1;  stop = now + num(r.expires_in)/86400;
while now < stop
    pause(w);
    q = github('https://github.com/login/oauth/access_token', ['{"client_id":"' id '","device_code":"' r.device_code ...
        '","grant_type":"urn:ietf:params:oauth:grant-type:device_code"}']);
    if isfield(q,'access_token')
        key = q.access_token;  setappdata(0,'socal_login',struct('key',key,'until',now+7/24));  fprintf('Signed in.\n\n');  return
    elseif strcmp(q.error,'slow_down'), w = w + 5;
    elseif ~strcmp(q.error,'authorization_pending'), error('GitHub sign-in failed: %s', q.error);
    end
end
error('The code expired. Run the command again.');
end

function r = github(url, body)
r = webwrite(url, body, weboptions('MediaType','application/json', 'ContentType','text', 'Timeout',30, 'HeaderFields',{'Accept','application/json'}));
r = char(r);
if ~isempty(r) && r(1) == '{', r = jsondecode(r);  return, end
p = strsplit(r,'&');  r = struct();                            % GitHub's other reply format
for i = 1:numel(p), k = strfind(p{i},'=');  r.(p{i}(1:k(1)-1)) = urldecode(p{i}(k(1)+1:end)); end
end

function x = num(x)
if ischar(x), x = str2double(x); end
end

function r = registers()
r = {'egauge_3-Mains_Power', 'egauge_3-L1', 'egauge_3-L2', 'egauge_3-L3', ...
     'egauge_4-Mains_Power', 'egauge_4-L1', 'egauge_4-L2', 'egauge_4-L3', ...
     'egauge_5-Mains_Power', 'egauge_5-L1', 'egauge_5-L2', 'egauge_5-L3', ...
     'egauge_6-Mains_Power', 'egauge_6-L1', 'egauge_6-L2', 'egauge_6-L3', ...
     'egauge_7-Mains_Power', 'egauge_7-L1', 'egauge_7-L2', 'egauge_7-L3', ...
     'egauge_8-Mains_Power', 'egauge_8-L1', 'egauge_8-L2', 'egauge_8-L3', ...
     'egauge_9-Mains_Power', 'egauge_9-L1', 'egauge_9-L2', 'egauge_9-L3', ...
     'egauge_10-Mains_Power', 'egauge_10-L1', 'egauge_10-L2', 'egauge_10-L3', ...
     'egauge_11-Mains_Power', 'egauge_11-L1', 'egauge_11-L2', 'egauge_11-L3', ...
     'egauge_12-Mains_Power', 'egauge_12-L1', 'egauge_12-L2', 'egauge_12-L3', ...
     'egauge_13-Mains_Power', 'egauge_13-L3', 'egauge_13-L2', 'egauge_13-L1', ...
     'egauge_14-Mains_Power', 'egauge_14-L3', 'egauge_14-L2', 'egauge_14-L1', ...
     'egauge_15-Mains_Power', 'egauge_15-L3', 'egauge_15-L2', 'egauge_15-L1', ...
     'egauge_16-Mains_Power', 'egauge_16-PF_Power', 'egauge_16-SouthPV_Power', 'egauge_16-NorthPV_Power', ...
     'egauge_16-L1', 'egauge_16-L2', 'egauge_16-L3', 'egauge_17-V_ab', ...
     'egauge_17-V_bc', 'egauge_17-V_ca', 'egauge_18-V_ab', 'egauge_18-V_bc', ...
     'egauge_18-V_ca', 'egauge_19-Mains_Power', 'egauge_19-L1', 'egauge_19-L2', ...
     'egauge_19-L3', 'egauge_20-Mains_Power', 'egauge_20-L1', 'egauge_20-L2', ...
     'egauge_20-L3', 'egauge_21-Mains_Power', 'egauge_21-L1', 'egauge_21-L2', ...
     'egauge_21-L3', 'egauge_22-Mains_Power', 'egauge_22-es1_Power', 'egauge_22-es2_Power', ...
     'egauge_22-es3_Power', 'egauge_22-es4_Power', 'egauge_22-es5_Power', 'egauge_22-L1', ...
     'egauge_22-L2', 'egauge_22-L3', 'egauge_23-Mains_Power', 'egauge_23-mi51_Power', ...
     'egauge_23-mi52_Power', 'egauge_23-mi53_Power', 'egauge_23-mi54_Power', 'egauge_23-mi55_Power', ...
     'egauge_23-L1', 'egauge_23-L2', 'egauge_23-L3', 'egauge_24-Mains_Power', ...
     'egauge_24-es1_Power', 'egauge_24-es2_Power', 'egauge_24-es3_Power', 'egauge_24-es4_Power', ...
     'egauge_24-L1', 'egauge_24-L2', 'egauge_24-L3'};
end
