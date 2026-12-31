function cpdt_tables(F, out)
%CPDT_TABLES  Prints the paper's tables; also writes tables.txt and all_results.csv.
[S,v] = cpdt_collect(F,out);  [cn,~] = cpdt_conditions();
fid = fopen(fullfile(out,'all_results.csv'),'w');
fprintf(fid,'feeder,seed,section,condition,method,joint,perbus,width,missed,precision,recall,f1,violations\n');
for i = 1:size(v,1), fprintf(fid,'%d,%d,%s,%s,"%s"%s\n',v(i,1:2),S{i,1},S{i,2},S{i,3},sprintf(',%.8g',v(i,3:10))); end
fclose(fid);
fid = fopen(fullfile(out,'tables.txt'),'w');
get = @(n,sec,con,m,c) mean(v(v(:,1)==n & strcmp(S(:,1),sec) & strcmp(S(:,2),con) & strcmp(S(:,3),m), c+2));
say(fid,'RMSE (mpu):');  for n = F, say(fid,'  %d buses %.2f',n,get(n,'fit','','RMSE (mpu)',1)); end
say(fid,'\n\nTABLE 4  Joint coverage (%%) / mean width (mpu)\n%-24s','');  for n = F, say(fid,'%14d',n); end
for m = {'CP per bus','MC per bus','QRNN','GP (ARD)','CP joint, uniform','CP joint, scaled','CQR joint, scaled','MC joint, scaled'}
    say(fid,'\n%-24s',m{1});  for n = F, say(fid,'%8.1f /%5.2f',get(n,'main','',m{1},1),get(n,'main','',m{1},3)); end
end
A = intersect([33 141],F);  say(fid,'\n\nTABLE 7  Missed (%%), precision, F1\n%-24s','');  for n = A, say(fid,'%24d',n); end
for m = {'Surrogate only','CP per bus','CP joint, uniform','CP joint, scaled','CP joint, lower only','CQR joint, scaled','MC joint, lower only'}
    say(fid,'\n%-24s',m{1});  for n = A, say(fid,'%8.2f%8.3f%8.3f',get(n,'main','',m{1},4),get(n,'main','',m{1},5),get(n,'main','',m{1},7)); end
end
M = {'MC joint, nominal model','CP joint, not recalibrated','CP joint, recalibrated','CQR joint, recalibrated','MC joint, recalibrated'};
say(fid,'\n\nTABLE 8  Joint coverage (%%) / mean width (mpu), mean over feeders\n%-30s%14s%14s%14s%14s%14s','','MC nominal','CP not recal','CP recal','CQR recal','MC recal');
for k = 1:numel(cn)
    say(fid,'\n%-30s',cn{k});
    for m = M, a = 0;  b = 0;  for n = F, a = a+get(n,'field',cn{k},m{1},1);  b = b+get(n,'field',cn{k},m{1},3); end,  say(fid,'%8.1f /%5.1f',a/numel(F),b/numel(F)); end
end
say(fid,'\n\nField samples (common load error): joint coverage / width');
for m = [20 50 100 200 500 1000 2000]
    say(fid,'\n%6d',m);  for n = F, say(fid,'%8.1f /%5.1f',get(n,'samples',sprintf('%d',m),M{3},1),get(n,'samples',sprintf('%d',m),M{3},3)); end
end
say(fid,'\n');  fclose(fid);
end
function say(fid, varargin)
fprintf(varargin{:});  fprintf(fid, varargin{:});
end
