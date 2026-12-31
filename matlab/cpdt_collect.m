function [S, v] = cpdt_collect(feeders, out)
%CPDT_COLLECT  All seeds as text columns S (section, condition, method) and v = [feeder seed metrics(1:8)].
S = cell(0,3);  v = zeros(0,10);
for n = feeders
    d = dir(fullfile(out, sprintf('main_%d_seed*.mat', n)));
    for i = 1:numel(d)
        L = load(fullfile(out,d(i).name));  sd = sscanf(d(i).name, sprintf('main_%d_seed%%d',n));
        for k = 1:size(L.R,1), m = nan(1,8);  z = L.R{k,4};  m(1:numel(z)) = z;  S(end+1,:) = L.R(k,1:3);  v(end+1,:) = [n sd m]; end %#ok<AGROW>
    end
end
end
