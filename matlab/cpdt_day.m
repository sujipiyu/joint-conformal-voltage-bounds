function X = cpdt_day()
%CPDT_DAY  24 hourly inputs at 30% penetration.
b = [.50 .45 .42 .40 .42 .50 .60 .75 .85 .88 .90 .92 .90 .88 .87 .88 .90 .92 .95 .93 .88 .80 .70 .58]';
X = [(0:23)' repmat([.30 .60],24,1) b repmat([.40 5],24,1)];
end
