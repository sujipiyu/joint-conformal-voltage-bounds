function [names, C] = cpdt_conditions()
%CPDT_CONDITIONS  Nominal noise model (first) and the five field conditions.
c = struct('load',.03,'common',0,'soc',.10,'z',.01,'zbias',0,'meas',.0005,'heavy',false);
names = {'Nominal','Load noise doubled (6%)','Common load error (5%)','Heavy-tailed load noise (t3)','Line impedance +5%','Arrival SoC spread doubled'};
C = repmat(c, 1, 6);
C(2).load = .06;  C(3).common = .05;  C(4).load = .06;  C(4).heavy = true;  C(5).zbias = .05;  C(6).soc = .20;
end
