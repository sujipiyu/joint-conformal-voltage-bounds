function cpdt_run_all(quick)
%CPDT_RUN_ALL  Runs the whole study and writes tables and figures to "results".
%   cpdt_run_all(true)   quick test: 33 buses, 1 seed, few epochs (minutes)
%   cpdt_run_all         full study: four feeders, 10 seeds (hours)
% A run that is stopped can be started again: finished seeds are kept.
if nargin < 1, quick = false; end
if quick
    cpdt_study(33, 1, 30, 100, 'results_quick');
    cpdt_tables(33, 'results_quick');
    fprintf('\nQuick test finished. Now run:  cpdt_run_all\n');  return
end
for n = [33 69 141 533], cpdt_study(n, 10, 300, 2000, 'results'); end
cpdt_ablation('results');
cpdt_timing('results');
cpdt_tables([33 69 141 533], 'results');
cpdt_figures('results');
fprintf('\nFinished. Results are in the "results" folder.\n');
end
