function cpdt_ablation(out, seeds, epochs)
%CPDT_ABLATION  Network size, dropout and number of training scenarios, 33 buses.
if nargin < 2, seeds = 5; end
if nargin < 3, epochs = 300; end
b = [128 128 64];
J = {'layers 128',128,0,10000; 'layers 128-128',[128 128],0,10000; 'layers 128-128-64',b,0,10000; 'layers 128-128-64-32',[b 32],0,10000; ...
     'layers 64-64-32',[64 64 32],0,10000; 'layers 256-256-128',[256 256 128],0,10000; 'dropout 0.05',b,.05,10000; 'dropout 0.15',b,.15,10000; ...
     'dropout 0.25',b,.25,10000; 'N 1000',b,0,1000; 'N 2000',b,0,2000; 'N 5000',b,0,5000; 'N 20000',b,0,20000};
g = cpdt_feeder(33);  ns = g.ns;  [~,C] = cpdt_conditions();  A = zeros(size(J,1),6);
for i = 1:size(J,1)
    r = zeros(seeds,3);  N = J{i,4};  k = round(.6*N);  v = round(.1*k);
    for sd = 1:seeds
        rng(1000+sd);  X = cpdt_draw(N);  Y = cpdt_simulate(g,X,C(1));  Z = cpdt_draw(4000);  V = cpdt_simulate(g,Z,C(1));
        net = cpdt_train(X(v+1:k,:),Y(v+1:k,:),X(1:v,:),Y(1:v,:),epochs,J{i,2},J{i,3});
        s = max(std(Y(1:v,:)-cpdt_predict(net,X(1:v,:)),1,1),1e-5);  P = cpdt_predict(net,Z);  c = 1:2000;  t = 2001:4000;
        S = bsxfun(@rdivide,abs(V-P),s);  q = cpdt_quantile(max(S(c,ns),[],2),.05);
        m = cpdt_score(bsxfun(@minus,P(t,:),q*s),bsxfun(@plus,P(t,:),q*s),V(t,:),g);  E = V(t,ns)-P(t,ns);
        r(sd,:) = [1e3*sqrt(mean(E(:).^2)) m(1) m(3)];
    end
    A(i,:) = [mean(r,1) std(r,0,1)];  fprintf('%-22s RMSE %.2f  joint %.1f%%  width %.2f mpu\n', J{i,1}, A(i,1:3));
end
fid = fopen(fullfile(out,'ablation.csv'),'w');  fprintf(fid,'configuration,rmse,joint,width,rmse_sd,joint_sd,width_sd\n');
for i = 1:size(J,1), fprintf(fid,'%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n',J{i,1},A(i,:)); end
fclose(fid);
end
