function cpdt_figures(out)
%CPDT_FIGURES  Fig2.png to Fig6.png at 300 dpi (Fig. 1 is a drawing) and day.csv.
B = [31 95 166]/255;  O = [217 96 26]/255;  G = [26 143 106]/255;  K = [.33 .33 .33];  FD = [33 69 141 533];
[S,v] = cpdt_collect(FD,out);  [cn,~] = cpdt_conditions();  g = cpdt_feeder(33);  ns = g.ns;
L = load(fullfile(out,'main_33_seed01.mat'));  F = L.F;
sel = @(n,sec,con,m,c) v(v(:,1)==n & strcmp(S(:,1),sec) & strcmp(S(:,2),con) & strcmp(S(:,3),m), c+2);

f = newfig(17.5,7);  axes('Position',[.09 .19 .38 .70]);  hold on;  a = F.Yt(:,ns);  b = F.Pt(:,ns);  l = [min(a(:))-.002 1.003];
plot(a(:),b(:),'.','Color',B,'MarkerSize',2);  plot(l,l,'-','Color',O);  fin('Load-flow voltage (pu)','Predicted voltage (pu)','(a)');  xlim(l);  ylim(l);
axes('Position',[.59 .19 .38 .70]);  hold on;  R = abs(F.Rc);  u = 2e3*cpdt_quantile(max(R(:,ns),[],2),.05);
sc = 2e3*F.s*cpdt_quantile(max(bsxfun(@rdivide,R(:,ns),F.s(ns)),[],2),.05);  pb = 2e3*cpdt_quantile(R,.05);
plot([2 33],[u u],'--','Color',K,'LineWidth',1.3);  plot(ns,sc(ns),'-o','Color',B,'MarkerSize',3,'LineWidth',1.2);  plot(ns,pb(ns),'-s','Color',O,'MarkerSize',3,'LineWidth',1.2);
legend({'Joint, uniform','Joint, scaled','Per bus'},'Location','northeast','FontSize',8,'Box','off');  fin('Bus','95% band width (mpu)','(b)');  xlim([1 34]);  ylim([0 1.6*max([u sc(ns)])]);  out_(f,out,2);

f = newfig(13.5,7.5);  hold on;  M = {'CP joint, scaled','MC joint, scaled','CP per bus','MC per bus','QRNN'};  sty = {'-o','-^',':o',':^',':s'};  co = {B,G,B,G,O};
for i = 1:5
    m = zeros(1,4);  e = m;  for k = 1:4, z = sel(FD(k),'main','',M{i},1);  m(k) = mean(z);  e(k) = std(z); end
    bars(1:4,m,e,sty{i},co{i});
end
plot([.8 4.2],[95 95],'--','Color',K);  set(gca,'XTick',1:4,'XTickLabel',{'33 buses','69 buses','141 buses','533 buses'});
legend([M {'95% target'}],'Location','eastoutside','FontSize',8,'Box','off');  fin('','All buses covered at once (%)','');  xlim([.8 4.2]);  ylim([0 104]);  out_(f,out,3);

f = newfig(17.5,8);  M = {'MC joint, nominal model','CP joint, not recalibrated','CP joint, recalibrated'};  sty = {'^','s','o'};  co = {G,O,B};
for k = 1:4
    ax = axes('Position',[.235+.19*(k-1) .30 .165 .58]);  hold on;
    for i = 1:3, m = zeros(1,6);  for j = 1:6, m(j) = mean(sel(FD(k),'field',cn{j},M{i},1)); end,  plot(m,1:6,sty{i},'Color',co{i},'MarkerFaceColor',co{i},'MarkerSize',5); end
    plot([95 95],[.5 6.5],'--','Color',K);  set(ax,'YDir','reverse','YTick',1:6,'XTick',[0 50 95]);
    if k == 1, set(ax,'YTickLabel',cn); else, set(ax,'YTickLabel',{}); end
    fin('Coverage (%)','',sprintf('%d buses',FD(k)));  xlim([0 102]);  ylim([.5 6.5]);
    if k == 1, h = legend(M,'Orientation','horizontal');  set(h,'Position',[.2 .03 .7 .06],'FontSize',8); end
end
out_(f,out,4);

f = newfig(17.5,6.5);  N = [20 50 100 200 500 1000 2000];
for c = 1:2
    axes('Position',[.09+.5*(c-1) .21 .38 .67]);  hold on;
    for k = 1:2
        fd = [33 533];  co = {B,O};  sty = {'-o','-s'};  m = zeros(1,7);  e = m;
        for i = 1:7, z = sel(fd(k),'samples',sprintf('%d',N(i)),M{3},2*c-1);  m(i) = mean(z);  e(i) = std(z); end
        bars(log10(N)+.012*(k-1),m,e,sty{k},co{k});
    end
    set(gca,'XTick',log10(N),'XTickLabel',{'20','50','100','200','500','1k','2k'});  xlim([1.2 3.4]);
    if c == 1, plot([1.2 3.4],[95 95],'--','Color',K);  fin('Field calibration samples','All buses covered at once (%)','(a)');
    else, legend({'33 buses','533 buses'},'Location','southwest','FontSize',8,'Box','off');  y = ylim;  ylim([0 y(2)]);  fin('Field calibration samples','Mean band width (mpu)','(b)'); end
end
out_(f,out,5);

f = newfig(13.5,7.2);  hold on;  q = cpdt_quantile(max(bsxfun(@rdivide,-F.Rc(:,ns),F.s(ns)),[],2),.05);  lo = min(bsxfun(@minus,F.dayP(:,ns),q*F.s(ns)),[],2);  t = min(F.dayV(:,ns),[],2);  h = 0:23;  al = lo < .93;
plot(h,t,'-o','Color',G,'LineWidth',1.3,'MarkerSize',4);  plot(h,lo,'-','Color',B,'LineWidth',1.3);  plot([-.5 23.5],[.93 .93],'--','Color',K);  plot(h(al),lo(al),'v','Color',O,'MarkerFaceColor',O,'MarkerSize',5);
legend({'Load flow','Joint lower bound','0.93 pu limit','Alarm'},'Location','north','FontSize',8,'Box','off');  fin('Hour of day','Lowest bus voltage (pu)','');  xlim([-.5 23.5]);  out_(f,out,6);
fid = fopen(fullfile(out,'day.csv'),'w');  fprintf(fid,'hour,min_voltage,lower_bound,alarm,violation\n');  fprintf(fid,'%d,%.6f,%.6f,%d,%d\n',[h' t lo al t<.93]');  fclose(fid);
end
function f = newfig(w,h), f = figure('Color','w','Units','centimeters','Position',[2 2 w h],'PaperUnits','centimeters','PaperPosition',[0 0 w h]); end
function fin(x,y,t), set(gca,'FontName','Times New Roman','FontSize',9,'Box','off');  grid on;  xlabel(x);  ylabel(y);  title(t,'FontWeight','normal'); end
function out_(f,out,k), print(f,fullfile(out,sprintf('Fig%d.png',k)),'-dpng','-r300');  close(f); end
function bars(x,m,e,s,c)
for i = 1:numel(x), plot(x([i i]),m(i)+[-1 1]*e(i),'-','Color',c,'LineWidth',1,'HandleVisibility','off'); end
plot(x,m,s,'Color',c,'LineWidth',1.2,'MarkerSize',5);
end
