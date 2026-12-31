function r = cpdt_score(lo, hi, Y, g)
%CPDT_SCORE  [joint cover %, per-bus cover %, width mpu, missed %, precision, recall, F1, violations %]
lo = lo(:,g.ns);  hi = hi(:,g.ns);  Y = Y(:,g.ns);  ok = Y >= lo & Y <= hi;
a = any(lo < g.vlim,2);  t = any(Y < g.vlim,2);  tp = sum(a & t);
pr = tp/max(sum(a),1);  re = tp/max(sum(t),1);  w = 1e3*mean(hi(:)-lo(:));  if isinf(w), w = NaN; end
r = [100*mean(all(ok,2)) 100*mean(ok(:)) w 100*mean(t & ~a) pr re 2*pr*re/max(pr+re,1e-12) 100*mean(t)];
end
