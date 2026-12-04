// A deterministic shock schedule: e = 1 in periods 1 and 2, known in advance; x's perfect-foresight path is
// 1, 1.7, 1.19, 0.833 in periods 1-4 (tests/test_sweep_dynare_cancel.py).
var x;
varexo e;
parameters rho;
rho = 0.7;
model;
  x = rho*x(-1) + e;
end;
initval;
  x = 0;
  e = 0;
end;
shocks;
  var e;
  periods 1:2;
  values 1;
end;
perfect_foresight_setup(periods=4);
perfect_foresight_solver;
