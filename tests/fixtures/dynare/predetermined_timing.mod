// predetermined_variables: k is written at the start of the period (k(+1) = rho*k + e), so output y = k cannot
// move on impact; Dynare shifts k's timing back one period, giving y's response 0, 1, rho, rho^2 to a unit e.
// tests/test_sweep_dynare_cancel.py checks it against the same model written in end-of-period timing.
var k y;
predetermined_variables k;
varexo e;
parameters rho;
rho = 0.7;
model(linear);
  k(+1) = rho*k + e;
  y = k;
end;
shocks;
  var e; stderr 1;
end;
stoch_simul(order=1, irf=4);
