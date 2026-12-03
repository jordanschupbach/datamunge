/* C tests for datamunge/algorithms/almeida_pineda.h. */
#include <datamunge/algorithms/almeida_pineda.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_AlmeidaPinedaNetwork net;
  const size_t outs[] = {2};
  CHECK_OK(datamunge_algorithms_almeida_pineda_network(3, 1, outs, 1, 0.3, 42, &net));
  CHECK(net.num_units == 3 && net.num_inputs == 1 && net.output_count == 1 && net.output_units[0] == 2);
  for (size_t i = 0; i < 3; ++i) {
    CHECK(net.W[i * 3 + i] == 0.0);    /* no self-loops */
    if (i < 1) CHECK(net.W[i * 3 + 2] == 0.0); /* clamped rows stay zero */
  }
  CHECK(net.W[1 * 3 + 0] != 0.0);

  /* Hand-set weights: unit1 = tanh(x0), unit2 = tanh(unit1); undamped relax converges in 3 sweeps. */
  for (size_t k = 0; k < 9; ++k) net.W[k] = 0.0;
  net.W[1 * 3 + 0] = 1.0;
  net.W[2 * 3 + 1] = 1.0;
  const double in[] = {0.5};
  datamunge_algorithms_AlmeidaPinedaSettleOptions o = {100, 1e-12, 1.0};
  datamunge_algorithms_AlmeidaPinedaState s;
  CHECK_OK(datamunge_algorithms_almeida_pineda_settle(&net, in, 1, &o, &s));
  CHECK(s.converged && s.iterations == 3);
  CHECK(s.x[0] == 0.5);
  CHECK_NEAR(s.x[1], tanh(0.5), 1e-15);
  CHECK_NEAR(s.x[2], tanh(tanh(0.5)), 1e-15);
  CHECK_NEAR(s.a[2], tanh(0.5), 1e-15);
  CHECK(s.residuals[2] == 0.0);
  datamunge_algorithms_AlmeidaPinedaState_free(&s);

  /* Gradient: dE/dW_21 = (x2 - t) f'(a2) x1, compared with the closed form. */
  const double t[] = {0.0};
  datamunge_algorithms_AlmeidaPinedaGradient g;
  CHECK_OK(datamunge_algorithms_almeida_pineda_gradient(&net, in, 1, t, 1, &o, &g));
  const double x1 = tanh(0.5), x2 = tanh(x1);
  CHECK_NEAR(g.error, 0.5 * x2 * x2, 1e-15);
  CHECK_NEAR(g.dW[2 * 3 + 1], x2 * (1.0 - x2 * x2) * x1, 1e-14);
  CHECK(g.dW[0] == 0.0 && g.dW[2 * 3 + 2] == 0.0);
  CHECK(g.converged);
  datamunge_algorithms_AlmeidaPinedaGradient_free(&g);

  double p = 0.0;
  CHECK_OK(datamunge_algorithms_almeida_pineda_predict(&net, in, 1, 10, 1.0, &p));
  CHECK_NEAR(p, x2, 1e-15);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_almeida_pineda_settle(&net, in, 0, &o, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "almeida_pineda_settle: input shorter than num_inputs");
  CHECK_STATUS(datamunge_algorithms_almeida_pineda_gradient(&net, in, 1, t, 0, &o, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "almeida_pineda_gradient: one target per output unit is needed");
  datamunge_algorithms_AlmeidaPinedaNetwork_free(&net);
  datamunge_algorithms_AlmeidaPinedaNetwork bad;
  CHECK_STATUS(datamunge_algorithms_almeida_pineda_network(2, 2, outs, 0, 0.3, 0, &bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "almeida_pineda_network: need at least one free unit");
  const size_t bad_out[] = {0};
  CHECK_STATUS(datamunge_algorithms_almeida_pineda_network(3, 1, bad_out, 1, 0.3, 0, &bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "almeida_pineda_network: output units must be free units");

  /* Training on XOR-free toy data lowers the error. */
  const double i0[] = {1.0}, i1[] = {-1.0}, t0[] = {0.5}, t1[] = {-0.5};
  const double* inputs[] = {i0, i1};
  const double* targets[] = {t0, t1};
  const size_t sizes[] = {1, 1};
  datamunge_algorithms_AlmeidaPinedaResult r;
  CHECK_OK(datamunge_algorithms_almeida_pineda_train(inputs, sizes, 2, targets, sizes, 2, 3, 1, outs, 1, 200, 0.2, 1,
                                                     50, 0.5, &r));
  CHECK(r.epochs == 200);
  CHECK(r.error_history[199] < r.error_history[0]);
  CHECK(r.error_history[199] < 1e-2);
  datamunge_algorithms_AlmeidaPinedaResult_free(&r);
  CHECK(r.error_history == NULL && r.net.W == NULL);
  return check_finish();
}
