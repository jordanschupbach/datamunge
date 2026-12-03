/** @file dual_averaging.c
 *  @brief Nesterov dual-averaging step-size adaptation. */
#include <datamunge/bayes/detail/dual_averaging.h>
#include <math.h>

static const double gamma_ = 0.05;
static const double t0_ = 10.0;
static const double kappa_ = 0.75;

void datamunge_bayes_DualAveraging_init(datamunge_bayes_DualAveraging* self, double initial_step_size,
                                        double target_accept_rate) {
  self->mu = log(10.0 * initial_step_size);
  self->target_accept_rate = target_accept_rate;
  self->step_size = initial_step_size;
  self->h_bar = 0.0;
  self->log_step_size_bar = 0.0;
  self->count = 0;
}

void datamunge_bayes_DualAveraging_update(datamunge_bayes_DualAveraging* self, double accept_prob) {
  ++self->count;
  const double m = (double)self->count;
  self->h_bar = (1.0 - 1.0 / (m + t0_)) * self->h_bar + (1.0 / (m + t0_)) * (self->target_accept_rate - accept_prob);
  const double log_eps = self->mu - sqrt(m) / gamma_ * self->h_bar;
  const double eta_m = pow(m, -kappa_);
  self->log_step_size_bar = eta_m * log_eps + (1.0 - eta_m) * self->log_step_size_bar;
  self->step_size = exp(log_eps);
}

double datamunge_bayes_DualAveraging_finalized_step_size(const datamunge_bayes_DualAveraging* self) {
  return exp(self->log_step_size_bar);
}
