/** @file alpha_beta_filter.c
 *  @brief Constant-gain alpha-beta and alpha-beta-gamma trackers. */
#include <datamunge/filter/alpha_beta_filter.h>

datamunge_status datamunge_filter_AlphaBetaFilter_init(datamunge_filter_AlphaBetaFilter* self, double alpha,
                                                       double beta, double dt, double x0, double v0) {
  self->alpha = alpha;
  self->beta = beta;
  self->dt = dt;
  self->x = x0;
  self->v = v0;
  if (alpha <= 0.0 || alpha >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlphaBetaFilter: alpha must be in (0, 1)");
  if (beta <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlphaBetaFilter: beta must be positive");
  if (dt <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlphaBetaFilter: dt must be positive");
  return DATAMUNGE_OK;
}

void datamunge_filter_AlphaBetaFilter_update(datamunge_filter_AlphaBetaFilter* self, double z) {
  const double x_pred = self->x + self->v * self->dt;
  const double residual = z - x_pred;
  self->x = x_pred + self->alpha * residual;
  self->v = self->v + (self->beta / self->dt) * residual;
}

void datamunge_filter_AlphaBetaFilter_filter(datamunge_filter_AlphaBetaFilter* self, const double* measurements,
                                             size_t n, datamunge_filter_AlphaBetaState* out) {
  for (size_t i = 0; i < n; ++i) {
    datamunge_filter_AlphaBetaFilter_update(self, measurements[i]);
    out[i].position = self->x;
    out[i].velocity = self->v;
  }
}

datamunge_status datamunge_filter_AlphaBetaGammaFilter_init(datamunge_filter_AlphaBetaGammaFilter* self,
                                                            double alpha, double beta, double gamma, double dt,
                                                            double x0, double v0, double a0) {
  self->alpha = alpha;
  self->beta = beta;
  self->gamma = gamma;
  self->dt = dt;
  self->x = x0;
  self->v = v0;
  self->a = a0;
  if (alpha <= 0.0 || alpha >= 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlphaBetaGammaFilter: alpha must be in (0, 1)");
  if (beta <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlphaBetaGammaFilter: beta must be positive");
  if (gamma <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlphaBetaGammaFilter: gamma must be positive");
  if (dt <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlphaBetaGammaFilter: dt must be positive");
  return DATAMUNGE_OK;
}

void datamunge_filter_AlphaBetaGammaFilter_update(datamunge_filter_AlphaBetaGammaFilter* self, double z) {
  const double dt = self->dt;
  const double x_pred = self->x + self->v * dt + 0.5 * self->a * dt * dt;
  const double v_pred = self->v + self->a * dt;
  const double residual = z - x_pred;
  self->x = x_pred + self->alpha * residual;
  self->v = v_pred + (self->beta / dt) * residual;
  self->a = self->a + (2.0 * self->gamma / (dt * dt)) * residual;
}

void datamunge_filter_AlphaBetaGammaFilter_filter(datamunge_filter_AlphaBetaGammaFilter* self,
                                                  const double* measurements, size_t n,
                                                  datamunge_filter_AlphaBetaGammaState* out) {
  for (size_t i = 0; i < n; ++i) {
    datamunge_filter_AlphaBetaGammaFilter_update(self, measurements[i]);
    out[i].position = self->x;
    out[i].velocity = self->v;
    out[i].acceleration = self->a;
  }
}
