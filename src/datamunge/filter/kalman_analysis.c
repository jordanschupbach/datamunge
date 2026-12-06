/** @file kalman_analysis.c
 *  @brief The Kalman-family study through the native C filters (see kalman_analysis.h). The demo noise
 *         is MT19937 (32-bit, seed 42) with datamunge_random_normal_scaled() (replaces
 *         std::normal_distribution). */
#include <datamunge/filter/kalman_analysis.h>

#include <datamunge/base/alloc.h>
#include <datamunge/filter/alpha_beta_filter.h>
#include <datamunge/filter/ensemble_kalman_filter.h>
#include <datamunge/filter/extended_kalman_filter.h>
#include <datamunge/filter/information_filter.h>
#include <datamunge/filter/kalman_filter.h>
#include <datamunge/filter/particle_filter.h>
#include <datamunge/filter/unscented_kalman_filter.h>
#include <datamunge/filter/vector_function.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/* The fixed study model. */
static const double k_F[] = {1, 1, 0, 1};
static const double k_H[] = {1, 0};
static const double k_Q[] = {.01, 0, 0, .01};
static const double k_R[] = {4};
static const double k_Rn[] = {.25};
static const double k_P0[] = {100, 0, 0, 100};
static const double k_x0[] = {0, 0};

void datamunge_filter_KalmanTrajectory_free(datamunge_filter_KalmanTrajectory* t) {
  if (!t) return;
  datamunge_free(t->x);
  datamunge_free(t->P);
  memset(t, 0, sizeof *t);
}

void datamunge_filter_KalmanFamilyStudy_free(datamunge_filter_KalmanFamilyStudy* s) {
  if (!s) return;
  datamunge_filter_KalmanTrajectory_free(&s->filtered);
  datamunge_filter_KalmanTrajectory_free(&s->smoothed);
  datamunge_filter_KalmanTrajectory_free(&s->ekf);
  datamunge_filter_KalmanTrajectory_free(&s->ukf);
  datamunge_filter_KalmanTrajectory_free(&s->information);
  datamunge_filter_KalmanTrajectory_free(&s->ensemble);
  datamunge_filter_KalmanTrajectory_free(&s->particle);
  datamunge_free(s->alpha_beta);
  datamunge_free(s->alpha_beta_gamma);
  memset(s, 0, sizeof *s);
}

datamunge_filter_KalmanStudyOptions datamunge_filter_KalmanStudyOptions_default(void) {
  datamunge_filter_KalmanStudyOptions o;
  o.ensemble_size = 300;
  o.particle_count = 300;
  o.ukf_alpha = 1e-3;
  o.max_input_steps = 10000;
  o.max_population = 100000;
  return o;
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "kalman_analysis: out of memory");
}

/** @brief Allocates an n-state trajectory of @p count posteriors. */
static datamunge_status trajectory_alloc(size_t count, size_t n, datamunge_filter_KalmanTrajectory* t) {
  memset(t, 0, sizeof *t);
  if (count > SIZE_MAX / sizeof(double) / (n * n)) return no_memory();
  t->x = (double*)datamunge_alloc(count * n * sizeof(double));
  t->P = (double*)datamunge_alloc(count * n * n * sizeof(double));
  if (!t->x || !t->P) {
    datamunge_filter_KalmanTrajectory_free(t);
    return no_memory();
  }
  t->count = count;
  t->n = n;
  return DATAMUNGE_OK;
}

/** @brief The study transition [[1, 1], [0, 1]] x, summed from zero in row/column order. */
static datamunge_status linear_function(void* self, const double* x, size_t n, double** out, size_t* out_size) {
  double* y;
  size_t i, j;
  (void)self;
  if (n != 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study callback shape");
  y = (double*)datamunge_alloc(2 * sizeof(double));
  if (!y) return no_memory();
  for (i = 0; i < 2; ++i) {
    y[i] = 0;
    for (j = 0; j < 2; ++j) y[i] += k_F[i * 2 + j] * x[j];
  }
  *out = y;
  *out_size = 2;
  return DATAMUNGE_OK;
}

/** @brief The monotonic sensor 2 x0 + sin(x0). */
static datamunge_status monotonic_sensor(void* self, const double* x, size_t n, double** out, size_t* out_size) {
  double* y;
  (void)self;
  if (n != 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study sensor shape");
  y = (double*)datamunge_alloc(sizeof(double));
  if (!y) return no_memory();
  y[0] = 2 * x[0] + sin(x[0]);
  *out = y;
  *out_size = 1;
  return DATAMUNGE_OK;
}

/** @brief Validates a nonempty matched finite scalar observation/truth sequence. */
static datamunge_status validate(const double* const* z, const size_t* sizes, size_t count, const double* truth,
                                 size_t truth_count) {
  size_t i;
  if (count == 0 || count != truth_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study sequence shape");
  for (i = 0; i < count; ++i)
    if (sizes[i] != 1 || !isfinite(z[i][0]) || !isfinite(truth[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study finite scalar sequence");
  return DATAMUNGE_OK;
}

/** @brief Validates the two-state sigma scale 2 + lambda. */
static datamunge_status sigma(double alpha) {
  const double lambda = alpha * alpha * 2 - 2, scale = 2 + lambda;
  if (!isfinite(alpha) || alpha <= 0 || !isfinite(scale) || scale <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study representable sigma scale");
  return DATAMUNGE_OK;
}

/** @brief Rejects any nonfinite state or covariance coordinate (states first, per posterior). */
static datamunge_status check_finite(const datamunge_filter_KalmanTrajectory* t) {
  size_t k, i;
  for (k = 0; k < t->count; ++k) {
    for (i = 0; i < t->n; ++i)
      if (!isfinite(t->x[k * t->n + i])) return datamunge_error(DATAMUNGE_OVERFLOW, "study nonfinite state");
    for (i = 0; i < t->n * t->n; ++i)
      if (!isfinite(t->P[k * t->n * t->n + i]))
        return datamunge_error(DATAMUNGE_OVERFLOW, "study nonfinite covariance");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_kalman_tiny_step(datamunge_filter_KalmanScalarStage* out) {
  const double one = 1, r = 3, z = 2;
  datamunge_filter_KalmanModel m;
  double x = 0, P = 4;
  m.F = &one;
  m.H = &one;
  m.Q = &one;
  m.R = &r;
  m.n = 1;
  m.m = 1;
  out->prior_x = x;
  out->prior_P = P;
  DATAMUNGE_TRY(datamunge_filter_kalman_predict(&m, &x, &P));
  out->predicted_x = x;
  out->predicted_P = P;
  DATAMUNGE_TRY(datamunge_filter_kalman_update(&m, &z, 1, &x, &P));
  out->filtered_x = x;
  out->filtered_P = P;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_kalman_demo_data(double* linear_measurements, double* linear_truth,
                                                   double* nonlinear_measurements, double* nonlinear_truth,
                                                   double* acceleration_measurements, double* acceleration_truth) {
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_Source rng;
  double position = 0, velocity = 0, noise = 0;
  int i;
  datamunge_random_MersenneTwister32_seed(&engine, 42);
  rng = datamunge_random_MersenneTwister32_source(&engine);
  for (i = 0; i < DATAMUNGE_FILTER_KALMAN_DEMO_STEPS; ++i) {
    position += 2;
    linear_truth[i] = position;
    DATAMUNGE_TRY(datamunge_random_normal_scaled(&rng, 0, 2, &noise));
    linear_measurements[i] = position + noise;
  }
  position = 0;
  for (i = 0; i < DATAMUNGE_FILTER_KALMAN_DEMO_STEPS; ++i) {
    position += 2;
    nonlinear_truth[i] = position;
    DATAMUNGE_TRY(datamunge_random_normal_scaled(&rng, 0, .5, &noise));
    nonlinear_measurements[i] = 2 * position + sin(position) + noise;
  }
  position = 0;
  for (i = 0; i < DATAMUNGE_FILTER_KALMAN_DEMO_ACCELERATION_STEPS; ++i) {
    position += velocity + .5 * .5;
    velocity += .5;
    acceleration_truth[i] = position;
    acceleration_measurements[i] = position;
  }
  return DATAMUNGE_OK;
}

/** @brief The study's transition and sensor callbacks. */
static void study_functions(datamunge_filter_VectorFunction* f, datamunge_filter_VectorFunction* h) {
  f->evaluate = linear_function;
  f->self = NULL;
  h->evaluate = monotonic_sensor;
  h->self = NULL;
}

/** @brief UKF predict/update over the nonlinear measurements, recording each posterior. */
static datamunge_status run_ukf(const datamunge_filter_KalmanStudyDataView* d, double alpha,
                                datamunge_filter_KalmanTrajectory* out) {
  datamunge_filter_VectorFunction f, h;
  datamunge_filter_UnscentedKalmanFilter ukf;
  datamunge_status st;
  size_t k;
  study_functions(&f, &h);
  memset(&ukf, 0, sizeof ukf);
  DATAMUNGE_TRY(trajectory_alloc(d->nonlinear_measurement_count, 2, out));
  st = datamunge_filter_UnscentedKalmanFilter_init(f, h, k_Q, 2, 2, k_Rn, 1, 1, k_x0, 2, k_P0, 2, 2, alpha, 2.0, 0.0,
                                                   &ukf);
  for (k = 0; st == DATAMUNGE_OK && k < out->count; ++k) {
    st = datamunge_filter_UnscentedKalmanFilter_predict(&ukf);
    if (st == DATAMUNGE_OK)
      st = datamunge_filter_UnscentedKalmanFilter_update(&ukf, d->nonlinear_measurements[k],
                                                         d->nonlinear_measurement_sizes[k]);
    if (st == DATAMUNGE_OK) {
      memcpy(out->x + 2 * k, ukf.x, 2 * sizeof(double));
      memcpy(out->P + 4 * k, ukf.P, 4 * sizeof(double));
    }
  }
  datamunge_filter_UnscentedKalmanFilter_free(&ukf);
  if (st == DATAMUNGE_OK) st = check_finite(out);
  if (st != DATAMUNGE_OK) datamunge_filter_KalmanTrajectory_free(out);
  return st;
}

datamunge_status datamunge_filter_kalman_demo_ukf(const datamunge_filter_KalmanStudyDataView* d, double alpha,
                                                  size_t max_steps, datamunge_filter_KalmanTrajectory* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(d->nonlinear_measurements, d->nonlinear_measurement_sizes, d->nonlinear_measurement_count,
                         d->nonlinear_truth, d->nonlinear_truth_count));
  DATAMUNGE_TRY(sigma(alpha));
  if (max_steps && d->nonlinear_measurement_count > max_steps)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "study complete UKF steps");
  return run_ukf(d, alpha, out);
}

/** @brief EKF predict/update over the nonlinear measurements. */
static datamunge_status run_ekf(const datamunge_filter_KalmanStudyDataView* d, datamunge_filter_KalmanTrajectory* out) {
  datamunge_filter_VectorFunction f, h;
  datamunge_filter_ExtendedKalmanFilter ekf;
  datamunge_status st;
  size_t k;
  study_functions(&f, &h);
  memset(&ekf, 0, sizeof ekf);
  DATAMUNGE_TRY(trajectory_alloc(d->nonlinear_measurement_count, 2, out));
  st = datamunge_filter_ExtendedKalmanFilter_init(f, h, k_Q, 2, 2, k_Rn, 1, 1, k_x0, 2, k_P0, 2, 2, 1e-5, &ekf);
  for (k = 0; st == DATAMUNGE_OK && k < out->count; ++k) {
    st = datamunge_filter_ExtendedKalmanFilter_predict(&ekf);
    if (st == DATAMUNGE_OK)
      st = datamunge_filter_ExtendedKalmanFilter_update(&ekf, d->nonlinear_measurements[k],
                                                        d->nonlinear_measurement_sizes[k]);
    if (st == DATAMUNGE_OK) {
      memcpy(out->x + 2 * k, ekf.x, 2 * sizeof(double));
      memcpy(out->P + 4 * k, ekf.P, 4 * sizeof(double));
    }
  }
  datamunge_filter_ExtendedKalmanFilter_free(&ekf);
  return st;
}

/** @brief Information-filter predict/update over the linear measurements. */
static datamunge_status run_information(const datamunge_filter_KalmanStudyDataView* d,
                                        datamunge_filter_KalmanTrajectory* out) {
  datamunge_filter_InformationFilter info;
  datamunge_status st;
  size_t k;
  memset(&info, 0, sizeof info);
  DATAMUNGE_TRY(trajectory_alloc(d->linear_measurement_count, 2, out));
  st = datamunge_filter_InformationFilter_init(k_F, 2, 2, k_H, 1, 2, k_Q, 2, 2, k_R, 1, 1, k_x0, 2, k_P0, 2, 2, &info);
  for (k = 0; st == DATAMUNGE_OK && k < out->count; ++k) {
    st = datamunge_filter_InformationFilter_predict(&info);
    if (st == DATAMUNGE_OK)
      st = datamunge_filter_InformationFilter_update(&info, d->linear_measurements[k], d->linear_measurement_sizes[k]);
    if (st == DATAMUNGE_OK) st = datamunge_filter_InformationFilter_state(&info, out->x + 2 * k);
    if (st == DATAMUNGE_OK) st = datamunge_filter_InformationFilter_covariance(&info, out->P + 4 * k);
  }
  datamunge_filter_InformationFilter_free(&info);
  return st;
}

/** @brief EnKF predict/update over the nonlinear measurements (seed 7). */
static datamunge_status run_ensemble(const datamunge_filter_KalmanStudyDataView* d, int members,
                                     datamunge_filter_KalmanTrajectory* out) {
  datamunge_filter_VectorFunction f, h;
  datamunge_filter_EnsembleKalmanFilter enkf;
  datamunge_status st;
  size_t k;
  study_functions(&f, &h);
  memset(&enkf, 0, sizeof enkf);
  DATAMUNGE_TRY(trajectory_alloc(d->nonlinear_measurement_count, 2, out));
  st = datamunge_filter_EnsembleKalmanFilter_init(f, h, k_Q, 2, 2, k_Rn, 1, 1, k_x0, 2, k_P0, 2, 2, members, 7, &enkf);
  for (k = 0; st == DATAMUNGE_OK && k < out->count; ++k) {
    st = datamunge_filter_EnsembleKalmanFilter_predict(&enkf);
    if (st == DATAMUNGE_OK)
      st = datamunge_filter_EnsembleKalmanFilter_update(&enkf, d->nonlinear_measurements[k],
                                                        d->nonlinear_measurement_sizes[k]);
    if (st == DATAMUNGE_OK) st = datamunge_filter_EnsembleKalmanFilter_state(&enkf, out->x + 2 * k);
    if (st == DATAMUNGE_OK) st = datamunge_filter_EnsembleKalmanFilter_covariance(&enkf, out->P + 4 * k);
  }
  datamunge_filter_EnsembleKalmanFilter_free(&enkf);
  return st;
}

/** @brief PF predict/update over the nonlinear measurements (seed 7). */
static datamunge_status run_particle(const datamunge_filter_KalmanStudyDataView* d, int particles,
                                     datamunge_filter_KalmanTrajectory* out) {
  datamunge_filter_VectorFunction f, h;
  datamunge_filter_ParticleFilter pf;
  datamunge_status st;
  size_t k;
  study_functions(&f, &h);
  memset(&pf, 0, sizeof pf);
  DATAMUNGE_TRY(trajectory_alloc(d->nonlinear_measurement_count, 2, out));
  st = datamunge_filter_ParticleFilter_init(f, h, k_Q, 2, 2, k_Rn, 1, 1, k_x0, 2, k_P0, 2, 2, particles, 7, &pf);
  for (k = 0; st == DATAMUNGE_OK && k < out->count; ++k) {
    st = datamunge_filter_ParticleFilter_predict(&pf);
    if (st == DATAMUNGE_OK)
      st = datamunge_filter_ParticleFilter_update(&pf, d->nonlinear_measurements[k], d->nonlinear_measurement_sizes[k]);
    if (st == DATAMUNGE_OK) st = datamunge_filter_ParticleFilter_state(&pf, out->x + 2 * k);
    if (st == DATAMUNGE_OK) st = datamunge_filter_ParticleFilter_covariance(&pf, out->P + 4 * k);
  }
  datamunge_filter_ParticleFilter_free(&pf);
  return st;
}

/** @brief The linear KF + RTS run. */
static datamunge_status run_linear(const datamunge_filter_KalmanStudyDataView* d, datamunge_filter_KalmanFamilyStudy* s) {
  datamunge_filter_KalmanModel m;
  double x[2], P[4];
  m.F = k_F;
  m.H = k_H;
  m.Q = k_Q;
  m.R = k_R;
  m.n = 2;
  m.m = 1;
  memcpy(x, k_x0, sizeof x);
  memcpy(P, k_P0, sizeof P);
  DATAMUNGE_TRY(trajectory_alloc(d->linear_measurement_count, 2, &s->filtered));
  DATAMUNGE_TRY(trajectory_alloc(d->linear_measurement_count, 2, &s->smoothed));
  return datamunge_filter_kalman_smooth(&m, d->linear_measurements, d->linear_measurement_sizes,
                                        d->linear_measurement_count, x, P, s->filtered.x, s->filtered.P, s->smoothed.x,
                                        s->smoothed.P);
}

/** @brief Runs every filter, in the C++ order, and checks the outputs. */
static datamunge_status run_family(const datamunge_filter_KalmanStudyDataView* d,
                                   const datamunge_filter_KalmanStudyOptions* o, datamunge_filter_KalmanFamilyStudy* s) {
  datamunge_filter_AlphaBetaFilter ab;
  datamunge_filter_AlphaBetaGammaFilter abg;
  double* measurements;
  size_t i;
  DATAMUNGE_TRY(run_linear(d, s));
  DATAMUNGE_TRY(run_ekf(d, &s->ekf));
  DATAMUNGE_TRY(datamunge_filter_kalman_demo_ukf(d, o->ukf_alpha, o->max_input_steps, &s->ukf));
  DATAMUNGE_TRY(run_information(d, &s->information));
  DATAMUNGE_TRY(run_ensemble(d, o->ensemble_size, &s->ensemble));
  DATAMUNGE_TRY(run_particle(d, o->particle_count, &s->particle));
  s->alpha_beta = (datamunge_filter_AlphaBetaState*)datamunge_alloc(d->linear_measurement_count *
                                                                    sizeof(datamunge_filter_AlphaBetaState));
  s->alpha_beta_gamma = (datamunge_filter_AlphaBetaGammaState*)datamunge_alloc(
      d->acceleration_measurement_count * sizeof(datamunge_filter_AlphaBetaGammaState));
  measurements = (double*)datamunge_alloc(d->linear_measurement_count * sizeof(double));
  if (!s->alpha_beta || !s->alpha_beta_gamma || !measurements) {
    datamunge_free(measurements);
    return no_memory();
  }
  s->alpha_beta_count = d->linear_measurement_count;
  s->alpha_beta_gamma_count = d->acceleration_measurement_count;
  for (i = 0; i < d->linear_measurement_count; ++i) measurements[i] = d->linear_measurements[i][0];
  DATAMUNGE_TRY(datamunge_filter_AlphaBetaFilter_init(&ab, .5, .3, 1, 0.0, 0.0));
  datamunge_filter_AlphaBetaFilter_filter(&ab, measurements, s->alpha_beta_count, s->alpha_beta);
  datamunge_free(measurements);
  DATAMUNGE_TRY(datamunge_filter_AlphaBetaGammaFilter_init(&abg, .5, .1, .01, 1, 0.0, 0.0, 0.0));
  datamunge_filter_AlphaBetaGammaFilter_filter(&abg, d->acceleration_measurements, s->alpha_beta_gamma_count,
                                               s->alpha_beta_gamma);
  DATAMUNGE_TRY(check_finite(&s->filtered));
  DATAMUNGE_TRY(check_finite(&s->smoothed));
  DATAMUNGE_TRY(check_finite(&s->ekf));
  DATAMUNGE_TRY(check_finite(&s->ukf));
  DATAMUNGE_TRY(check_finite(&s->information));
  DATAMUNGE_TRY(check_finite(&s->ensemble));
  DATAMUNGE_TRY(check_finite(&s->particle));
  for (i = 0; i < s->alpha_beta_count; ++i)
    if (!isfinite(s->alpha_beta[i].position) || !isfinite(s->alpha_beta[i].velocity))
      return datamunge_error(DATAMUNGE_OVERFLOW, "study alpha-beta output");
  for (i = 0; i < s->alpha_beta_gamma_count; ++i)
    if (!isfinite(s->alpha_beta_gamma[i].position) || !isfinite(s->alpha_beta_gamma[i].velocity) ||
        !isfinite(s->alpha_beta_gamma[i].acceleration))
      return datamunge_error(DATAMUNGE_OVERFLOW, "study alpha-beta-gamma output");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_kalman_family_study(const datamunge_filter_KalmanStudyDataView* d,
                                                      const datamunge_filter_KalmanStudyOptions* o,
                                                      datamunge_filter_KalmanFamilyStudy* out) {
  size_t i, steps, population;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(d->linear_measurements, d->linear_measurement_sizes, d->linear_measurement_count,
                         d->linear_truth, d->linear_truth_count));
  DATAMUNGE_TRY(validate(d->nonlinear_measurements, d->nonlinear_measurement_sizes, d->nonlinear_measurement_count,
                         d->nonlinear_truth, d->nonlinear_truth_count));
  if (d->acceleration_measurement_count == 0 || d->acceleration_measurement_count != d->acceleration_truth_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study acceleration shape");
  for (i = 0; i < d->acceleration_truth_count; ++i)
    if (!isfinite(d->acceleration_measurements[i]) || !isfinite(d->acceleration_truth[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study acceleration finite");
  DATAMUNGE_TRY(sigma(o->ukf_alpha));
  if (o->ensemble_size < 2 || o->particle_count < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study populations");
  if (d->nonlinear_truth_count > SIZE_MAX - d->linear_truth_count ||
      d->acceleration_truth_count > SIZE_MAX - d->linear_truth_count - d->nonlinear_truth_count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "study complete step overflow");
  steps = d->linear_truth_count + d->nonlinear_truth_count + d->acceleration_truth_count;
  population = (size_t)o->ensemble_size + (size_t)o->particle_count;
  if ((o->max_input_steps && steps > o->max_input_steps) || (o->max_population && population > o->max_population))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "study complete admission");
  st = run_family(d, o, out);
  if (st != DATAMUNGE_OK) datamunge_filter_KalmanFamilyStudy_free(out);
  return st;
}

datamunge_status datamunge_filter_kalman_state_column(const double* const* states, const size_t* sizes, size_t count,
                                                      size_t coordinate, double* out) {
  size_t i;
  for (i = 0; i < count; ++i) {
    if (coordinate >= sizes[i] || !isfinite(states[i][coordinate]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study state coordinate");
    out[i] = states[i][coordinate];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_kalman_position_mse(const double* const* states, const size_t* sizes, size_t count,
                                                      const double* truth, size_t truth_count, long double* out) {
  long double sum = 0, mse;
  size_t i;
  if (count == 0 || count != truth_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study MSE shape");
  for (i = 0; i < count; ++i) {
    long double e;
    if (sizes[i] == 0 || !isfinite(states[i][0]) || !isfinite(truth[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study MSE finite");
    e = (long double)states[i][0] - truth[i];
    sum += e * e;
  }
  mse = sum / (long double)count;
  if (!isfinite(mse)) return datamunge_error(DATAMUNGE_OVERFLOW, "study MSE overflow");
  *out = mse;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_kalman_min_eigenvalue2(const double* const* rows, const size_t* row_sizes,
                                                         size_t row_count, long double* out) {
  long double a, b, c, result;
  size_t i, j;
  if (row_count != 2 || row_sizes[0] != 2 || row_sizes[1] != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study two-state covariance shape");
  for (i = 0; i < 2; ++i)
    for (j = 0; j < 2; ++j)
      if (!isfinite(rows[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "study covariance finite");
  a = rows[0][0];
  c = rows[1][1];
  b = ((long double)rows[0][1] + rows[1][0]) / 2;
  result = (a + c - hypotl(a - c, 2 * b)) / 2;
  if (!isfinite(result)) return datamunge_error(DATAMUNGE_OVERFLOW, "study covariance diagnostic");
  *out = result;
  return DATAMUNGE_OK;
}
