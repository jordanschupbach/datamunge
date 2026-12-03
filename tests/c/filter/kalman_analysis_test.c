/* Tests for filter/kalman_analysis.h. */
#include <datamunge/filter/kalman_analysis.h>

#include "../check.h"

#include <math.h>
#include <stddef.h>

#define N DATAMUNGE_FILTER_KALMAN_DEMO_STEPS
#define A DATAMUNGE_FILTER_KALMAN_DEMO_ACCELERATION_STEPS

int main(void) {
  datamunge_filter_KalmanScalarStage s;
  double lz[N], lt[N], nz[N], nt[N], az[A], at[A];
  const double* lrows[N];
  const double* nrows[N];
  size_t sizes[N], i;
  datamunge_filter_KalmanStudyDataView v;
  datamunge_filter_KalmanStudyOptions o = datamunge_filter_KalmanStudyOptions_default();
  datamunge_filter_KalmanFamilyStudy study;
  datamunge_filter_KalmanTrajectory ukf;
  long double value = 0;

  /* Closed-form scalar step. */
  CHECK_OK(datamunge_filter_kalman_tiny_step(&s));
  CHECK(s.prior_x == 0 && s.prior_P == 4 && s.predicted_x == 0 && s.predicted_P == 5);
  CHECK(s.filtered_x == 1.25 && s.filtered_P == 1.875);

  /* Demo data: truths are exact; the noise is reproducible. */
  CHECK_OK(datamunge_filter_kalman_demo_data(lz, lt, nz, nt, az, at));
  CHECK(lt[0] == 2 && lt[N - 1] == 100 && nt[N - 1] == 100);
  CHECK(at[0] == 0.25 && at[1] == 1 && az[A - 1] == at[A - 1]);
  CHECK(fabs(lz[0] - lt[0]) < 10 && fabs(nz[0] - (4 + sin(2.0))) < 3);
  {
    double lz2[N], lt2[N], nz2[N], nt2[N], az2[A], at2[A];
    CHECK_OK(datamunge_filter_kalman_demo_data(lz2, lt2, nz2, nt2, az2, at2));
    CHECK(lz2[17] == lz[17] && nz2[33] == nz[33]);
  }

  for (i = 0; i < N; ++i) {
    lrows[i] = &lz[i];
    nrows[i] = &nz[i];
    sizes[i] = 1;
  }
  v.linear_measurements = lrows;
  v.linear_measurement_sizes = sizes;
  v.linear_measurement_count = N;
  v.linear_truth = lt;
  v.linear_truth_count = N;
  v.nonlinear_measurements = nrows;
  v.nonlinear_measurement_sizes = sizes;
  v.nonlinear_measurement_count = N;
  v.nonlinear_truth = nt;
  v.nonlinear_truth_count = N;
  v.acceleration_measurements = az;
  v.acceleration_measurement_count = A;
  v.acceleration_truth = at;
  v.acceleration_truth_count = A;

  /* The whole family with small populations. */
  o.ensemble_size = 30;
  o.particle_count = 40;
  CHECK_OK(datamunge_filter_kalman_family_study(&v, &o, &study));
  CHECK(study.filtered.count == N && study.smoothed.count == N && study.ekf.count == N && study.ukf.count == N);
  CHECK(study.information.count == N && study.ensemble.count == N && study.particle.count == N);
  CHECK(study.alpha_beta_count == N && study.alpha_beta_gamma_count == A);
  CHECK(study.filtered.x[2 * (N - 1)] == study.smoothed.x[2 * (N - 1)]);
  for (i = 0; i < 2 * N; ++i) CHECK_NEAR(study.filtered.x[i], study.information.x[i], 1e-9);
  {
    const double* rows[2] = {study.ukf.x, study.ukf.x}; /* position of the first two posteriors */
    size_t one[2] = {2, 2};
    double column[2];
    CHECK_OK(datamunge_filter_kalman_state_column(rows, one, 2, 1, column));
    CHECK(column[0] == study.ukf.x[1]);
    CHECK_OK(datamunge_filter_kalman_position_mse(rows, one, 2, nt, 2, &value));
    CHECK(isfinite((double)value));
  }
  datamunge_filter_KalmanFamilyStudy_free(&study);
  CHECK(study.filtered.x == NULL);

  CHECK_OK(datamunge_filter_kalman_demo_ukf(&v, 1e-3, 0, &ukf));
  CHECK(ukf.count == N && ukf.n == 2);
  datamunge_filter_KalmanTrajectory_free(&ukf);

  /* Admission and validation. */
  o.max_input_steps = 139;
  CHECK_STATUS(datamunge_filter_kalman_family_study(&v, &o, &study), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "study complete admission");
  o = datamunge_filter_KalmanStudyOptions_default();
  o.ensemble_size = 1;
  CHECK_STATUS(datamunge_filter_kalman_family_study(&v, &o, &study), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "study populations");
  CHECK_STATUS(datamunge_filter_kalman_demo_ukf(&v, 0, 0, &ukf), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "study representable sigma scale");
  CHECK_STATUS(datamunge_filter_kalman_demo_ukf(&v, 1e-3, 10, &ukf), DATAMUNGE_LENGTH_ERROR);
  sizes[3] = 2;
  CHECK_STATUS(datamunge_filter_kalman_demo_ukf(&v, 1e-3, 0, &ukf), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "study finite scalar sequence");
  sizes[3] = 1;

  /* Diagnostics. */
  {
    const double r0[] = {2, 0}, r1[] = {0, 1}, bad[] = {NAN, 0};
    const double* m[2] = {r0, r1};
    const double* mb[2] = {bad, r1};
    size_t two[2] = {2, 2}, ragged[2] = {2, 1};
    const double x = 2, t = 1;
    const double* xs[1] = {&x};
    size_t one[1] = {1};
    CHECK_OK(datamunge_filter_kalman_min_eigenvalue2(m, two, 2, &value));
    CHECK(value == 1);
    CHECK_STATUS(datamunge_filter_kalman_min_eigenvalue2(m, ragged, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "study two-state covariance shape");
    CHECK_STATUS(datamunge_filter_kalman_min_eigenvalue2(mb, two, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_OK(datamunge_filter_kalman_position_mse(xs, one, 1, &t, 1, &value));
    CHECK(value == 1);
    CHECK_STATUS(datamunge_filter_kalman_position_mse(xs, one, 0, &t, 0, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "study MSE shape");
    {
      double out = 0;
      CHECK_STATUS(datamunge_filter_kalman_state_column(xs, one, 1, 1, &out), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "study state coordinate");
    }
  }
  return check_finish();
}
