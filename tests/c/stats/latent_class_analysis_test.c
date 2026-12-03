/* C tests for datamunge/stats/latent_class_analysis.h. */
#include <datamunge/stats/latent_class_analysis.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Two well-separated classes of 30 rows over three binary items (one missing value). */
  int32_t r[60 * 3];
  for (int i = 0; i < 60; ++i)
    for (int j = 0; j < 3; ++j) r[i * 3 + j] = i < 30 ? ((i + j) % 10 == 0) : ((i + j) % 10 != 0);
  r[5] = -1;
  const size_t levels[] = {2, 2, 2};
  datamunge_stats_LatentClassOptions o = {2, 8, 1000, 1e-10, 1};
  datamunge_stats_LatentClassFit f;
  CHECK_OK(datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32_of(r, 60, 3), levels, 3, &o, &f));
  CHECK(f.classes == 2 && f.categories == 6 && f.rows == 60);
  CHECK_NEAR(f.class_probabilities[0] + f.class_probabilities[1], 1.0, 1e-12);
  CHECK(f.class_probabilities[0] >= f.class_probabilities[1]);
  CHECK(f.log_likelihood < 0 && isfinite(f.log_likelihood));
  /* Item probabilities sum to one per class and item. */
  for (int j = 0; j < 3; ++j)
    for (int k = 0; k < 2; ++k)
      CHECK_NEAR(f.item_probabilities[2 * 2 * j + 2 * k] + f.item_probabilities[2 * 2 * j + 2 * k + 1], 1.0, 1e-12);
  /* Posterior rows sum to one and separate the groups. */
  for (int i = 0; i < 60; ++i) CHECK_NEAR(f.posterior[2 * i] + f.posterior[2 * i + 1], 1.0, 1e-12);
  CHECK((f.posterior[0] > .5) != (f.posterior[2 * 59] > .5));
  datamunge_stats_LatentClassFit_clear(&f);
  CHECK(f.posterior == NULL);
  /* One class: the observed proportions. */
  o.classes = 1;
  CHECK_OK(datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32_of(r, 60, 3), levels, 3, &o, &f));
  CHECK(f.class_probabilities[0] == 1.0);
  datamunge_stats_LatentClassFit_clear(&f);
  /* Errors. */
  CHECK_STATUS(datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32_of(r, 60, 3), levels, 2, &o, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "latent class analysis: invalid dimensions or EM controls");
  const size_t one[] = {2, 1, 2};
  CHECK_STATUS(datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32_of(r, 60, 3), one, 3, &o, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "latent class analysis: invalid number of response levels");
  r[7] = 2;
  CHECK_STATUS(datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32_of(r, 60, 3), levels, 3, &o, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "latent class analysis: response is outside its declared levels");
  int32_t m[4] = {0, -1, 1, -1};
  CHECK_STATUS(datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32_of(m, 2, 2), levels, 2, &o, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "latent class analysis: every item requires observed responses");
  int32_t two[4] = {0, 1, 1, 0};
  o.classes = 3;
  CHECK_STATUS(datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32_of(two, 2, 2), levels, 2, &o, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "latent class analysis: classes exceed informative rows");
  return check_finish();
}
