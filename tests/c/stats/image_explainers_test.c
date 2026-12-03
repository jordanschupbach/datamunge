/** @file image_explainers_test.c
 *  @brief The C superpixel LIME and SHAP explainers on an additive score, plus error codes. */
#include <datamunge/stats/image_explainers.h>
#include <math.h>

#include "../check.h"

/** @brief Score = sum of pixels weighted 1 in the left half and 3 in the right half. */
static datamunge_status additive(void* ctx, datamunge_cmat_f64 img, double* out) {
  int* calls = (int*)ctx;
  ++*calls;
  double s = 0;
  for (size_t i = 0; i < img.rows; ++i)
    for (size_t j = 0; j < img.cols; ++j) s += (j < img.cols / 2 ? 1.0 : 3.0) * img.data[i * img.cols + j];
  *out = s;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* ctx, datamunge_cmat_f64 img, double* out) {
  (void)ctx;
  (void)img;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "predict failed");
}

int main(void) {
  double pix[16];
  for (int i = 0; i < 16; ++i) pix[i] = 1.0;
  datamunge_cmat_f64 img = {pix, 4, 4, 4, 1};
  datamunge_stats_ImageExplanationOptions o = datamunge_stats_image_explanation_defaults();
  CHECK(o.patch_rows == 4 && o.n_samples == 800 && o.lime_l2 == 1e-3);
  o.patch_rows = 1;
  o.patch_cols = 2;
  int calls = 0;
  double phi[2], base = 0, full = 0;
  CHECK_OK(datamunge_stats_shap_image_explain(img, additive, &calls, &o, phi, &base, &full));
  CHECK(calls == 4);
  CHECK(base == 0 && full == 32);
  CHECK_NEAR(phi[0], 8, 1e-12); /* additive game: Shapley value = own contribution */
  CHECK_NEAR(phi[1], 24, 1e-12);

  double w[2], b0 = 0, r2 = 0;
  o.n_samples = 200;
  CHECK_OK(datamunge_stats_lime_image_explain(img, additive, &calls, &o, w, &b0, &r2));
  CHECK_NEAR(w[0], 8, 0.05); /* exact linear model, tiny ridge shrinkage */
  CHECK_NEAR(w[1], 24, 0.05);
  CHECK_NEAR(r2, 1, 1e-5);

  double px[16];
  datamunge_stats_image_expand_to_pixels(phi, 1, 2, 4, 4, px);
  CHECK(px[0] == phi[0] && px[1] == phi[0] && px[2] == phi[1] && px[15] == phi[1]);

  o.n_samples = 2;
  CHECK_STATUS(datamunge_stats_lime_image_explain(img, additive, &calls, &o, w, &b0, &r2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LimeImageExplainer: n_samples must exceed the number of superpixels");
  o.patch_cols = 0;
  CHECK_STATUS(datamunge_stats_shap_image_explain(img, additive, &calls, &o, phi, &base, &full),
               DATAMUNGE_INVALID_ARGUMENT);
  o.patch_rows = 3;
  o.patch_cols = 7;
  CHECK_STATUS(datamunge_stats_shap_image_explain(img, additive, &calls, &o, phi, &base, &full),
               DATAMUNGE_INVALID_ARGUMENT);
  o.patch_rows = o.patch_cols = 1;
  CHECK_STATUS(datamunge_stats_shap_image_explain(img, failing, NULL, &o, phi, &base, &full), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "predict failed");
  return check_finish();
}
