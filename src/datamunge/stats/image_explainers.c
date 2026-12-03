/** @file image_explainers.c
 *  @brief Superpixel LIME and exact SHAP behind datamunge/stats/image_explainers.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/image_explainers.h>
#include <math.h>
#include <stdint.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "image explainers: out of memory");
}

datamunge_stats_ImageExplanationOptions datamunge_stats_image_explanation_defaults(void) {
  datamunge_stats_ImageExplanationOptions o = {4, 4, 0.0, 800, 0.25, 1e-3, 0};
  return o;
}

/** @brief Superpixel of pixel (i, j). */
static size_t patch_of(size_t i, size_t j, size_t H, size_t W, size_t R, size_t C) {
  return (i * R / H) * C + j * C / W;
}

/** @brief Writes the image with "off" patches replaced by the baseline into @p out (H x W). */
static void mask_image(datamunge_cmat_f64 img, const unsigned char* on, size_t R, size_t C, double baseline,
                       double* out) {
  const size_t H = img.rows, W = img.cols;
  for (size_t i = 0; i < H; ++i)
    for (size_t j = 0; j < W; ++j)
      out[i * W + j] = on[patch_of(i, j, H, W, R, C)]
                           ? img.data[(ptrdiff_t)i * img.row_stride + (ptrdiff_t)j * img.col_stride]
                           : baseline;
}

/** @brief Calls the predictor on the masked buffer. */
static datamunge_status score(datamunge_stats_ImagePredict predict, void* ctx, const double* buf, size_t H, size_t W,
                              double* out) {
  datamunge_cmat_f64 v = {buf, H, W, (ptrdiff_t)W, 1};
  return predict(ctx, v, out);
}

/** @brief Inverse of a symmetric n x n matrix via its Jacobi eigendecomposition (eigenvalues floored at 1e-10). */
static datamunge_status symmetric_inverse(const double* a, size_t n, double* inv) {
  double* vals = (double*)datamunge_alloc(n * sizeof(double));
  double* vecs = (double*)datamunge_alloc(n * n * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!vals || !vecs) {
    st = no_memory();
    goto done;
  }
  {
    datamunge_cmat_f64 av = {a, n, n, (ptrdiff_t)n, 1};
    datamunge_mat_f64 vv = {vecs, n, n, (ptrdiff_t)n, 1};
    if ((st = datamunge_linalg_jacobi_eigen_f64(av, 1e-12, 100, vals, vv)) != DATAMUNGE_OK) goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (size_t c = 0; c < n; ++c) {
        const double lam = vals[c] < 1e-10 ? 1e-10 : vals[c]; /* std::max(value, floor) */
        s += vecs[i * n + c] * vecs[j * n + c] / lam;
      }
      inv[i * n + j] = s;
    }
done:
  datamunge_free(vals);
  datamunge_free(vecs);
  return st;
}

#define TRYI(expr)                     \
  if ((st = (expr)) != DATAMUNGE_OK) \
  goto done

datamunge_status datamunge_stats_lime_image_explain(datamunge_cmat_f64 image, datamunge_stats_ImagePredict predict,
                                                    void* ctx, const datamunge_stats_ImageExplanationOptions* o,
                                                    double* patch_weights, double* intercept, double* local_r2) {
  const size_t R = o->patch_rows, C = o->patch_cols, P = R * C;
  if (P == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LimeImageExplainer: patch grid must be non-empty");
  if (o->n_samples < P + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LimeImageExplainer: n_samples must exceed the number of superpixels");
  const size_t N = o->n_samples, Q = P + 1, H = image.rows, W = image.cols;
  if (Q > SIZE_MAX / sizeof(double) / N || Q > SIZE_MAX / sizeof(double) / Q ||
      (H && W > SIZE_MAX / sizeof(double) / H))
    return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  double* X = (double*)datamunge_calloc(N * Q, sizeof(double));
  double* f = (double*)datamunge_calloc(N, sizeof(double));
  double* w = (double*)datamunge_calloc(N, sizeof(double));
  unsigned char* on = (unsigned char*)datamunge_alloc(P);
  double* masked = (double*)datamunge_alloc((H != 0 && W != 0 ? H * W : 1) * sizeof(double));
  double* A = (double*)datamunge_calloc(Q * Q, sizeof(double));
  double* Ainv = (double*)datamunge_alloc(Q * Q * sizeof(double));
  double* b = (double*)datamunge_calloc(Q, sizeof(double));
  double* beta = (double*)datamunge_calloc(Q, sizeof(double));
  if (!X || !f || !w || !on || !masked || !A || !Ainv || !b || !beta) {
    st = no_memory();
    goto done;
  }
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, o->seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&rng);
  const double kw2 = o->lime_kernel_width * o->lime_kernel_width;
  for (size_t s = 0; s < N; ++s) {
    size_t off = 0;
    for (size_t p = 0; p < P; ++p) {
      int coin = 0;
      TRYI(datamunge_random_bernoulli(&src, 0.5, &coin));
      on[p] = coin ? 1 : 0;
      if (!on[p]) ++off;
    }
    mask_image(image, on, R, C, o->baseline, masked);
    TRYI(score(predict, ctx, masked, H, W, &f[s]));
    const double frac_off = (double)off / (double)P;
    w[s] = exp(-frac_off * frac_off / kw2);
    X[s * Q] = 1.0;
    for (size_t p = 0; p < P; ++p) X[s * Q + p + 1] = (double)on[p];
  }
  for (size_t a = 0; a < Q; ++a) {
    for (size_t c = 0; c < Q; ++c) {
      double sum = 0.0;
      for (size_t s = 0; s < N; ++s) sum += w[s] * X[s * Q + a] * X[s * Q + c];
      A[a * Q + c] = sum;
    }
    if (a >= 1) A[a * Q + a] += o->lime_l2;
    double sb = 0.0;
    for (size_t s = 0; s < N; ++s) sb += w[s] * X[s * Q + a] * f[s];
    b[a] = sb;
  }
  TRYI(symmetric_inverse(A, Q, Ainv));
  for (size_t a = 0; a < Q; ++a) {
    double sum = 0.0;
    for (size_t c = 0; c < Q; ++c) sum += Ainv[a * Q + c] * b[c];
    beta[a] = sum;
  }
  *intercept = beta[0];
  for (size_t p = 0; p < P; ++p) patch_weights[p] = beta[p + 1];
  double wsum = 0.0, fbar = 0.0;
  for (size_t s = 0; s < N; ++s) {
    wsum += w[s];
    fbar += w[s] * f[s];
  }
  fbar /= (wsum > 0.0 ? wsum : 1.0);
  double sse = 0.0, sst = 0.0;
  for (size_t s = 0; s < N; ++s) {
    double pred = beta[0];
    for (size_t p = 0; p < P; ++p) pred += beta[p + 1] * X[s * Q + p + 1];
    sse += w[s] * (f[s] - pred) * (f[s] - pred);
    sst += w[s] * (f[s] - fbar) * (f[s] - fbar);
  }
  *local_r2 = (sst > 0.0) ? 1.0 - sse / sst : 0.0;
done:
  datamunge_free(X);
  datamunge_free(f);
  datamunge_free(w);
  datamunge_free(on);
  datamunge_free(masked);
  datamunge_free(A);
  datamunge_free(Ainv);
  datamunge_free(b);
  datamunge_free(beta);
  return st;
}

/** @brief Number of set bits. */
static size_t popcount_size(size_t x) {
  size_t c = 0;
  for (; x; x &= x - 1) ++c;
  return c;
}

datamunge_status datamunge_stats_shap_image_explain(datamunge_cmat_f64 image, datamunge_stats_ImagePredict predict,
                                                    void* ctx, const datamunge_stats_ImageExplanationOptions* o,
                                                    double* patch_shapley, double* base_value, double* full_value) {
  const size_t R = o->patch_rows, C = o->patch_cols, P = R * C;
  if (P == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ShapImageExplainer: patch grid must be non-empty");
  if (P > 20)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ShapImageExplainer: exact SHAP enumerates 2^P coalitions; keep "
                           "patch_rows*patch_cols <= 20");
  const size_t H = image.rows, W = image.cols, M = (size_t)1 << P;
  if (H && W > SIZE_MAX / sizeof(double) / H) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  double* fval = (double*)datamunge_calloc(M, sizeof(double));
  unsigned char* on = (unsigned char*)datamunge_alloc(P);
  double* masked = (double*)datamunge_alloc((H != 0 && W != 0 ? H * W : 1) * sizeof(double));
  double* logfact = (double*)datamunge_calloc(P + 1, sizeof(double));
  double* weight = (double*)datamunge_calloc(P, sizeof(double));
  double* phi = (double*)datamunge_calloc(P, sizeof(double));
  if (!fval || !on || !masked || !logfact || !weight || !phi) {
    st = no_memory();
    goto done;
  }
  for (size_t bits = 0; bits < M; ++bits) {
    for (size_t p = 0; p < P; ++p) on[p] = (unsigned char)((bits >> p) & 1u);
    mask_image(image, on, R, C, o->baseline, masked);
    TRYI(score(predict, ctx, masked, H, W, &fval[bits]));
  }
  *base_value = fval[0];
  *full_value = fval[M - 1];
  for (size_t i = 1; i <= P; ++i) logfact[i] = logfact[i - 1] + log((double)i);
  for (size_t s = 0; s < P; ++s) weight[s] = exp(logfact[s] + logfact[P - s - 1] - logfact[P]);
  for (size_t p = 0; p < P; ++p) {
    const size_t bit = (size_t)1 << p;
    for (size_t S = 0; S < M; ++S) {
      if (S & bit) continue;
      phi[p] += weight[popcount_size(S)] * (fval[S | bit] - fval[S]);
    }
  }
  for (size_t p = 0; p < P; ++p) patch_shapley[p] = phi[p];
done:
  datamunge_free(fval);
  datamunge_free(on);
  datamunge_free(masked);
  datamunge_free(logfact);
  datamunge_free(weight);
  datamunge_free(phi);
  return st;
}

void datamunge_stats_image_expand_to_pixels(const double* patch, size_t R, size_t C, size_t H, size_t W,
                                            double* out) {
  for (size_t i = 0; i < H; ++i)
    for (size_t j = 0; j < W; ++j) {
      const size_t p = patch_of(i, j, H, W, R, C);
      out[i * W + j] = patch[(p / C) * C + p % C];
    }
}
