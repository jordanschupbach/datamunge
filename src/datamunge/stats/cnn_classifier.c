/** @file cnn_classifier.c
 *  @brief LeNet-style convolutional classifier: forward pass, backpropagation with mini-batch
 *         SGD and z+ relevance propagation behind datamunge/stats/cnn_classifier.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/cnn_classifier.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "CNNClassifier: out of memory");
}

/** @brief Pixel (i, j) of an image view. */
static double px(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief @p x, or 1 for an empty allocation. */
static size_t at_least_one(size_t x) { return x ? x : 1; }

/** @brief max(0, x) as std::max(0.0, x). */
static double relu(double x) { return 0.0 < x ? x : 0.0; }

/** @brief Everything a backward pass needs from a forward pass. */
typedef struct Cache {
  double* conv_pre; /**< F x conv_h x conv_w pre-activations. */
  size_t* pool_arg; /**< F x pool_h x pool_w argmax indices into a conv map. */
  double* flat;     /**< flat_dim pooled activations. */
  double* h_pre;    /**< H hidden pre-activations. */
  double* h;        /**< H hidden activations. */
  double* probs;    /**< K softmax outputs. */
} Cache;

/** @brief Releases a cache. */
static void cache_free(Cache* c) {
  datamunge_free(c->conv_pre);
  datamunge_free(c->pool_arg);
  datamunge_free(c->flat);
  datamunge_free(c->h_pre);
  datamunge_free(c->h);
  datamunge_free(c->probs);
  memset(c, 0, sizeof *c);
}

/** @brief Allocates a cache for @p m. */
static datamunge_status cache_alloc(const datamunge_stats_CNNClassifierModel* m, Cache* c) {
  const size_t conv = m->conv_h * m->conv_w, pooled = m->pool_h * m->pool_w;
  c->conv_pre = datamunge_alloc(at_least_one(m->n_filters * conv) * sizeof(double));
  c->pool_arg = datamunge_alloc(at_least_one(m->n_filters * pooled) * sizeof(size_t));
  c->flat = datamunge_alloc((m->flat_dim ? m->flat_dim : 1) * sizeof(double));
  c->h_pre = datamunge_alloc(m->dense_hidden * sizeof(double));
  c->h = datamunge_alloc(m->dense_hidden * sizeof(double));
  c->probs = datamunge_alloc(m->n_classes * sizeof(double));
  if (!c->conv_pre || !c->pool_arg || !c->flat || !c->h_pre || !c->h || !c->probs) {
    cache_free(c);
    return no_memory();
  }
  return DATAMUNGE_OK;
}

/** @brief Forward pass of @p img into @p c. */
static void forward(const datamunge_stats_CNNClassifierModel* m, datamunge_cmat_f64 img, Cache* c) {
  const size_t F = m->n_filters, k = m->kernel_size, pool = m->pool_size, Hc = m->conv_h, Wc = m->conv_w,
               Hp = m->pool_h, Wp = m->pool_w;
  for (size_t f = 0; f < F; ++f) {
    double* pre = c->conv_pre + f * Hc * Wc;
    const double* filter = m->filters + f * k * k;
    for (size_t i = 0; i < Hc; ++i)
      for (size_t j = 0; j < Wc; ++j) {
        double s = m->conv_bias[f];
        for (size_t a = 0; a < k; ++a)
          for (size_t b = 0; b < k; ++b) s += px(img, i + a, j + b) * filter[a * k + b];
        pre[i * Wc + j] = s;
      }
    for (size_t pi = 0; pi < Hp; ++pi)
      for (size_t pj = 0; pj < Wp; ++pj) {
        double best = -INFINITY;
        size_t best_idx = 0;
        for (size_t a = 0; a < pool; ++a)
          for (size_t b = 0; b < pool; ++b) {
            const size_t idx = (pi * pool + a) * Wc + (pj * pool + b);
            const double r = relu(pre[idx]);
            if (r > best) {
              best = r;
              best_idx = idx;
            }
          }
        c->pool_arg[f * Hp * Wp + pi * Wp + pj] = best_idx;
        c->flat[f * (Hp * Wp) + pi * Wp + pj] = best;
      }
  }
  const size_t Hh = m->dense_hidden, flat = m->flat_dim, K = m->n_classes;
  for (size_t o = 0; o < Hh; ++o) {
    double s = m->b1[o];
    for (size_t i = 0; i < flat; ++i) s += m->w1[o * flat + i] * c->flat[i];
    c->h_pre[o] = s;
    c->h[o] = relu(s);
  }
  for (size_t o = 0; o < K; ++o) {
    double s = m->b2[o];
    for (size_t i = 0; i < Hh; ++i) s += m->w2[o * Hh + i] * c->h[i];
    c->probs[o] = s;
  }
  double mx = c->probs[0];
  for (size_t o = 1; o < K; ++o)
    if (mx < c->probs[o]) mx = c->probs[o];
  double sum = 0.0;
  for (size_t o = 0; o < K; ++o) {
    c->probs[o] = exp(c->probs[o] - mx);
    sum += c->probs[o];
  }
  for (size_t o = 0; o < K; ++o) c->probs[o] /= sum;
}

/** @brief Index of the first largest entry (std::max_element). */
static size_t argmax(const double* v, size_t n) {
  size_t best = 0;
  for (size_t i = 1; i < n; ++i)
    if (v[best] < v[i]) best = i;
  return best;
}

void datamunge_stats_CNNClassifierResult_free(datamunge_stats_CNNClassifierResult* r) {
  if (!r) return;
  datamunge_free(r->model.filters);
  datamunge_free(r->model.conv_bias);
  datamunge_free(r->model.w1);
  datamunge_free(r->model.b1);
  datamunge_free(r->model.w2);
  datamunge_free(r->model.b2);
  datamunge_free(r->loss_curve);
  datamunge_free(r->fitted);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_cnn_classifier_check(size_t n_images, size_t n_labels,
                                                      const datamunge_stats_CNNClassifierOptions* o) {
  if (n_images == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: no images");
  if (n_images != n_labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: images and labels must have equal length");
  if (o->kernel_size == 0 || o->pool_size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: kernel_size and pool_size must be positive");
  if (o->dense_hidden == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: dense_hidden must be at least 1");
  if (o->max_epochs == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: max_epochs must be at least 1");
  if (o->learning_rate <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: learning_rate must be positive");
  return DATAMUNGE_OK;
}

/** @brief He initialization of a rows x cols tensor with a fresh normal cache. */
static datamunge_status init_weights(datamunge_random_MersenneTwister64* engine, double* w, size_t count,
                                     size_t fan_in) {
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(engine);
  const double sd = sqrt(2.0 / (double)fan_in);
  for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(datamunge_random_normal_scaled(&source, 0.0, sd, &w[i]));
  return DATAMUNGE_OK;
}

/** @brief Sets @p st from @p expr and jumps to `done` on failure. */
#define CK(expr)                                  \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

datamunge_status datamunge_stats_cnn_classifier_fit(const datamunge_cmat_f64* images, size_t n, const size_t* target,
                                                    size_t K, const datamunge_stats_CNNClassifierOptions* o,
                                                    datamunge_stats_CNNClassifierResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_cnn_classifier_check(n, n, o));
  datamunge_stats_CNNClassifierModel* m = &out->model;
  const size_t height = images[0].rows, width = images[0].cols;
  for (size_t i = 0; i < n; ++i)
    if (images[i].rows != height || images[i].cols != width)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: all images must have the same dimensions");
  const size_t k = o->kernel_size, pool = o->pool_size, F = o->n_filters, Hh = o->dense_hidden;
  if (k > height || k > width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: kernel is larger than the image");
  const size_t Hc = height - k + 1, Wc = width - k + 1;
  if (pool > Hc || pool > Wc)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: pool_size is larger than the convolved map");
  if (K < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNNClassifier: need at least 2 distinct classes");
  const size_t Hp = Hc / pool, Wp = Wc / pool, flat = F * Hp * Wp, conv = Hc * Wc;
  *m = (datamunge_stats_CNNClassifierModel){F, k, pool, height, width, Hc, Wc, Hp, Wp, flat, Hh, K,
                                            NULL, NULL, NULL, NULL, NULL, NULL};
  out->observations = n;
  out->epochs = o->max_epochs;
  datamunge_status st = DATAMUNGE_OK;
  Cache c;
  memset(&c, 0, sizeof c);
  double *gF = NULL, *gcb = NULL, *gb1 = NULL, *gb2 = NULL, *gW1 = NULL, *gW2 = NULL, *delta2 = NULL, *delta_h = NULL,
         *delta_flat = NULL, *delta_conv = NULL;
  size_t* order = NULL;
  m->filters = datamunge_alloc(at_least_one(F * k * k) * sizeof(double));
  m->conv_bias = datamunge_calloc(F ? F : 1, sizeof(double));
  m->w1 = datamunge_alloc(at_least_one(Hh * flat) * sizeof(double));
  m->b1 = datamunge_calloc(Hh, sizeof(double));
  m->w2 = datamunge_alloc(K * Hh * sizeof(double));
  m->b2 = datamunge_calloc(K, sizeof(double));
  out->loss_curve = datamunge_calloc(o->max_epochs, sizeof(double));
  out->fitted = datamunge_alloc(n * sizeof(size_t));
  gF = datamunge_alloc(at_least_one(F * k * k) * sizeof *gF);
  gcb = datamunge_alloc((F ? F : 1) * sizeof *gcb);
  gb1 = datamunge_alloc(Hh * sizeof *gb1);
  gb2 = datamunge_alloc(K * sizeof *gb2);
  gW1 = datamunge_alloc(at_least_one(Hh * flat) * sizeof *gW1);
  gW2 = datamunge_alloc(K * Hh * sizeof *gW2);
  delta2 = datamunge_alloc(K * sizeof *delta2);
  delta_h = datamunge_alloc(Hh * sizeof *delta_h);
  delta_flat = datamunge_alloc((flat ? flat : 1) * sizeof *delta_flat);
  delta_conv = datamunge_alloc(conv * sizeof *delta_conv);
  order = datamunge_alloc(n * sizeof *order);
  if (!m->filters || !m->conv_bias || !m->w1 || !m->b1 || !m->w2 || !m->b2 || !out->loss_curve || !out->fitted || !gF ||
      !gcb || !gb1 || !gb2 || !gW1 || !gW2 || !delta2 || !delta_h || !delta_flat || !delta_conv || !order) {
    st = no_memory();
    goto done;
  }
  CK(cache_alloc(m, &c));
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  for (size_t f = 0; f < F; ++f) CK(init_weights(&engine, m->filters + f * k * k, k * k, k * k));
  CK(init_weights(&engine, m->w1, Hh * flat, flat));
  CK(init_weights(&engine, m->w2, K * Hh, Hh));
  datamunge_random_Source shuffler = datamunge_random_MersenneTwister64_source(&engine);
  const size_t requested = o->batch_size == 0 ? n : o->batch_size;
  const size_t batch = n < requested ? n : requested;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  const double lr = o->learning_rate, l2 = o->l2;
  for (size_t epoch = 0; epoch < o->max_epochs; ++epoch) {
    for (size_t i = n - 1; i > 0; --i) {
      uint64_t j;
      CK(datamunge_random_uniform_u64(&shuffler, 0, i, &j));
      const size_t t = order[i];
      order[i] = order[j];
      order[j] = t;
    }
    for (size_t start = 0; start < n; start += batch) {
      const size_t end = n < start + batch ? n : start + batch;
      const double inv = 1.0 / (double)(end - start);
      memset(gF, 0, F * k * k * sizeof *gF);
      memset(gcb, 0, F * sizeof *gcb);
      memset(gb1, 0, Hh * sizeof *gb1);
      memset(gb2, 0, K * sizeof *gb2);
      memset(gW1, 0, Hh * flat * sizeof *gW1);
      memset(gW2, 0, K * Hh * sizeof *gW2);
      for (size_t bi = start; bi < end; ++bi) {
        const size_t idx = order[bi];
        const datamunge_cmat_f64 img = images[idx];
        forward(m, img, &c);
        memcpy(delta2, c.probs, K * sizeof *delta2);
        delta2[target[idx]] -= 1.0;
        for (size_t q = 0; q < K; ++q) {
          gb2[q] += delta2[q];
          for (size_t i = 0; i < Hh; ++i) gW2[q * Hh + i] += delta2[q] * c.h[i];
        }
        for (size_t i = 0; i < Hh; ++i) {
          double s = 0.0;
          for (size_t q = 0; q < K; ++q) s += m->w2[q * Hh + i] * delta2[q];
          delta_h[i] = (c.h_pre[i] > 0.0) ? s : 0.0;
        }
        for (size_t i = 0; i < flat; ++i) delta_flat[i] = 0.0;
        for (size_t q = 0; q < Hh; ++q) {
          gb1[q] += delta_h[q];
          for (size_t i = 0; i < flat; ++i) {
            gW1[q * flat + i] += delta_h[q] * c.flat[i];
            delta_flat[i] += m->w1[q * flat + i] * delta_h[q];
          }
        }
        for (size_t f = 0; f < F; ++f) {
          const double* pre = c.conv_pre + f * conv;
          for (size_t i = 0; i < conv; ++i) delta_conv[i] = 0.0;
          for (size_t pi = 0; pi < Hp; ++pi)
            for (size_t pj = 0; pj < Wp; ++pj) {
              const size_t src = c.pool_arg[f * Hp * Wp + pi * Wp + pj];
              const double g = delta_flat[f * (Hp * Wp) + pi * Wp + pj];
              delta_conv[src] += (pre[src] > 0.0) ? g : 0.0;
            }
          for (size_t i = 0; i < Hc; ++i)
            for (size_t j = 0; j < Wc; ++j) {
              const double dc = delta_conv[i * Wc + j];
              if (dc == 0.0) continue;
              gcb[f] += dc;
              for (size_t a = 0; a < k; ++a)
                for (size_t b = 0; b < k; ++b) gF[f * k * k + a * k + b] += px(img, i + a, j + b) * dc;
            }
        }
      }
      for (size_t f = 0; f < F; ++f) {
        for (size_t a = 0; a < k * k; ++a) {
          double* w = &m->filters[f * k * k + a];
          *w -= lr * (gF[f * k * k + a] * inv + l2 * *w);
        }
        m->conv_bias[f] -= lr * gcb[f] * inv;
      }
      for (size_t q = 0; q < Hh; ++q) {
        for (size_t i = 0; i < flat; ++i) m->w1[q * flat + i] -= lr * (gW1[q * flat + i] * inv + l2 * m->w1[q * flat + i]);
        m->b1[q] -= lr * gb1[q] * inv;
      }
      for (size_t q = 0; q < K; ++q) {
        for (size_t i = 0; i < Hh; ++i) m->w2[q * Hh + i] -= lr * (gW2[q * Hh + i] * inv + l2 * m->w2[q * Hh + i]);
        m->b2[q] -= lr * gb2[q] * inv;
      }
    }
    double loss = 0.0;
    for (size_t i = 0; i < n; ++i) {
      forward(m, images[i], &c);
      const double prob = c.probs[target[i]];
      loss -= log(prob < 1e-12 ? 1e-12 : prob);
    }
    out->loss_curve[epoch] = loss / (double)n;
  }
  for (size_t i = 0; i < n; ++i) {
    forward(m, images[i], &c);
    out->fitted[i] = argmax(c.probs, K);
  }
done:
  cache_free(&c);
  datamunge_free(gF);
  datamunge_free(gcb);
  datamunge_free(gb1);
  datamunge_free(gb2);
  datamunge_free(gW1);
  datamunge_free(gW2);
  datamunge_free(delta2);
  datamunge_free(delta_h);
  datamunge_free(delta_flat);
  datamunge_free(delta_conv);
  datamunge_free(order);
  if (st != DATAMUNGE_OK) datamunge_stats_CNNClassifierResult_free(out);
  return st;
}

datamunge_status datamunge_stats_cnn_classifier_forward(const datamunge_stats_CNNClassifierModel* m,
                                                        datamunge_cmat_f64 image, double* probs) {
  Cache c;
  memset(&c, 0, sizeof c);
  DATAMUNGE_TRY(cache_alloc(m, &c));
  forward(m, image, &c);
  memcpy(probs, c.probs, m->n_classes * sizeof *probs);
  cache_free(&c);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cnn_classifier_relevance(const datamunge_stats_CNNClassifierModel* m,
                                                          datamunge_cmat_f64 image, int target_class,
                                                          datamunge_mat_f64 out) {
  const size_t k = m->kernel_size, F = m->n_filters, K = m->n_classes, Hh = m->dense_hidden, flat = m->flat_dim,
               Hc = m->conv_h, Wc = m->conv_w, pooled = m->pool_h * m->pool_w, conv = Hc * Wc;
  Cache c;
  memset(&c, 0, sizeof c);
  DATAMUNGE_TRY(cache_alloc(m, &c));
  double* R_h = datamunge_alloc(Hh * sizeof *R_h);
  double* R_flat = datamunge_calloc(flat ? flat : 1, sizeof *R_flat);
  double* R_conv = datamunge_calloc(at_least_one(F * conv), sizeof *R_conv);
  if (!R_h || !R_flat || !R_conv) {
    datamunge_free(R_h);
    datamunge_free(R_flat);
    datamunge_free(R_conv);
    cache_free(&c);
    return no_memory();
  }
  forward(m, image, &c);
  const size_t tc = (target_class >= 0 && (size_t)target_class < K) ? (size_t)target_class : argmax(c.probs, K);
  const double eps = 1e-9;
  double s_tc = m->b2[tc];
  for (size_t i = 0; i < Hh; ++i) s_tc += m->w2[tc * Hh + i] * c.h[i];
  {
    double denom = eps;
    for (size_t i = 0; i < Hh; ++i) denom += relu(m->w2[tc * Hh + i]) * c.h[i];
    for (size_t i = 0; i < Hh; ++i) R_h[i] = relu(m->w2[tc * Hh + i]) * c.h[i] / denom * s_tc;
  }
  for (size_t q = 0; q < Hh; ++q) {
    double denom = eps;
    for (size_t i = 0; i < flat; ++i) denom += relu(m->w1[q * flat + i]) * c.flat[i];
    const double scale = R_h[q] / denom;
    for (size_t i = 0; i < flat; ++i) R_flat[i] += relu(m->w1[q * flat + i]) * c.flat[i] * scale;
  }
  for (size_t f = 0; f < F; ++f)
    for (size_t pq = 0; pq < pooled; ++pq) R_conv[f * conv + c.pool_arg[f * pooled + pq]] += R_flat[f * pooled + pq];
  for (size_t i = 0; i < m->height; ++i)
    for (size_t j = 0; j < m->width; ++j) out.data[(ptrdiff_t)i * out.row_stride + (ptrdiff_t)j * out.col_stride] = 0.0;
  for (size_t f = 0; f < F; ++f) {
    const double* filter = m->filters + f * k * k;
    for (size_t i = 0; i < Hc; ++i)
      for (size_t j = 0; j < Wc; ++j) {
        const double R = R_conv[f * conv + i * Wc + j];
        if (R == 0.0) continue;
        double denom = eps;
        for (size_t a = 0; a < k; ++a)
          for (size_t b = 0; b < k; ++b) denom += relu(filter[a * k + b]) * px(image, i + a, j + b);
        const double scale = R / denom;
        for (size_t a = 0; a < k; ++a)
          for (size_t b = 0; b < k; ++b)
            out.data[(ptrdiff_t)(i + a) * out.row_stride + (ptrdiff_t)(j + b) * out.col_stride] +=
                relu(filter[a * k + b]) * px(image, i + a, j + b) * scale;
      }
  }
  datamunge_free(R_h);
  datamunge_free(R_flat);
  datamunge_free(R_conv);
  cache_free(&c);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cnn_classifier_plot_loss(datamunge_plot_PlotBuilder* p, const double* loss,
                                                          size_t epochs) {
  double* x = datamunge_alloc((epochs ? epochs : 1) * sizeof *x);
  if (!x) return no_memory();
  for (size_t i = 0; i < epochs; ++i) x[i] = (double)(i + 1);
  const datamunge_plot_RGB blue = {37, 99, 235, 1.0};
  datamunge_status st = datamunge_plot_line(p, x, epochs, loss, epochs, datamunge_text_of("training cross-entropy"), blue, 2.0);
  datamunge_free(x);
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("CNN Training Loss Curve"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("epoch"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("mean cross-entropy"));
  return st;
}
