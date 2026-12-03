/** @file nn.c
 *  @brief CNN building blocks on C tensors (C port of the former header-only cv/nn.hpp). */
#include <datamunge/cv/nn.h>
#include <datamunge/image/image.h>

#include <math.h>

/** @brief Reads element @p flat (row-major) of @p t at multi-index @p index: directly for float64,
 *         else through datamunge_linalg_Tensor_at() (bool as 0/1, string fails). */
static datamunge_status get(const datamunge_linalg_Tensor* t, const double* data, size_t flat, const size_t* index,
                            size_t rank, double* out) {
  if (data) {
    *out = data[flat];
    return DATAMUNGE_OK;
  }
  return datamunge_linalg_Tensor_at(t, index, rank, out);
}

static const double* f64(const datamunge_linalg_Tensor* t) {
  return datamunge_linalg_Tensor_f64_data((datamunge_linalg_Tensor*)t);
}

datamunge_status datamunge_cv_image_to_tensor(const uint8_t* data, int width, int height, int mode,
                                              datamunge_linalg_Tensor** out) {
  const int channels = datamunge_image_channel_count(mode);
  const int h = height, w = width;
  const size_t shape[3] = {(size_t)channels, (size_t)h, (size_t)w};
  datamunge_linalg_Tensor* t = NULL;
  DATAMUNGE_TRY(datamunge_linalg_Tensor_create(shape, 3, DATAMUNGE_LINALG_TENSOR_FLOAT64, &t));
  double* v = datamunge_linalg_Tensor_f64_data(t);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      datamunge_image_Pixel p = {0, 0, 0, 0};
      const datamunge_status s = datamunge_image_get_pixel(data, width, height, mode, x, y, &p);
      if (s != DATAMUNGE_OK) {
        datamunge_linalg_Tensor_free(t);
        return s;
      }
      const uint8_t fields[4] = {p.r, p.g, p.b, p.a};
      for (int c = 0; c < channels; ++c)
        v[((size_t)c * shape[1] + (size_t)y) * shape[2] + (size_t)x] = fields[c] / 255.0;
    }
  *out = t;
  return DATAMUNGE_OK;
}

static datamunge_status relu_fn(double x, double* result, void* user) {
  (void)user;
  *result = x > 0.0 ? x : 0.0;
  return DATAMUNGE_OK;
}

static datamunge_status sigmoid_fn(double x, double* result, void* user) {
  (void)user;
  *result = 1.0 / (1.0 + exp(-x));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cv_relu(const datamunge_linalg_Tensor* input, datamunge_linalg_Tensor** out) {
  return datamunge_linalg_Tensor_apply(input, relu_fn, NULL, out);
}

datamunge_status datamunge_cv_sigmoid(const datamunge_linalg_Tensor* input, datamunge_linalg_Tensor** out) {
  return datamunge_linalg_Tensor_apply(input, sigmoid_fn, NULL, out);
}

datamunge_status datamunge_cv_softmax(const datamunge_linalg_Tensor* input, datamunge_linalg_Tensor** out) {
  if (datamunge_linalg_Tensor_ndim(input) != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "softmax: expected a 1D tensor (flatten() first)");
  const size_t n = datamunge_linalg_Tensor_size(input);
  double max_val = 0;
  DATAMUNGE_TRY(datamunge_linalg_Tensor_reduce(input, DATAMUNGE_LINALG_TENSOR_MAX, &max_val));
  datamunge_linalg_Tensor* t = NULL;
  DATAMUNGE_TRY(datamunge_linalg_Tensor_create(&n, 1, DATAMUNGE_LINALG_TENSOR_FLOAT64, &t));
  double* exps = datamunge_linalg_Tensor_f64_data(t);
  const double* in = f64(input);
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double x;
    const datamunge_status s = get(input, in, i, &i, 1, &x);
    if (s != DATAMUNGE_OK) {
      datamunge_linalg_Tensor_free(t);
      return s;
    }
    exps[i] = exp(x - max_val);
    sum += exps[i];
  }
  for (size_t i = 0; i < n; ++i) exps[i] = exps[i] / sum;
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cv_conv2d(const datamunge_linalg_Tensor* input, const datamunge_linalg_Tensor* kernel,
                                     const datamunge_linalg_Tensor* bias, int stride, int padding,
                                     datamunge_linalg_Tensor** out) {
  if (datamunge_linalg_Tensor_ndim(input) != 3 || datamunge_linalg_Tensor_ndim(kernel) != 4 ||
      datamunge_linalg_Tensor_ndim(bias) != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "conv2d: expected input [C_in,H,W], kernel [C_out,C_in,KH,KW], bias [C_out]");
  if (stride < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "conv2d: stride must be positive");
  const size_t* in_shape = datamunge_linalg_Tensor_shape(input);
  const size_t* k_shape = datamunge_linalg_Tensor_shape(kernel);
  const size_t c_in = in_shape[0], h = in_shape[1], w = in_shape[2];
  const size_t c_out = k_shape[0], kh = k_shape[2], kw = k_shape[3];
  if (k_shape[1] != c_in)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "conv2d: kernel's C_in dimension must match the input's channel count");
  if (datamunge_linalg_Tensor_shape(bias)[0] != c_out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "conv2d: bias length must match the kernel's C_out dimension");
  const size_t h_padded = h + 2 * (size_t)padding;
  const size_t w_padded = w + 2 * (size_t)padding;
  if (kh > h_padded || kw > w_padded)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "conv2d: kernel is larger than the (padded) input");
  const size_t h_out = (h_padded - kh) / (size_t)stride + 1;
  const size_t w_out = (w_padded - kw) / (size_t)stride + 1;
  /* A negative padding larger than the input wraps h_padded/w_padded; the former C++ code then
     wrote past a wrapped allocation. Reject output geometries whose element count overflows. */
  if ((h_out && w_out > SIZE_MAX / h_out) || (c_out && h_out * w_out > SIZE_MAX / sizeof(double) / c_out))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "conv2d: output too large");
  const size_t shape[3] = {c_out, h_out, w_out};
  datamunge_linalg_Tensor* t = NULL;
  DATAMUNGE_TRY(datamunge_linalg_Tensor_create(shape, 3, DATAMUNGE_LINALG_TENSOR_FLOAT64, &t));
  double* o = datamunge_linalg_Tensor_f64_data(t);
  const double *in = f64(input), *kd = f64(kernel), *bd = f64(bias);
  datamunge_status s = DATAMUNGE_OK;
  for (size_t oc = 0; oc < c_out; ++oc)
    for (size_t oy = 0; oy < h_out; ++oy)
      for (size_t ox = 0; ox < w_out; ++ox) {
        double acc;
        if ((s = get(bias, bd, oc, &oc, 1, &acc)) != DATAMUNGE_OK) goto fail;
        for (size_t ic = 0; ic < c_in; ++ic)
          for (size_t ky = 0; ky < kh; ++ky) {
            const long iy = (long)(oy * (size_t)stride + ky) - padding;
            if (iy < 0 || iy >= (long)h) continue;
            for (size_t kx = 0; kx < kw; ++kx) {
              const long ix = (long)(ox * (size_t)stride + kx) - padding;
              if (ix < 0 || ix >= (long)w) continue;
              const size_t ii[3] = {ic, (size_t)iy, (size_t)ix}, ki[4] = {oc, ic, ky, kx};
              double a, b;
              if ((s = get(input, in, (ic * h + (size_t)iy) * w + (size_t)ix, ii, 3, &a)) != DATAMUNGE_OK ||
                  (s = get(kernel, kd, ((oc * c_in + ic) * kh + ky) * kw + kx, ki, 4, &b)) != DATAMUNGE_OK)
                goto fail;
              acc += a * b;
            }
          }
        o[(oc * h_out + oy) * w_out + ox] = acc;
      }
  *out = t;
  return DATAMUNGE_OK;
fail:
  datamunge_linalg_Tensor_free(t);
  return s;
}

datamunge_status datamunge_cv_pool2d(const datamunge_linalg_Tensor* input, int pool_size, int stride,
                                     datamunge_cv_PoolMode mode, datamunge_linalg_Tensor** out) {
  if (datamunge_linalg_Tensor_ndim(input) != 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pool2d: expected input [C,H,W]");
  if (pool_size < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pool2d: pool_size must be positive");
  if (stride < 1) stride = pool_size;
  const size_t* shape = datamunge_linalg_Tensor_shape(input);
  const size_t c = shape[0], h = shape[1], w = shape[2];
  if ((size_t)pool_size > h || (size_t)pool_size > w)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pool2d: pool_size is larger than the input");
  const size_t h_out = (h - (size_t)pool_size) / (size_t)stride + 1;
  const size_t w_out = (w - (size_t)pool_size) / (size_t)stride + 1;
  const size_t oshape[3] = {c, h_out, w_out};
  datamunge_linalg_Tensor* t = NULL;
  DATAMUNGE_TRY(datamunge_linalg_Tensor_create(oshape, 3, DATAMUNGE_LINALG_TENSOR_FLOAT64, &t));
  double* o = datamunge_linalg_Tensor_f64_data(t);
  const double* in = f64(input);
  /* pool_size * pool_size as a double (the former int product, exact while it fits an int). */
  const double area = (double)((long long)pool_size * pool_size);
  for (size_t ch = 0; ch < c; ++ch)
    for (size_t oy = 0; oy < h_out; ++oy)
      for (size_t ox = 0; ox < w_out; ++ox) {
        double acc = mode == DATAMUNGE_CV_POOL_MAX ? -INFINITY : 0.0;
        for (int py = 0; py < pool_size; ++py)
          for (int px = 0; px < pool_size; ++px) {
            const size_t iy = oy * (size_t)stride + (size_t)py, ix = ox * (size_t)stride + (size_t)px;
            const size_t ii[3] = {ch, iy, ix};
            double v;
            const datamunge_status s = get(input, in, (ch * h + iy) * w + ix, ii, 3, &v);
            if (s != DATAMUNGE_OK) {
              datamunge_linalg_Tensor_free(t);
              return s;
            }
            if (mode == DATAMUNGE_CV_POOL_MAX)
              acc = acc < v ? v : acc;
            else
              acc += v;
          }
        if (mode == DATAMUNGE_CV_POOL_AVERAGE) acc /= area;
        o[(ch * h_out + oy) * w_out + ox] = acc;
      }
  *out = t;
  return DATAMUNGE_OK;
}
