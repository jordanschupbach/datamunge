/** @file tensor.c
 *  @brief The n-dimensional tensor of tensor.h: storage, shape operations, broadcasting,
 *         reductions and printing. The loops follow the former C++ implementation exactly. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/tensor.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief One string element: owned bytes (NUL-terminated for convenience) and their length. */
typedef struct {
  char* data;
  size_t size;
} tensor_string;

struct datamunge_linalg_Tensor {
  datamunge_linalg_TensorDType dtype;
  size_t ndim;
  size_t* shape;   /* ndim dimensions (NULL when 0-d) */
  size_t* strides; /* row-major strides */
  size_t size;     /* number of elements */
  void* data;      /* double*, uint8_t* or tensor_string* */
};

typedef datamunge_linalg_Tensor Tensor;

/* ------------------------------------------------------------------ helpers */

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Tensor: out of memory");
}

static size_t total_size(const size_t* shape, size_t ndim) {
  size_t n = 1;
  for (size_t i = 0; i < ndim; ++i) n *= shape[i];
  return n;
}

static size_t element_size(datamunge_linalg_TensorDType dtype) {
  switch (dtype) {
    case DATAMUNGE_LINALG_TENSOR_FLOAT64: return sizeof(double);
    case DATAMUNGE_LINALG_TENSOR_BOOL: return sizeof(uint8_t);
    default: return sizeof(tensor_string);
  }
}

static void free_strings(tensor_string* s, size_t n) {
  for (size_t i = 0; i < n; ++i) datamunge_free(s[i].data);
}

void datamunge_linalg_Tensor_free(Tensor* t) {
  if (!t) return;
  if (t->dtype == DATAMUNGE_LINALG_TENSOR_STRING && t->data) free_strings((tensor_string*)t->data, t->size);
  datamunge_free(t->data);
  datamunge_free(t->shape);
  datamunge_free(t->strides);
  datamunge_free(t);
}

static void compute_strides(Tensor* t) {
  size_t stride = 1;
  for (size_t i = t->ndim; i-- > 0;) {
    t->strides[i] = stride;
    stride *= t->shape[i];
  }
}

/* A zero-initialised tensor (0.0, false or empty strings). */
static datamunge_status make(const size_t* shape, size_t ndim, datamunge_linalg_TensorDType dtype, Tensor** out) {
  *out = NULL;
  Tensor* t = (Tensor*)datamunge_calloc(1, sizeof *t);
  if (!t) return no_memory();
  t->dtype = dtype;
  t->ndim = ndim;
  t->size = total_size(shape, ndim);
  if (ndim) {
    t->shape = (size_t*)datamunge_calloc(ndim, sizeof *t->shape);
    t->strides = (size_t*)datamunge_calloc(ndim, sizeof *t->strides);
    if (!t->shape || !t->strides) {
      datamunge_linalg_Tensor_free(t);
      return no_memory();
    }
    memcpy(t->shape, shape, ndim * sizeof *shape);
    compute_strides(t);
  }
  t->data = datamunge_calloc(t->size ? t->size : 1, element_size(dtype));
  if (!t->data) {
    datamunge_linalg_Tensor_free(t);
    return no_memory();
  }
  *out = t;
  return DATAMUNGE_OK;
}

static datamunge_status set_string_value(tensor_string* s, datamunge_text v) {
  char* copy = (char*)datamunge_alloc(v.size + 1);
  if (!copy) return no_memory();
  if (v.size) memcpy(copy, v.data, v.size);
  copy[v.size] = '\0';
  datamunge_free(s->data);
  s->data = copy;
  s->size = v.size;
  return DATAMUNGE_OK;
}

/* Copies element src[si] of a tensor with dtype into dst[di]. */
static datamunge_status copy_element(datamunge_linalg_TensorDType dtype, void* dst, size_t di, const void* src,
                                     size_t si) {
  switch (dtype) {
    case DATAMUNGE_LINALG_TENSOR_FLOAT64: ((double*)dst)[di] = ((const double*)src)[si]; return DATAMUNGE_OK;
    case DATAMUNGE_LINALG_TENSOR_BOOL: ((uint8_t*)dst)[di] = ((const uint8_t*)src)[si]; return DATAMUNGE_OK;
    default: {
      const tensor_string* s = (const tensor_string*)src + si;
      return set_string_value((tensor_string*)dst + di, datamunge_text_n(s->data, s->size));
    }
  }
}

/* Copies count consecutive elements. */
static datamunge_status copy_run(datamunge_linalg_TensorDType dtype, void* dst, size_t di, const void* src, size_t si,
                                 size_t count) {
  if (dtype != DATAMUNGE_LINALG_TENSOR_STRING) {
    const size_t e = element_size(dtype);
    if (count) memcpy((char*)dst + di * e, (const char*)src + si * e, count * e);
    return DATAMUNGE_OK;
  }
  for (size_t k = 0; k < count; ++k) DATAMUNGE_TRY(copy_element(dtype, dst, di + k, src, si + k));
  return DATAMUNGE_OK;
}

static datamunge_status require_numeric(const Tensor* t, const char* op) {
  if (t->dtype == DATAMUNGE_LINALG_TENSOR_STRING)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Tensor::%s: operation requires a numeric (float64/bool) dtype, got 'string'", op);
  return DATAMUNGE_OK;
}

/* Numeric elements as doubles: the float64 storage itself, or a converted copy in *scratch. */
static const double* numeric_buffer(const Tensor* t, double** scratch) {
  *scratch = NULL;
  if (t->dtype == DATAMUNGE_LINALG_TENSOR_FLOAT64) return (const double*)t->data;
  double* d = (double*)datamunge_calloc(t->size ? t->size : 1, sizeof *d);
  if (!d) return NULL;
  const uint8_t* bits = (const uint8_t*)t->data;
  for (size_t i = 0; i < t->size; ++i) d[i] = bits[i];
  *scratch = d;
  return d;
}

/* ------------------------------------------------------------------ construction */

datamunge_status datamunge_linalg_Tensor_create(const size_t* shape, size_t ndim, datamunge_linalg_TensorDType dtype,
                                                Tensor** out) {
  return make(shape, ndim, dtype, out);
}

datamunge_status datamunge_linalg_Tensor_full(const size_t* shape, size_t ndim, double value, Tensor** out) {
  DATAMUNGE_TRY(make(shape, ndim, DATAMUNGE_LINALG_TENSOR_FLOAT64, out));
  double* d = (double*)(*out)->data;
  for (size_t i = 0; i < (*out)->size; ++i) d[i] = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_from_values(const size_t* shape, size_t ndim, const double* values,
                                                     size_t count, Tensor** out) {
  *out = NULL;
  if (count != total_size(shape, ndim))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::from_values: value count does not match shape");
  DATAMUNGE_TRY(make(shape, ndim, DATAMUNGE_LINALG_TENSOR_FLOAT64, out));
  if (count) memcpy((*out)->data, values, count * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_from_bool_values(const size_t* shape, size_t ndim, const int* values,
                                                          size_t count, Tensor** out) {
  *out = NULL;
  if (count != total_size(shape, ndim))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::from_bool_values: value count does not match shape");
  DATAMUNGE_TRY(make(shape, ndim, DATAMUNGE_LINALG_TENSOR_BOOL, out));
  uint8_t* d = (uint8_t*)(*out)->data;
  for (size_t i = 0; i < count; ++i) d[i] = values[i] != 0 ? 1 : 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_from_string_values(const size_t* shape, size_t ndim,
                                                            const datamunge_text* values, size_t count, Tensor** out) {
  *out = NULL;
  if (count != total_size(shape, ndim))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Tensor::from_string_values: value count does not match shape");
  Tensor* t = NULL;
  DATAMUNGE_TRY(make(shape, ndim, DATAMUNGE_LINALG_TENSOR_STRING, &t));
  for (size_t i = 0; i < count; ++i) {
    const datamunge_status s = set_string_value((tensor_string*)t->data + i, values[i]);
    if (s != DATAMUNGE_OK) {
      datamunge_linalg_Tensor_free(t);
      return s;
    }
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_arange(double start, double stop, double step, Tensor** out) {
  *out = NULL;
  if (step == 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::arange: step must be nonzero");
  size_t n = 0, capacity = 16;
  double* values = (double*)datamunge_alloc(capacity * sizeof *values);
  if (!values) return no_memory();
  for (double v = start; step > 0.0 ? v < stop : v > stop; v += step) {
    if (n == capacity) {
      double* grown = (double*)datamunge_realloc(values, 2 * capacity * sizeof *values);
      if (!grown) {
        datamunge_free(values);
        return no_memory();
      }
      values = grown;
      capacity *= 2;
    }
    values[n++] = v;
  }
  const datamunge_status s = datamunge_linalg_Tensor_from_values(&n, 1, values, n, out);
  datamunge_free(values);
  return s;
}

datamunge_status datamunge_linalg_Tensor_eye(size_t n, Tensor** out) {
  const size_t shape[2] = {n, n};
  DATAMUNGE_TRY(make(shape, 2, DATAMUNGE_LINALG_TENSOR_FLOAT64, out));
  double* d = (double*)(*out)->data;
  for (size_t i = 0; i < n; ++i) d[i * n + i] = 1.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_clone(const Tensor* t, Tensor** out) {
  Tensor* c = NULL;
  DATAMUNGE_TRY(make(t->shape, t->ndim, t->dtype, &c));
  const datamunge_status s = copy_run(t->dtype, c->data, 0, t->data, 0, t->size);
  if (s != DATAMUNGE_OK) {
    datamunge_linalg_Tensor_free(c);
    return s;
  }
  *out = c;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ metadata */

size_t datamunge_linalg_Tensor_ndim(const Tensor* t) { return t->ndim; }
const size_t* datamunge_linalg_Tensor_shape(const Tensor* t) { return t->shape; }
size_t datamunge_linalg_Tensor_size(const Tensor* t) { return t->size; }
datamunge_linalg_TensorDType datamunge_linalg_Tensor_dtype(const Tensor* t) { return t->dtype; }

const char* datamunge_linalg_Tensor_dtype_name(const Tensor* t) {
  switch (t->dtype) {
    case DATAMUNGE_LINALG_TENSOR_FLOAT64: return "float64";
    case DATAMUNGE_LINALG_TENSOR_BOOL: return "bool";
    case DATAMUNGE_LINALG_TENSOR_STRING: return "string";
  }
  return "unknown";
}

double* datamunge_linalg_Tensor_f64_data(Tensor* t) {
  return t->dtype == DATAMUNGE_LINALG_TENSOR_FLOAT64 ? (double*)t->data : NULL;
}

uint8_t* datamunge_linalg_Tensor_bool_data(Tensor* t) {
  return t->dtype == DATAMUNGE_LINALG_TENSOR_BOOL ? (uint8_t*)t->data : NULL;
}

const void* datamunge_linalg_Tensor_numeric_data(const Tensor* t) {
  return t->dtype == DATAMUNGE_LINALG_TENSOR_STRING ? NULL : t->data;
}

/* ------------------------------------------------------------------ element access */

static datamunge_status flat_index(const Tensor* t, const size_t* index, size_t rank, size_t* flat) {
  if (rank != t->ndim)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor: index rank does not match tensor rank");
  size_t f = 0;
  for (size_t i = 0; i < rank; ++i) {
    if (index[i] >= t->shape[i]) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor: index out of range");
    f += index[i] * t->strides[i];
  }
  *flat = f;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_at_flat(const Tensor* t, size_t i, double* value) {
  if (i >= t->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::at_flat: index out of range");
  if (t->dtype == DATAMUNGE_LINALG_TENSOR_FLOAT64) {
    *value = ((const double*)t->data)[i];
    return DATAMUNGE_OK;
  }
  if (t->dtype == DATAMUNGE_LINALG_TENSOR_BOOL) {
    *value = ((const uint8_t*)t->data)[i] != 0 ? 1.0 : 0.0;
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor::at: tensor dtype is 'string' -- use string_at instead");
}

datamunge_status datamunge_linalg_Tensor_set_flat(Tensor* t, size_t i, double value) {
  if (i >= t->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::set_flat: index out of range");
  if (t->dtype == DATAMUNGE_LINALG_TENSOR_FLOAT64) {
    ((double*)t->data)[i] = value;
    return DATAMUNGE_OK;
  }
  if (t->dtype == DATAMUNGE_LINALG_TENSOR_BOOL) {
    ((uint8_t*)t->data)[i] = value != 0.0 ? 1 : 0;
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor::set: tensor dtype is 'string' -- use set_string instead");
}

datamunge_status datamunge_linalg_Tensor_string_at_flat(const Tensor* t, size_t i, datamunge_text* value) {
  if (i >= t->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::string_at_flat: index out of range");
  if (t->dtype != DATAMUNGE_LINALG_TENSOR_STRING)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor::string_at: tensor dtype is not 'string'");
  const tensor_string* s = (const tensor_string*)t->data + i;
  *value = datamunge_text_n(s->data ? s->data : "", s->size);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_set_string_flat(Tensor* t, size_t i, datamunge_text value) {
  if (i >= t->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::set_string_flat: index out of range");
  if (t->dtype != DATAMUNGE_LINALG_TENSOR_STRING)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor::set_string: tensor dtype is not 'string'");
  return set_string_value((tensor_string*)t->data + i, value);
}

datamunge_status datamunge_linalg_Tensor_at(const Tensor* t, const size_t* index, size_t rank, double* value) {
  size_t f = 0;
  DATAMUNGE_TRY(flat_index(t, index, rank, &f));
  return datamunge_linalg_Tensor_at_flat(t, f, value);
}

datamunge_status datamunge_linalg_Tensor_set(Tensor* t, const size_t* index, size_t rank, double value) {
  size_t f = 0;
  DATAMUNGE_TRY(flat_index(t, index, rank, &f));
  return datamunge_linalg_Tensor_set_flat(t, f, value);
}

datamunge_status datamunge_linalg_Tensor_string_at(const Tensor* t, const size_t* index, size_t rank,
                                                   datamunge_text* value) {
  size_t f = 0;
  DATAMUNGE_TRY(flat_index(t, index, rank, &f));
  return datamunge_linalg_Tensor_string_at_flat(t, f, value);
}

datamunge_status datamunge_linalg_Tensor_set_string(Tensor* t, const size_t* index, size_t rank,
                                                    datamunge_text value) {
  size_t f = 0;
  DATAMUNGE_TRY(flat_index(t, index, rank, &f));
  return datamunge_linalg_Tensor_set_string_flat(t, f, value);
}

/* ------------------------------------------------------------------ shape operations */

datamunge_status datamunge_linalg_Tensor_reshape(const Tensor* t, const size_t* shape, size_t ndim, Tensor** out) {
  *out = NULL;
  if (total_size(shape, ndim) != t->size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::reshape: total size mismatch");
  Tensor* r = NULL;
  DATAMUNGE_TRY(make(shape, ndim, t->dtype, &r));
  const datamunge_status s = copy_run(t->dtype, r->data, 0, t->data, 0, t->size);
  if (s != DATAMUNGE_OK) {
    datamunge_linalg_Tensor_free(r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_flatten(const Tensor* t, Tensor** out) {
  const size_t n = t->size;
  return datamunge_linalg_Tensor_reshape(t, &n, 1, out);
}

datamunge_status datamunge_linalg_Tensor_transpose(const Tensor* t, const size_t* permutation, size_t rank,
                                                   Tensor** out) {
  *out = NULL;
  const size_t nd = t->ndim;
  size_t* perm = (size_t*)datamunge_calloc(nd ? nd : 1, sizeof *perm);
  size_t* new_shape = (size_t*)datamunge_calloc(nd ? nd : 1, sizeof *new_shape);
  size_t* source_strides = (size_t*)datamunge_calloc(nd ? nd : 1, sizeof *source_strides);
  size_t* index = (size_t*)datamunge_calloc(nd ? nd : 1, sizeof *index);
  unsigned char* seen = (unsigned char*)datamunge_calloc(nd ? nd : 1, 1);
  datamunge_status status = DATAMUNGE_OK;
  Tensor* result = NULL;
  if (!perm || !new_shape || !source_strides || !index || !seen) {
    status = no_memory();
    goto done;
  }
  if (rank == 0) {
    for (size_t i = 0; i < nd; ++i) perm[i] = nd - 1 - i;
    rank = nd;
  } else {
    if (rank != nd) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "Tensor::transpose: permutation size does not match tensor rank");
      goto done;
    }
    memcpy(perm, permutation, nd * sizeof *perm);
  }
  {
    int identity = 1;
    for (size_t axis = 0; axis < nd && identity; ++axis) identity = perm[axis] == axis;
    if (identity) {
      status = datamunge_linalg_Tensor_clone(t, &result);
      goto done;
    }
  }
  for (size_t i = 0; i < nd; ++i) {
    if (perm[i] >= nd || seen[perm[i]]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::transpose: invalid permutation");
      goto done;
    }
    seen[perm[i]] = 1;
  }
  for (size_t i = 0; i < nd; ++i) new_shape[i] = t->shape[perm[i]];
  status = make(new_shape, nd, t->dtype, &result);
  if (status != DATAMUNGE_OK || t->size == 0) goto done;
  if (nd == 2 && perm[0] == 1 && t->shape[0] >= 64 && t->shape[1] >= 64 && t->size >= 32768 &&
      t->dtype == DATAMUNGE_LINALG_TENSOR_FLOAT64) {
    /* Bounded tiles reuse source cache lines, with contiguous output writes. */
    const double* source = (const double*)t->data;
    double* dest = (double*)result->data;
    const size_t tile_rows = 8, tile_cols = 32, rows = t->shape[0], cols = t->shape[1];
    for (size_t c0 = 0; c0 < cols; c0 += tile_cols)
      for (size_t r0 = 0; r0 < rows; r0 += tile_rows)
        for (size_t c = c0; c < (cols < c0 + tile_cols ? cols : c0 + tile_cols); ++c)
          for (size_t r = r0; r < (rows < r0 + tile_rows ? rows : r0 + tile_rows); ++r)
            dest[c * rows + r] = source[r * cols + c];
    goto done;
  }
  for (size_t i = 0; i < nd; ++i) source_strides[i] = t->strides[perm[i]];
  {
    const size_t inner = new_shape[nd - 1];
    size_t offset = 0;
    for (size_t base = 0; base < t->size; base += inner) {
      for (size_t j = 0; j < inner; ++j) {
        status = copy_element(t->dtype, result->data, base + j, t->data, offset + j * source_strides[nd - 1]);
        if (status != DATAMUNGE_OK) goto done;
      }
      for (size_t axis = nd - 1; axis-- > 0;) {
        if (++index[axis] < new_shape[axis]) {
          offset += source_strides[axis];
          break;
        }
        index[axis] = 0;
        offset -= (new_shape[axis] - 1) * source_strides[axis];
      }
    }
  }
done:
  datamunge_free(perm);
  datamunge_free(new_shape);
  datamunge_free(source_strides);
  datamunge_free(index);
  datamunge_free(seen);
  if (status != DATAMUNGE_OK) {
    datamunge_linalg_Tensor_free(result);
    return status;
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_squeeze(const Tensor* t, Tensor** out) {
  size_t* shape = (size_t*)datamunge_calloc(t->ndim ? t->ndim : 1, sizeof *shape);
  if (!shape) return no_memory();
  size_t n = 0;
  for (size_t i = 0; i < t->ndim; ++i)
    if (t->shape[i] != 1) shape[n++] = t->shape[i];
  const datamunge_status s = datamunge_linalg_Tensor_reshape(t, shape, n, out);
  datamunge_free(shape);
  return s;
}

datamunge_status datamunge_linalg_Tensor_squeeze_axis(const Tensor* t, size_t axis, Tensor** out) {
  *out = NULL;
  if (axis >= t->ndim) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::squeeze_axis: axis out of range");
  if (t->shape[axis] != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::squeeze_axis: dimension is not size 1");
  size_t* shape = (size_t*)datamunge_calloc(t->ndim, sizeof *shape);
  if (!shape) return no_memory();
  size_t n = 0;
  for (size_t i = 0; i < t->ndim; ++i)
    if (i != axis) shape[n++] = t->shape[i];
  const datamunge_status s = datamunge_linalg_Tensor_reshape(t, shape, n, out);
  datamunge_free(shape);
  return s;
}

datamunge_status datamunge_linalg_Tensor_expand_dims(const Tensor* t, size_t axis, Tensor** out) {
  *out = NULL;
  if (axis > t->ndim) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::expand_dims: axis out of range");
  size_t* shape = (size_t*)datamunge_calloc(t->ndim + 1, sizeof *shape);
  if (!shape) return no_memory();
  for (size_t i = 0, j = 0; i <= t->ndim; ++i) shape[i] = i == axis ? 1 : t->shape[j++];
  const datamunge_status s = datamunge_linalg_Tensor_reshape(t, shape, t->ndim + 1, out);
  datamunge_free(shape);
  return s;
}

/* A copy of t's shape with dimension axis replaced by len. */
static datamunge_status make_with_axis(const Tensor* t, size_t axis, size_t len, Tensor** out) {
  size_t* shape = (size_t*)datamunge_calloc(t->ndim, sizeof *shape);
  if (!shape) return no_memory();
  memcpy(shape, t->shape, t->ndim * sizeof *shape);
  shape[axis] = len;
  const datamunge_status s = make(shape, t->ndim, t->dtype, out);
  datamunge_free(shape);
  return s;
}

datamunge_status datamunge_linalg_Tensor_slice(const Tensor* t, size_t axis, size_t start, size_t stop, size_t step,
                                               Tensor** out) {
  *out = NULL;
  if (axis >= t->ndim) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::slice: axis out of range");
  if (step == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::slice: step must be nonzero");
  if (start > stop || stop > t->shape[axis])
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::slice: start/stop out of range");
  const size_t out_len = (stop - start + step - 1) / step;
  Tensor* r = NULL;
  DATAMUNGE_TRY(make_with_axis(t, axis, out_len, &r));
  if (r->size) {
    const size_t inner = t->strides[axis], outer = t->size / (t->shape[axis] * inner);
    for (size_t i = 0; i < outer; ++i)
      for (size_t j = 0; j < out_len; ++j) {
        const datamunge_status s = copy_run(t->dtype, r->data, (i * out_len + j) * inner, t->data,
                                            (i * t->shape[axis] + start + j * step) * inner, inner);
        if (s != DATAMUNGE_OK) {
          datamunge_linalg_Tensor_free(r);
          return s;
        }
      }
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_index_select(const Tensor* t, size_t axis, const size_t* indices,
                                                      size_t count, Tensor** out) {
  *out = NULL;
  if (axis >= t->ndim) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::index_select: axis out of range");
  for (size_t k = 0; k < count; ++k)
    if (indices[k] >= t->shape[axis])
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::index_select: index out of range");
  Tensor* r = NULL;
  DATAMUNGE_TRY(make_with_axis(t, axis, count, &r));
  if (r->size) {
    const size_t inner = t->strides[axis], outer = t->size / (t->shape[axis] * inner);
    for (size_t i = 0; i < outer; ++i)
      for (size_t j = 0; j < count; ++j) {
        const datamunge_status s = copy_run(t->dtype, r->data, (i * count + j) * inner, t->data,
                                            (i * t->shape[axis] + indices[j]) * inner, inner);
        if (s != DATAMUNGE_OK) {
          datamunge_linalg_Tensor_free(r);
          return s;
        }
      }
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_concatenate(const Tensor* const* tensors, size_t count, size_t axis,
                                                     Tensor** out) {
  *out = NULL;
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::concatenate: no tensors given");
  const Tensor* first = tensors[0];
  if (axis >= first->ndim) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::concatenate: axis out of range");
  size_t axis_total = 0;
  for (size_t k = 0; k < count; ++k) {
    const Tensor* t = tensors[k];
    if (t->ndim != first->ndim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::concatenate: rank mismatch");
    if (t->dtype != first->dtype)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::concatenate: dtype mismatch");
    for (size_t d = 0; d < first->ndim; ++d) {
      if (d == axis) continue;
      if (t->shape[d] != first->shape[d])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "Tensor::concatenate: shape mismatch on non-concatenation axis");
    }
    axis_total += t->shape[axis];
  }
  Tensor* r = NULL;
  DATAMUNGE_TRY(make_with_axis(first, axis, axis_total, &r));
  if (r->size) {
    const size_t inner = first->strides[axis], outer = r->size / (axis_total * inner);
    for (size_t i = 0; i < outer; ++i) {
      size_t offset = 0;
      for (size_t k = 0; k < count; ++k) {
        const size_t n = tensors[k]->shape[axis] * inner;
        const datamunge_status s =
            copy_run(first->dtype, r->data, i * axis_total * inner + offset, tensors[k]->data, i * n, n);
        if (s != DATAMUNGE_OK) {
          datamunge_linalg_Tensor_free(r);
          return s;
        }
        offset += n;
      }
    }
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_stack(const Tensor* const* tensors, size_t count, size_t axis,
                                               Tensor** out) {
  *out = NULL;
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::stack: no tensors given");
  Tensor** expanded = (Tensor**)datamunge_calloc(count, sizeof *expanded);
  if (!expanded) return no_memory();
  datamunge_status s = DATAMUNGE_OK;
  for (size_t k = 0; k < count && s == DATAMUNGE_OK; ++k)
    s = datamunge_linalg_Tensor_expand_dims(tensors[k], axis, &expanded[k]);
  if (s == DATAMUNGE_OK) s = datamunge_linalg_Tensor_concatenate((const Tensor* const*)expanded, count, axis, out);
  for (size_t k = 0; k < count; ++k) datamunge_linalg_Tensor_free(expanded[k]);
  datamunge_free(expanded);
  return s;
}

/* ------------------------------------------------------------------ broadcasting */

static datamunge_status broadcast_shape(const Tensor* a, const Tensor* b, size_t** shape, size_t* rank) {
  const size_t na = a->ndim, nb = b->ndim, n = na > nb ? na : nb;
  size_t* result = (size_t*)datamunge_calloc(n ? n : 1, sizeof *result);
  if (!result) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    const size_t da = i < na ? a->shape[na - 1 - i] : 1, db = i < nb ? b->shape[nb - 1 - i] : 1;
    if (da != db && da != 1 && db != 1) {
      datamunge_free(result);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor: shapes are not broadcastable");
    }
    result[n - 1 - i] = da == 1 ? db : da;
  }
  *shape = result;
  *rank = n;
  return DATAMUNGE_OK;
}

static int same_shape(const size_t* x, size_t nx, const size_t* y, size_t ny) {
  if (nx != ny) return 0;
  for (size_t i = 0; i < nx; ++i)
    if (x[i] != y[i]) return 0;
  return 1;
}

/* Pairs of source offsets for every output element, in row-major output order:
 * visit(ctx, out_index, a_offset, b_offset). Zero strides on expanded dimensions. */
typedef int (*pair_visitor)(void* ctx, size_t i, size_t ai, size_t bi);

static datamunge_status broadcast_pairs(const size_t* shape, size_t rank, const Tensor* a, const Tensor* b,
                                        size_t total, pair_visitor visit, void* ctx) {
  if (total == 0) return DATAMUNGE_OK;
  if (same_shape(a->shape, a->ndim, shape, rank) && same_shape(b->shape, b->ndim, shape, rank)) {
    for (size_t i = 0; i < total; ++i)
      if (!visit(ctx, i, i, i)) return DATAMUNGE_RUNTIME_ERROR;
    return DATAMUNGE_OK;
  }
  if (a->size == 1 && same_shape(b->shape, b->ndim, shape, rank)) {
    for (size_t i = 0; i < total; ++i)
      if (!visit(ctx, i, 0, i)) return DATAMUNGE_RUNTIME_ERROR;
    return DATAMUNGE_OK;
  }
  if (b->size == 1 && same_shape(a->shape, a->ndim, shape, rank)) {
    for (size_t i = 0; i < total; ++i)
      if (!visit(ctx, i, i, 0)) return DATAMUNGE_RUNTIME_ERROR;
    return DATAMUNGE_OK;
  }
  size_t* sa = (size_t*)datamunge_calloc(3 * rank, sizeof *sa);
  if (!sa) return no_memory();
  size_t *sb = sa + rank, *index = sb + rank;
  size_t as = 1, bs = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (i < a->ndim) {
      const size_t d = a->shape[a->ndim - 1 - i];
      sa[rank - 1 - i] = d == 1 ? 0 : as;
      as *= d;
    }
    if (i < b->ndim) {
      const size_t d = b->shape[b->ndim - 1 - i];
      sb[rank - 1 - i] = d == 1 ? 0 : bs;
      bs *= d;
    }
  }
  const size_t inner = shape[rank - 1];
  size_t ao = 0, bo = 0;
  for (size_t base = 0; base < total; base += inner) {
    for (size_t j = 0; j < inner; ++j)
      if (!visit(ctx, base + j, ao + j * sa[rank - 1], bo + j * sb[rank - 1])) {
        datamunge_free(sa);
        return DATAMUNGE_RUNTIME_ERROR;
      }
    for (size_t axis = rank - 1; axis-- > 0;) {
      if (++index[axis] < shape[axis]) {
        ao += sa[axis];
        bo += sb[axis];
        break;
      }
      index[axis] = 0;
      ao -= (shape[axis] - 1) * sa[axis];
      bo -= (shape[axis] - 1) * sb[axis];
    }
  }
  datamunge_free(sa);
  return DATAMUNGE_OK;
}

typedef struct {
  datamunge_linalg_TensorBinaryOp op;
  const double* x;
  const double* y;
  const tensor_string* xs;
  const tensor_string* ys;
  double* out;
  uint8_t* out_bool;
} binary_ctx;

static int visit_arith(void* p, size_t i, size_t ai, size_t bi) {
  binary_ctx* c = (binary_ctx*)p;
  const double x = c->x[ai], y = c->y[bi];
  switch (c->op) {
    case DATAMUNGE_LINALG_TENSOR_ADD: c->out[i] = x + y; break;
    case DATAMUNGE_LINALG_TENSOR_SUBTRACT: c->out[i] = x - y; break;
    case DATAMUNGE_LINALG_TENSOR_MULTIPLY: c->out[i] = x * y; break;
    case DATAMUNGE_LINALG_TENSOR_DIVIDE: c->out[i] = x / y; break;
    default: c->out[i] = pow(x, y); break;
  }
  return 1;
}

static int compare_result(datamunge_linalg_TensorBinaryOp op, int cmp_lt, int cmp_eq) {
  switch (op) {
    case DATAMUNGE_LINALG_TENSOR_EQUAL: return cmp_eq;
    case DATAMUNGE_LINALG_TENSOR_NOT_EQUAL: return !cmp_eq;
    case DATAMUNGE_LINALG_TENSOR_LESS: return cmp_lt;
    case DATAMUNGE_LINALG_TENSOR_LESS_EQUAL: return cmp_lt || cmp_eq;
    case DATAMUNGE_LINALG_TENSOR_GREATER: return !cmp_lt && !cmp_eq;
    default: return !cmp_lt;
  }
}

static int visit_compare(void* p, size_t i, size_t ai, size_t bi) {
  binary_ctx* c = (binary_ctx*)p;
  const double x = c->x[ai], y = c->y[bi];
  int r;
  /* Direct comparisons keep the IEEE semantics for NaN (all false except !=). */
  switch (c->op) {
    case DATAMUNGE_LINALG_TENSOR_EQUAL: r = x == y; break;
    case DATAMUNGE_LINALG_TENSOR_NOT_EQUAL: r = x != y; break;
    case DATAMUNGE_LINALG_TENSOR_LESS: r = x < y; break;
    case DATAMUNGE_LINALG_TENSOR_LESS_EQUAL: r = x <= y; break;
    case DATAMUNGE_LINALG_TENSOR_GREATER: r = x > y; break;
    default: r = x >= y; break;
  }
  c->out_bool[i] = (uint8_t)r;
  return 1;
}

static int visit_compare_strings(void* p, size_t i, size_t ai, size_t bi) {
  binary_ctx* c = (binary_ctx*)p;
  const tensor_string *x = c->xs + ai, *y = c->ys + bi;
  const size_t n = x->size < y->size ? x->size : y->size;
  int cmp = n ? memcmp(x->data, y->data, n) : 0;
  if (cmp == 0) cmp = x->size < y->size ? -1 : x->size > y->size;
  c->out_bool[i] = (uint8_t)compare_result(c->op, cmp < 0, cmp == 0);
  return 1;
}

static const char* binary_name(datamunge_linalg_TensorBinaryOp op) {
  static const char* const names[] = {"add",  "subtract",  "multiply",   "divide",  "power",        "equal",
                                      "not_equal", "less", "less_equal", "greater", "greater_equal"};
  return (unsigned)op < sizeof names / sizeof names[0] ? names[op] : "binary";
}

datamunge_status datamunge_linalg_Tensor_binary(const Tensor* a, const Tensor* b, datamunge_linalg_TensorBinaryOp op,
                                                Tensor** out) {
  *out = NULL;
  const int arithmetic = op <= DATAMUNGE_LINALG_TENSOR_POWER;
  const char* name = binary_name(op);
  if (arithmetic) {
    DATAMUNGE_TRY(require_numeric(a, name));
    DATAMUNGE_TRY(require_numeric(b, name));
  } else if (a->dtype != b->dtype) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::%s: dtype mismatch between operands", name);
  }
  size_t *shape = NULL, rank = 0;
  DATAMUNGE_TRY(broadcast_shape(a, b, &shape, &rank));
  Tensor* r = NULL;
  datamunge_status s =
      make(shape, rank, arithmetic ? DATAMUNGE_LINALG_TENSOR_FLOAT64 : DATAMUNGE_LINALG_TENSOR_BOOL, &r);
  double *xa = NULL, *xb = NULL;
  if (s == DATAMUNGE_OK) {
    binary_ctx c;
    memset(&c, 0, sizeof c);
    c.op = op;
    if (!arithmetic && a->dtype == DATAMUNGE_LINALG_TENSOR_STRING) {
      c.xs = (const tensor_string*)a->data;
      c.ys = (const tensor_string*)b->data;
      c.out_bool = (uint8_t*)r->data;
      s = broadcast_pairs(shape, rank, a, b, r->size, visit_compare_strings, &c);
    } else {
      c.x = numeric_buffer(a, &xa);
      c.y = numeric_buffer(b, &xb);
      if (!c.x || !c.y) {
        s = no_memory();
      } else if (arithmetic) {
        c.out = (double*)r->data;
        s = broadcast_pairs(shape, rank, a, b, r->size, visit_arith, &c);
      } else {
        c.out_bool = (uint8_t*)r->data;
        s = broadcast_pairs(shape, rank, a, b, r->size, visit_compare, &c);
      }
    }
  }
  datamunge_free(xa);
  datamunge_free(xb);
  datamunge_free(shape);
  if (s != DATAMUNGE_OK) {
    datamunge_linalg_Tensor_free(r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ unary */

datamunge_status datamunge_linalg_Tensor_unary(const Tensor* t, datamunge_linalg_TensorUnaryOp op, double scalar,
                                               Tensor** out) {
  *out = NULL;
  DATAMUNGE_TRY(require_numeric(t, "apply"));
  Tensor* r = NULL;
  DATAMUNGE_TRY(make(t->shape, t->ndim, DATAMUNGE_LINALG_TENSOR_FLOAT64, &r));
  double* dest = (double*)r->data;
  const int is_bool = t->dtype == DATAMUNGE_LINALG_TENSOR_BOOL;
  for (size_t i = 0; i < t->size; ++i) {
    const double x = is_bool ? (double)((const uint8_t*)t->data)[i] : ((const double*)t->data)[i];
    double y;
    switch (op) {
      case DATAMUNGE_LINALG_TENSOR_ADD_SCALAR: y = x + scalar; break;
      case DATAMUNGE_LINALG_TENSOR_SUBTRACT_SCALAR: y = x - scalar; break;
      case DATAMUNGE_LINALG_TENSOR_MULTIPLY_SCALAR: y = x * scalar; break;
      case DATAMUNGE_LINALG_TENSOR_DIVIDE_SCALAR: y = x / scalar; break;
      case DATAMUNGE_LINALG_TENSOR_POWER_SCALAR: y = pow(x, scalar); break;
      case DATAMUNGE_LINALG_TENSOR_NEGATE: y = -x; break;
      case DATAMUNGE_LINALG_TENSOR_ABS: y = fabs(x); break;
      case DATAMUNGE_LINALG_TENSOR_SQRT: y = sqrt(x); break;
      case DATAMUNGE_LINALG_TENSOR_EXP: y = exp(x); break;
      default: y = log(x); break;
    }
    dest[i] = y;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_apply(const Tensor* t, datamunge_linalg_TensorFn fn, void* userdata,
                                               Tensor** out) {
  *out = NULL;
  DATAMUNGE_TRY(require_numeric(t, "apply"));
  Tensor* r = NULL;
  DATAMUNGE_TRY(make(t->shape, t->ndim, DATAMUNGE_LINALG_TENSOR_FLOAT64, &r));
  double* dest = (double*)r->data;
  const int is_bool = t->dtype == DATAMUNGE_LINALG_TENSOR_BOOL;
  for (size_t i = 0; i < t->size; ++i) {
    const double x = is_bool ? (double)((const uint8_t*)t->data)[i] : ((const double*)t->data)[i];
    const datamunge_status s = fn(x, &dest[i], userdata);
    if (s != DATAMUNGE_OK) {
      datamunge_linalg_Tensor_free(r);
      return s;
    }
  }
  *out = r;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ reductions */

static const char* reduce_name(datamunge_linalg_TensorReduceOp op, int axis) {
  static const char* const names[] = {"sum", "mean", "max", "min", "prod", "argmax", "argmin", "all", "any"};
  static const char* const axis_names[] = {"sum_axis",    "mean_axis",   "max_axis", "min_axis", "prod_axis",
                                           "argmax_axis", "argmin_axis", "all_axis", "any_axis"};
  if ((unsigned)op >= sizeof names / sizeof names[0]) return "reduce";
  return axis ? axis_names[op] : names[op];
}

datamunge_status datamunge_linalg_Tensor_reduce(const Tensor* t, datamunge_linalg_TensorReduceOp op,
                                                double* result) {
  *result = 0;
  const char* name = reduce_name(op, 0);
  DATAMUNGE_TRY(require_numeric(t, name));
  const size_t n = t->size;
  const int empty_error = op == DATAMUNGE_LINALG_TENSOR_MEAN || op == DATAMUNGE_LINALG_TENSOR_MAX ||
                          op == DATAMUNGE_LINALG_TENSOR_MIN || op == DATAMUNGE_LINALG_TENSOR_ARGMAX ||
                          op == DATAMUNGE_LINALG_TENSOR_ARGMIN;
  if (empty_error && n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::%s: tensor is empty", name);
  double* scratch = NULL;
  const double* v = numeric_buffer(t, &scratch);
  if (!v) return no_memory();
  switch (op) {
    case DATAMUNGE_LINALG_TENSOR_SUM:
    case DATAMUNGE_LINALG_TENSOR_MEAN: {
      double s = 0.0;
      for (size_t i = 0; i < n; ++i) s += v[i];
      *result = op == DATAMUNGE_LINALG_TENSOR_MEAN ? s / (double)n : s;
      break;
    }
    case DATAMUNGE_LINALG_TENSOR_MAX: {
      double best = v[0];
      for (size_t i = 1; i < n; ++i) best = best < v[i] ? v[i] : best; /* std::max */
      *result = best;
      break;
    }
    case DATAMUNGE_LINALG_TENSOR_MIN: {
      double best = v[0];
      for (size_t i = 1; i < n; ++i) best = v[i] < best ? v[i] : best; /* std::min */
      *result = best;
      break;
    }
    case DATAMUNGE_LINALG_TENSOR_PROD: {
      double p = 1.0;
      for (size_t i = 0; i < n; ++i) p *= v[i];
      *result = p;
      break;
    }
    case DATAMUNGE_LINALG_TENSOR_ARGMAX:
    case DATAMUNGE_LINALG_TENSOR_ARGMIN: {
      size_t best = 0;
      for (size_t i = 1; i < n; ++i)
        if (op == DATAMUNGE_LINALG_TENSOR_ARGMAX ? v[i] > v[best] : v[i] < v[best]) best = i;
      *result = (double)best;
      break;
    }
    case DATAMUNGE_LINALG_TENSOR_ALL: {
      double r = 1;
      for (size_t i = 0; i < n; ++i)
        if (v[i] == 0) {
          r = 0;
          break;
        }
      *result = r;
      break;
    }
    case DATAMUNGE_LINALG_TENSOR_ANY: {
      double r = 0;
      for (size_t i = 0; i < n; ++i)
        if (v[i] != 0) {
          r = 1;
          break;
        }
      *result = r;
      break;
    }
  }
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_reduce_axis(const Tensor* t, datamunge_linalg_TensorReduceOp op, size_t axis,
                                                     int keepdims, Tensor** out) {
  *out = NULL;
  const char* name = reduce_name(op, 1);
  if (op == DATAMUNGE_LINALG_TENSOR_ALL || op == DATAMUNGE_LINALG_TENSOR_ANY)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::%s: unsupported axis reduction", name);
  DATAMUNGE_TRY(require_numeric(t, name));
  if (axis >= t->ndim) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::%s: axis out of range", name);
  const size_t axis_len = t->shape[axis];
  if (axis_len == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::%s: cannot reduce over empty axis", name);
  size_t* shape = (size_t*)datamunge_calloc(t->ndim, sizeof *shape);
  if (!shape) return no_memory();
  size_t rank = 0;
  for (size_t i = 0; i < t->ndim; ++i) {
    if (i == axis) {
      if (keepdims) shape[rank++] = 1;
    } else {
      shape[rank++] = t->shape[i];
    }
  }
  Tensor* r = NULL;
  datamunge_status s = make(shape, rank, DATAMUNGE_LINALG_TENSOR_FLOAT64, &r);
  datamunge_free(shape);
  DATAMUNGE_TRY(s);
  if (r->size) {
    double* scratch = NULL;
    const double* v = numeric_buffer(t, &scratch);
    if (!v) {
      datamunge_linalg_Tensor_free(r);
      return no_memory();
    }
    size_t inner = 1;
    for (size_t d = axis + 1; d < t->ndim; ++d) inner *= t->shape[d];
    double* result = (double*)r->data;
    for (size_t k = 0; k < r->size; ++k) {
      double acc = 0.0;
      size_t best_j = 0;
      switch (op) {
        case DATAMUNGE_LINALG_TENSOR_PROD: acc = 1.0; break;
        case DATAMUNGE_LINALG_TENSOR_MAX:
        case DATAMUNGE_LINALG_TENSOR_ARGMAX: acc = -HUGE_VAL; break;
        case DATAMUNGE_LINALG_TENSOR_MIN:
        case DATAMUNGE_LINALG_TENSOR_ARGMIN: acc = HUGE_VAL; break;
        default: break;
      }
      const size_t base = (k / inner) * axis_len * inner + k % inner;
      for (size_t j = 0; j < axis_len; ++j) {
        const double x = v[base + j * inner];
        switch (op) {
          case DATAMUNGE_LINALG_TENSOR_SUM:
          case DATAMUNGE_LINALG_TENSOR_MEAN: acc += x; break;
          case DATAMUNGE_LINALG_TENSOR_PROD: acc *= x; break;
          case DATAMUNGE_LINALG_TENSOR_MAX:
            if (x > acc) acc = x;
            break;
          case DATAMUNGE_LINALG_TENSOR_MIN:
            if (x < acc) acc = x;
            break;
          case DATAMUNGE_LINALG_TENSOR_ARGMAX:
            if (x > acc) {
              acc = x;
              best_j = j;
            }
            break;
          case DATAMUNGE_LINALG_TENSOR_ARGMIN:
            if (x < acc) {
              acc = x;
              best_j = j;
            }
            break;
          default: break;
        }
      }
      if (op == DATAMUNGE_LINALG_TENSOR_MEAN) acc /= (double)axis_len;
      if (op == DATAMUNGE_LINALG_TENSOR_ARGMAX || op == DATAMUNGE_LINALG_TENSOR_ARGMIN) acc = (double)best_j;
      result[k] = acc;
    }
    datamunge_free(scratch);
  }
  *out = r;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ linear algebra */

datamunge_status datamunge_linalg_Tensor_dot(const Tensor* a, const Tensor* b, double* result) {
  *result = 0;
  DATAMUNGE_TRY(require_numeric(a, "dot"));
  DATAMUNGE_TRY(require_numeric(b, "dot"));
  if (a->ndim != 1 || b->ndim != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::dot: both tensors must be 1-D (use matmul for 2-D)");
  if (a->shape[0] != b->shape[0]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::dot: length mismatch");
  double *sa = NULL, *sb = NULL;
  const double* x = numeric_buffer(a, &sa);
  const double* y = numeric_buffer(b, &sb);
  if (!x || !y) {
    datamunge_free(sa);
    datamunge_free(sb);
    return no_memory();
  }
  double s = 0.0;
  for (size_t i = 0; i < a->shape[0]; ++i) s += x[i] * y[i];
  datamunge_free(sa);
  datamunge_free(sb);
  *result = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_linalg_Tensor_outer(const Tensor* a, const Tensor* b, Tensor** out) {
  *out = NULL;
  DATAMUNGE_TRY(require_numeric(a, "outer"));
  DATAMUNGE_TRY(require_numeric(b, "outer"));
  if (a->ndim != 1 || b->ndim != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::outer: both tensors must be 1-D");
  const size_t m = a->shape[0], n = b->shape[0], shape[2] = {m, n};
  Tensor* r = NULL;
  DATAMUNGE_TRY(make(shape, 2, DATAMUNGE_LINALG_TENSOR_FLOAT64, &r));
  double *sa = NULL, *sb = NULL;
  const double* x = numeric_buffer(a, &sa);
  const double* y = numeric_buffer(b, &sb);
  if (!x || !y) {
    datamunge_free(sa);
    datamunge_free(sb);
    datamunge_linalg_Tensor_free(r);
    return no_memory();
  }
  double* values = (double*)r->data;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) values[i * n + j] = x[i] * y[j];
  datamunge_free(sa);
  datamunge_free(sb);
  *out = r;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ printing */

datamunge_status datamunge_linalg_Tensor_to_string(const Tensor* t, size_t max_elements, char** text) {
  datamunge_text_buffer b = {0};
  datamunge_text_appendf(&b, "Tensor(shape=[");
  for (size_t i = 0; i < t->ndim; ++i) datamunge_text_appendf(&b, i ? ", %zu" : "%zu", t->shape[i]);
  datamunge_text_appendf(&b, "], dtype=%s)\n", datamunge_linalg_Tensor_dtype_name(t));
  const size_t n = t->size < max_elements ? t->size : max_elements;
  for (size_t i = 0; i < n; ++i) {
    if (i) datamunge_text_appendf(&b, ", ");
    if (t->dtype == DATAMUNGE_LINALG_TENSOR_STRING) {
      const tensor_string* s = (const tensor_string*)t->data + i;
      datamunge_text_appendf(&b, "\"");
      datamunge_text_append(&b, datamunge_text_n(s->data, s->size));
      datamunge_text_appendf(&b, "\"");
    } else {
      double v = 0;
      (void)datamunge_linalg_Tensor_at_flat(t, i, &v);
      datamunge_text_appendf(&b, "%g", v);
    }
  }
  if (t->size > max_elements) datamunge_text_appendf(&b, ", ... (%zu more)", t->size - max_elements);
  return datamunge_text_take(&b, text);
}
