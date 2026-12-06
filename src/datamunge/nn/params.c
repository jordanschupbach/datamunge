/** @file params.c
 *  @brief Native initializer recipes and the Gaussian QR initializer. */

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/nn/dtype.h>
#include <datamunge/nn/params.h>
#include <math.h>
#include <string.h>

#include "params_impl.h"
#include "random_impl.h"
#include "shape_impl.h"

datamunge_status
datamunge_nn_initializer_fans(datamunge_nn_ShapeSpan shape, double* in, double* out) {
  if (!in || !out || (shape.rank && !shape.dims))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "initializer: missing fan buffers");
  double       receptive = 1;
  const size_t leading   = shape.rank >= 2 ? shape.rank - 2 : 0;
  for (size_t axis = 0; axis < leading; ++axis)
    receptive *= (double)shape.dims[axis];
  *in  = shape.rank ? receptive * (double)shape.dims[leading] : 1.0;
  *out = shape.rank ? receptive * (double)shape.dims[shape.rank - 1] : 1.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_initializer_fill(
    datamunge_nn_InitializerKind kind,
    datamunge_nn_ShapeSpan       shape,
    int                          dtype,
    double                       first,
    double                       second,
    datamunge_nn_Generator*      generator,
    void*                        output) {
  if (!datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "random: expected a float tensor, got %s",
        datamunge_nn_dtype_name(dtype));
  int64_t count;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape.dims, shape.rank, &count));
  if ((uint64_t)count > SIZE_MAX / datamunge_nn_dtype_size(dtype))
    return datamunge_error(DATAMUNGE_OVERFLOW, "initializer: packed weight size overflow");
  if (kind < DATAMUNGE_NN_INIT_UNIFORM || kind > DATAMUNGE_NN_INIT_LECUN_NORMAL)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "initializer: unknown distribution");
  int distribution = kind;
  if (kind >= DATAMUNGE_NN_INIT_GLOROT_UNIFORM) {
    double in, out;
    DATAMUNGE_TRY(datamunge_nn_initializer_fans(shape, &in, &out));
    switch (kind) {
      case DATAMUNGE_NN_INIT_GLOROT_UNIFORM:
        second = sqrt(6.0 / (in + out));
        break;
      case DATAMUNGE_NN_INIT_GLOROT_NORMAL:
        second = sqrt(2.0 / (in + out));
        break;
      case DATAMUNGE_NN_INIT_HE_UNIFORM:
        second = sqrt(6.0 / in);
        break;
      case DATAMUNGE_NN_INIT_HE_NORMAL:
        second = sqrt(2.0 / in);
        break;
      case DATAMUNGE_NN_INIT_LECUN_UNIFORM:
        second = sqrt(3.0 / in);
        break;
      case DATAMUNGE_NN_INIT_LECUN_NORMAL:
        second = sqrt(1.0 / in);
        break;
      default:
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "initializer: unknown scaling");
    }
    const bool normal = (kind - DATAMUNGE_NN_INIT_GLOROT_UNIFORM) % 2 != 0;
    distribution      = normal ? DATAMUNGE_NN_NORMAL : DATAMUNGE_NN_UNIFORM;
    first             = normal ? 0.0 : -second;
  }
  return datamunge_nn_random_fill(
      generator,
      dtype,
      (datamunge_nn_RandomDistribution)distribution,
      first,
      second,
      output,
      (size_t)count);
}

datamunge_status datamunge_nn_initializer_orthogonal_size(
    datamunge_nn_ShapeSpan shape,
    int64_t*               count) {
  if (shape.rank < 2) {
    datamunge_text_buffer message = {0};
    datamunge_text_append(
        &message, datamunge_text_of("orthogonal initializer needs rank >= 2, got "));
    datamunge_nn_shape_append_text(&message, shape);
    return datamunge_nn_shape_message(&message);
  }
  const datamunge_status status = datamunge_nn_shape_numel(shape.dims, shape.rank, count);
  if (status == DATAMUNGE_INVALID_ARGUMENT && shape.dims) {
    datamunge_text_buffer message = {0};
    datamunge_text_append(&message, datamunge_text_of("negative dimension in shape "));
    datamunge_nn_shape_append_text(&message, shape);
    return datamunge_nn_shape_message(&message);
  }
  return status;
}

datamunge_status datamunge_nn_initializer_orthogonal(
    datamunge_nn_ShapeSpan  shape,
    double                  gain,
    datamunge_nn_Generator* generator,
    double*                 output) {
  int64_t count;
  DATAMUNGE_TRY(datamunge_nn_initializer_orthogonal_size(shape, &count));
  if (!generator || (count && !output))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "orthogonal initializer: missing generator or output");
  if (!count)
    return DATAMUNGE_OK;
  const uint64_t cols = (uint64_t)shape.dims[shape.rank - 1], rows = (uint64_t)count / cols;
  const bool     tall = rows >= cols;
  const uint64_t m = tall ? rows : cols, n = tall ? cols : rows;
  const size_t   max_elements = PTRDIFF_MAX / sizeof(double);
  if ((uint64_t)count > max_elements / 2 || m > (max_elements - 2 * (uint64_t)count) / m)
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "orthogonal initializer: QR workspace size overflow");
  const size_t a_count = (size_t)count, q_count = (size_t)(m * m);
  double*      a = datamunge_alloc((2 * a_count + q_count) * sizeof(double));
  if (!a)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "orthogonal initializer: allocating QR workspace");
  double* r = a + a_count;
  double* q = r + a_count;
  for (size_t i = 0; i < a_count; ++i)
    a[i] = datamunge_nn_normal_inline(generator);
  const datamunge_status status = datamunge_linalg_qr_f64(
      datamunge_cmat_f64_of(a, (size_t)m, (size_t)n),
      datamunge_mat_f64_of(q, (size_t)m, (size_t)m),
      datamunge_mat_f64_of(r, (size_t)m, (size_t)n));
  if (status == DATAMUNGE_OK) {
    for (size_t j = 0; j < (size_t)n; ++j) {
      const double sign = r[j * (size_t)n + j] < 0 ? -1.0 : 1.0;
      for (size_t i = 0; i < (size_t)m; ++i) {
        const size_t at = tall ? i * (size_t)cols + j : j * (size_t)cols + i;
        output[at]      = gain * sign * q[i * (size_t)m + j];
      }
    }
  }
  datamunge_free(a);
  return status;
}

/** @brief Check that the bucket count permits mask-based open addressing. */
static bool parameter_capacity_valid(size_t capacity) {
  return capacity <= SIZE_MAX / sizeof(size_t) && (capacity & (capacity - 1)) == 0;
}

datamunge_status
datamunge_nn_parameter_index_capacity(size_t current, size_t size, size_t* capacity) {
  if (!capacity || !parameter_capacity_valid(current))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: invalid index capacity");
  size_t next = current ? current : 32;
  while (size > next / 2) {
    if (next > SIZE_MAX / sizeof(size_t) / 2)
      return datamunge_error(DATAMUNGE_OVERFLOW, "ParameterStore: index capacity overflow");
    next *= 2;
  }
  *capacity = next;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_parameter_index_rebuild(
    size_t*                      buckets,
    size_t                       capacity,
    size_t                       size,
    datamunge_nn_ParameterNameAt name_at,
    const void*                  user) {
  if (!parameter_capacity_valid(capacity) || size > capacity / 2 || (capacity && !buckets) ||
      (size && !name_at))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: invalid name index");
  if (capacity)
    memset(buckets, 0, capacity * sizeof(*buckets));
  for (size_t index = 0; index < size; ++index) {
    const datamunge_text name = name_at(user, index);
    if (name.size && !name.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: missing name bytes");
    size_t bucket = datamunge_nn_parameter_bucket(name, capacity);
    while (buckets[bucket])
      bucket = (bucket + 1) & (capacity - 1);
    buckets[bucket] = index + 1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_parameter_index_find(
    const datamunge_nn_ParameterNames* names,
    datamunge_text                     key,
    size_t*                            index,
    size_t*                            bucket) {
  if (!names || !index || (key.size && !key.data) || !parameter_capacity_valid(names->capacity) ||
      names->size > names->capacity / 2 || (names->capacity && !names->buckets) ||
      (names->size && !names->name_at))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: invalid name index");
  return datamunge_nn_parameter_probe(*names, key, index, bucket, true);
}

/** @brief Return an error built from the operation, name and optional shape text. */
static datamunge_status parameter_message(datamunge_status code, datamunge_text_buffer* text) {
  const datamunge_status status =
      text->failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "ParameterStore: allocating diagnostic")
                   : datamunge_error(code, "%s", text->data);
  datamunge_text_buffer_free(text);
  return status;
}

/** @brief Append common error wording surrounding a length-delimited name. */
static void parameter_name_message(
    datamunge_text_buffer* text,
    const char*            prefix,
    datamunge_text         name,
    const char*            suffix) {
  datamunge_text_append(text, datamunge_text_of(prefix));
  datamunge_text_append(text, name);
  datamunge_text_append(text, datamunge_text_of(suffix));
}

datamunge_status datamunge_nn_parameter_shape_error(
    datamunge_nn_ParameterShapeError kind,
    datamunge_text                   name,
    datamunge_nn_ShapeSpan           actual,
    datamunge_nn_ShapeSpan           expected) {
  datamunge_text_buffer text = {0};
  const char*           second;
  switch (kind) {
    case DATAMUNGE_NN_PARAM_LOOKUP:
      parameter_name_message(&text, "ParameterStore: parameter '", name, "' has shape ");
      second = ", requested ";
      break;
    case DATAMUNGE_NN_PARAM_INITIALIZE:
      parameter_name_message(&text, "ParameterStore: initializer for '", name, "' returned shape ");
      second = ", expected ";
      break;
    case DATAMUNGE_NN_PARAM_SET:
      parameter_name_message(&text, "ParameterStore::set: '", name, "' has shape ");
      second = ", value has ";
      break;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: unknown shape check");
  }
  datamunge_nn_shape_append_text(&text, actual);
  datamunge_text_append(&text, datamunge_text_of(second));
  datamunge_nn_shape_append_text(&text, expected);
  return parameter_message(
      kind == DATAMUNGE_NN_PARAM_INITIALIZE ? DATAMUNGE_LOGIC_ERROR : DATAMUNGE_INVALID_ARGUMENT,
      &text);
}

datamunge_status datamunge_nn_parameter_missing(datamunge_text name) {
  datamunge_text_buffer text = {0};
  parameter_name_message(&text, "ParameterStore: no parameter named '", name, "'");
  return parameter_message(DATAMUNGE_OUT_OF_RANGE, &text);
}

datamunge_status datamunge_nn_parameter_check_flat(size_t supplied, size_t expected) {
  if (supplied != expected)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "unflatten: got %zu values for %zu parameters",
        supplied,
        expected);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_parameter_seed(uint64_t seed, int dtype, uint64_t* derived) {
  if (!datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: parameters must be float");
  *derived = seed * 1000 + 1;
  return DATAMUNGE_OK;
}

/** @brief Borrow one name and validate its byte span. */
static datamunge_status
parameter_name(const datamunge_nn_ParameterNames* names, size_t index, datamunge_text* name) {
  *name = names->name_at(names->user, index);
  if (name->size && !name->data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: missing name bytes");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_parameter_visit(
    const datamunge_nn_ParameterNames* names,
    datamunge_nn_ParameterVisitor      visit,
    void*                              user) {
  if (!names || (names->size && (!names->name_at || !visit)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: missing name visitor");
  for (size_t index = 0; index < names->size; ++index) {
    datamunge_text name;
    DATAMUNGE_TRY(parameter_name(names, index, &name));
    DATAMUNGE_TRY(visit(user, index, name));
  }
  return DATAMUNGE_OK;
}

/** @brief Read the scalar count of a single borrowed parameter shape. */
static datamunge_status
parameter_elements(const datamunge_nn_ParameterView* store, size_t index, int64_t* count) {
  const datamunge_nn_ShapeSpan shape = store->shape_at(store->tensors, index);
  return datamunge_nn_shape_numel(shape.dims, shape.rank, count);
}

datamunge_status datamunge_nn_parameter_count(
    const datamunge_nn_ParameterView* store,
    size_t*                           count) {
  if (!store || !count || (store->names.size && !store->shape_at))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: missing shape view");
  return datamunge_nn_parameter_count_inline(store, count, true);
}

datamunge_status datamunge_nn_parameter_flat(
    const datamunge_nn_ParameterView* store,
    datamunge_nn_ParameterFlatPrepare prepare,
    datamunge_nn_ParameterFlatBlock   block,
    void*                             user) {
  if (!store || (store->names.size && (!prepare || !block)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: missing flat callbacks");
  size_t total;
  DATAMUNGE_TRY(datamunge_nn_parameter_count(store, &total));
  if (prepare)
    DATAMUNGE_TRY(prepare(user, total));
  size_t offset = 0;
  for (size_t index = 0; index < store->names.size; ++index) {
    int64_t elements;
    DATAMUNGE_TRY(parameter_elements(store, index, &elements));
    if ((uint64_t)elements > total - offset)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: flat shape changed");
    DATAMUNGE_TRY(block(user, index, offset, (size_t)elements));
    offset += (size_t)elements;
  }
  if (offset != total)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: flat shape changed");
  return DATAMUNGE_OK;
}

/** @brief Compare rank and extents without evaluating tensor values. */
static bool parameter_same_shape(datamunge_nn_ShapeSpan a, datamunge_nn_ShapeSpan b) {
  return a.rank == b.rank &&
         (!a.rank || (a.dims && b.dims && a.rank <= SIZE_MAX / sizeof(*a.dims) &&
                      memcmp(a.dims, b.dims, a.rank * sizeof(*a.dims)) == 0));
}

/** @brief Match one source name and shape to the corresponding destination slot. */
static datamunge_status parameter_copy_match(
    const datamunge_nn_ParameterView* destination,
    const datamunge_nn_ParameterView* source,
    size_t                            index,
    size_t*                           match) {
  datamunge_text name;
  DATAMUNGE_TRY(parameter_name(&source->names, index, &name));
  DATAMUNGE_TRY(datamunge_nn_parameter_index_find(&destination->names, name, match, NULL));
  const bool present = *match != destination->names.size;
  if (present && parameter_same_shape(
                     destination->shape_at(destination->tensors, *match),
                     source->shape_at(source->tensors, index)))
    return DATAMUNGE_OK;
  datamunge_text_buffer text = {0};
  parameter_name_message(
      &text, "copy_from: parameter '", name, present ? "' shapes differ" : "' is missing here");
  return parameter_message(DATAMUNGE_INVALID_ARGUMENT, &text);
}

datamunge_status datamunge_nn_parameter_copy(
    const datamunge_nn_ParameterView* destination,
    const datamunge_nn_ParameterView* source,
    double                            tau,
    datamunge_nn_ParameterBlend       blend,
    void*                             user) {
  if (!(tau >= 0 && tau <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copy_from: tau must be in [0, 1]");
  if (!destination || !source ||
      (source->names.size && (!source->names.name_at || !source->shape_at ||
                              (destination->names.size && !destination->shape_at) || !blend)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copy_from: missing parameter callbacks");
  const size_t count = source->names.size;
  size_t       local[64];
  if (count > SIZE_MAX / sizeof(*local))
    return datamunge_error(DATAMUNGE_OVERFLOW, "copy_from: parameter index overflow");
  size_t* matches =
      count <= sizeof(local) / sizeof(*local) ? local : datamunge_alloc(count * sizeof(*matches));
  if (!matches)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "copy_from: allocating matched parameter indices");
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i)
    status = parameter_copy_match(destination, source, i, &matches[i]);
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i)
    status = blend(user, matches[i], i, tau, 1.0 - tau);
  if (matches != local)
    datamunge_free(matches);
  return status;
}

/** @brief Verify strict archive names and uniqueness before comparing any shape. */
static datamunge_status parameter_load_names(
    const datamunge_nn_ParameterView* destination,
    const datamunge_nn_ParameterView* archive,
    bool*                             seen) {
  for (size_t i = 0; i < archive->names.size; ++i) {
    datamunge_text name;
    size_t         match;
    DATAMUNGE_TRY(parameter_name(&archive->names, i, &name));
    DATAMUNGE_TRY(datamunge_nn_parameter_index_find(&destination->names, name, &match, NULL));
    if (match == destination->names.size || seen[match]) {
      datamunge_text_buffer text   = {0};
      const char*           prefix = match == destination->names.size
                                         ? "ParameterStore::load: unexpected array '"
                                         : "ParameterStore::load: duplicate array '";
      parameter_name_message(&text, prefix, name, "'");
      return parameter_message(DATAMUNGE_INVALID_ARGUMENT, &text);
    }
    seen[match] = true;
  }
  return DATAMUNGE_OK;
}

/** @brief Check each strict checkpoint's shape using the in-place replacement diagnostic. */
static datamunge_status parameter_load_shapes(
    const datamunge_nn_ParameterView* destination,
    const datamunge_nn_ParameterView* archive) {
  for (size_t i = 0; i < archive->names.size; ++i) {
    datamunge_text name;
    size_t         match;
    DATAMUNGE_TRY(parameter_name(&archive->names, i, &name));
    DATAMUNGE_TRY(datamunge_nn_parameter_index_find(&destination->names, name, &match, NULL));
    if (match == destination->names.size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore::load: store changed");
    const datamunge_nn_ShapeSpan actual   = destination->shape_at(destination->tensors, match);
    const datamunge_nn_ShapeSpan expected = archive->shape_at(archive->tensors, i);
    if (!parameter_same_shape(actual, expected))
      return datamunge_nn_parameter_shape_error(DATAMUNGE_NN_PARAM_SET, name, actual, expected);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_parameter_load(
    const datamunge_nn_ParameterView* destination,
    const datamunge_nn_ParameterView* archive,
    datamunge_text                    path,
    bool                              strict,
    datamunge_nn_ParameterVisitor     update,
    void*                             user) {
  if (!archive || (strict && !destination) ||
      (archive->names.size && (!archive->names.name_at || !update)) || (path.size && !path.data))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ParameterStore::load: missing archive callbacks");
  if (strict) {
    const size_t count = archive->names.size;
    if (count != destination->names.size) {
      datamunge_text_buffer text = {0};
      parameter_name_message(&text, "ParameterStore::load: '", path, "' has ");
      datamunge_text_appendf(
          &text, "%zu arrays, the store has %zu parameters", count, destination->names.size);
      return parameter_message(DATAMUNGE_INVALID_ARGUMENT, &text);
    }
    if (count && (!destination->shape_at || !archive->shape_at))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "ParameterStore::load: missing shape callbacks");
    bool  local[64] = {false};
    bool* seen =
        count <= sizeof(local) / sizeof(*local) ? local : datamunge_calloc(count, sizeof(*seen));
    if (!seen)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "ParameterStore::load: checking archive names");
    const datamunge_status status = parameter_load_names(destination, archive, seen);
    if (seen != local)
      datamunge_free(seen);
    DATAMUNGE_TRY(status);
    DATAMUNGE_TRY(parameter_load_shapes(destination, archive));
  }
  return datamunge_nn_parameter_visit(&archive->names, update, user);
}
