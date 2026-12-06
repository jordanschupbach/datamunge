/** @file params_test.c
 *  @brief Verify native initializer streams, QR constraints, and name lookup. */

#include <datamunge/nn/params.h>
#include <math.h>
#include <string.h>

#include "../check.h"

/** @brief Compare fan-scaled draws and state with the underlying sampler. */
static void initializer_draws(void) {
  const int64_t                shape[] = {2, 3, 4};
  const datamunge_nn_ShapeSpan dims    = {shape, 3};
  double                       in, out;
  CHECK_OK(datamunge_nn_initializer_fans(dims, &in, &out));
  CHECK(in == 6 && out == 8);
  CHECK_OK(datamunge_nn_initializer_fans((datamunge_nn_ShapeSpan){0}, &in, &out));
  CHECK(in == 1 && out == 1);
  datamunge_nn_Generator gen, reference;
  datamunge_nn_Generator_seed(&gen, 119);
  reference = gen;
  float got[24], want[24];
  CHECK_OK(datamunge_nn_initializer_fill(
      DATAMUNGE_NN_INIT_GLOROT_NORMAL, dims, DATAMUNGE_NN_FLOAT32, 0, 0, &gen, got));
  CHECK_OK(datamunge_nn_random_fill(
      &reference, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_NORMAL, 0, sqrt(2.0 / 14.0), want, 24));
  CHECK(memcmp(got, want, sizeof(got)) == 0);
  CHECK(datamunge_nn_Generator_normal(&gen) == datamunge_nn_Generator_normal(&reference));
  CHECK_STATUS(
      datamunge_nn_initializer_fill(
          DATAMUNGE_NN_INIT_HE_NORMAL, dims, DATAMUNGE_NN_INT64, 0, 0, &gen, got),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Verify tall and wide QR outputs and the exact Gaussian draw count. */
static void orthogonal_draws(void) {
  const int64_t          tall[] = {5, 2}, wide[] = {2, 5};
  datamunge_nn_Generator gen, reference;
  datamunge_nn_Generator_seed(&gen, 5);
  reference = gen;
  double q[10], w[10];
  CHECK_OK(datamunge_nn_initializer_orthogonal((datamunge_nn_ShapeSpan){tall, 2}, 2, &gen, q));
  for (int i = 0; i < 10; ++i)
    (void)datamunge_nn_Generator_normal(&reference);
  CHECK(datamunge_nn_Generator_normal(&gen) == datamunge_nn_Generator_normal(&reference));
  datamunge_nn_Generator_seed(&gen, 5);
  CHECK_OK(datamunge_nn_initializer_orthogonal((datamunge_nn_ShapeSpan){wide, 2}, 2, &gen, w));
  double first = 0, second = 0, cross = 0;
  for (size_t x = 0; x < 5; ++x) {
    CHECK(q[2 * x] == w[x] && q[2 * x + 1] == w[5 + x]);
    first += w[x] * w[x];
    second += w[5 + x] * w[5 + x];
    cross += w[x] * w[5 + x];
  }
  CHECK(fabs(first - 4) < 1e-12 && fabs(second - 4) < 1e-12 && fabs(cross) < 1e-12);
  const int64_t empty[] = {0, 1}, huge[] = {INT64_MAX, 1};
  reference = gen;
  CHECK_OK(datamunge_nn_initializer_orthogonal((datamunge_nn_ShapeSpan){empty, 2}, 2, &gen, NULL));
  CHECK_STATUS(
      datamunge_nn_initializer_orthogonal((datamunge_nn_ShapeSpan){huge, 2}, 2, &gen, w),
      DATAMUNGE_OVERFLOW);
  CHECK_STATUS(
      datamunge_nn_initializer_orthogonal((datamunge_nn_ShapeSpan){tall, 1}, 2, &gen, w),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(datamunge_nn_Generator_normal(&gen) == datamunge_nn_Generator_normal(&reference));
}

/** @brief Borrow a name stored in the text vector. */
static datamunge_text name_at(const void* user, size_t index) {
  return ((const datamunge_text*)user)[index];
}

/** @brief Check growth, binary names, and malformed table handling. */
static void parameter_index(void) {
  const datamunge_text names[] = {
      {NULL, 0}, {"layer/W", 7}, {"layer/W\0suffix", 14}, {"layer/b", 7}};
  size_t capacity = 0, buckets[64], index, slot;
  CHECK_OK(datamunge_nn_parameter_index_capacity(0, 16, &capacity));
  CHECK(capacity == 32);
  CHECK_OK(datamunge_nn_parameter_index_capacity(capacity, 17, &capacity));
  CHECK(capacity == 64);
  CHECK_STATUS(
      datamunge_nn_parameter_index_capacity(capacity, SIZE_MAX, &capacity), DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_nn_parameter_index_rebuild(buckets, capacity, 3, name_at, names));
  datamunge_nn_ParameterNames view = {buckets, capacity, 3, name_at, names};
  for (size_t i = 0; i < 3; ++i) {
    CHECK_OK(datamunge_nn_parameter_index_find(&view, names[i], &index, &slot));
    CHECK(index == i && buckets[slot] == index + 1);
  }
  CHECK_OK(datamunge_nn_parameter_index_find(&view, names[3], &index, &slot));
  CHECK(index == view.size && buckets[slot] == 0);
  buckets[slot] = ++view.size;
  CHECK_OK(datamunge_nn_parameter_index_find(&view, names[3], &index, NULL));
  CHECK(index == 3);
  buckets[slot] = view.size + 1;
  CHECK_STATUS(
      datamunge_nn_parameter_index_find(&view, names[3], &index, NULL), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Scratch data for verifying native parameter traversal. */
typedef struct ParameterFixture {
  size_t callbacks; /**< Number of successfully visited slices or pairs. */
  size_t total;     /**< Expected flat element count. */
  double values[3]; /**< One scalar followed by two vector elements. */
} ParameterFixture;

/** @brief Borrow a simulated Tensor shape. */
static datamunge_nn_ShapeSpan fixture_shape(const void* user, size_t index) {
  return ((const datamunge_nn_ShapeSpan*)user)[index];
}

/** @brief Record the flat length before any transfers take place. */
static datamunge_status prepare_fixture(void* user, size_t count) {
  ParameterFixture* fixture = user;
  fixture->total            = count;
  return DATAMUNGE_OK;
}

/** @brief Fill one slice using the supplied offset and length. */
static datamunge_status flat_fixture(void* user, size_t index, size_t offset, size_t count) {
  ParameterFixture* fixture = user;
  if (offset > 3 || count > 3 - offset)
    return DATAMUNGE_INVALID_ARGUMENT;
  for (size_t i = 0; i < count; ++i)
    fixture->values[offset + i] = (double)(index + 1);
  ++fixture->callbacks;
  return DATAMUNGE_OK;
}

/** @brief Verify index matching and the two interpolation weights. */
static datamunge_status
blend_fixture(void* user, size_t destination, size_t source, double tau, double remainder) {
  ParameterFixture* fixture = user;
  if (source >= 3 || destination != 2 - source || tau != 0.25 || remainder != 0.75)
    return DATAMUNGE_INVALID_ARGUMENT;
  ++fixture->callbacks;
  return DATAMUNGE_OK;
}

/** @brief Count callbacks from an archive that passed strict validation. */
static datamunge_status load_fixture(void* user, size_t index, datamunge_text name) {
  ParameterFixture* fixture = user;
  if (index != fixture->callbacks || !name.size)
    return DATAMUNGE_INVALID_ARGUMENT;
  ++fixture->callbacks;
  return DATAMUNGE_OK;
}

/** @brief Verify flat offsets and preflight for copies and strict checkpoints. */
static void parameter_bulk(void) {
  const datamunge_text         names[]      = {{"a", 1}, {"b", 1}, {"c", 1}};
  const datamunge_text         reversed[]   = {{"c", 1}, {"b", 1}, {"a", 1}};
  const datamunge_text         duplicates[] = {{"c", 1}, {"c", 1}, {"a", 1}};
  const int64_t                empty[] = {0}, pair[] = {2}, triple[] = {3};
  const datamunge_nn_ShapeSpan shapes[]          = {{NULL, 0}, {empty, 1}, {pair, 1}};
  const datamunge_nn_ShapeSpan reversed_shapes[] = {{pair, 1}, {empty, 1}, {NULL, 0}};
  const datamunge_nn_ShapeSpan wrong[]           = {{pair, 1}, {empty, 1}, {triple, 1}};
  size_t                       buckets[32];
  CHECK_OK(datamunge_nn_parameter_index_rebuild(buckets, 32, 3, name_at, names));
  const datamunge_nn_ParameterView target = {
      {buckets, 32, 3, name_at, names}, fixture_shape, shapes};
  datamunge_nn_ParameterView source = {
      {NULL, 0, 3, name_at, reversed}, fixture_shape, reversed_shapes};
  ParameterFixture fixture = {0};
  CHECK_OK(datamunge_nn_parameter_flat(&target, prepare_fixture, flat_fixture, &fixture));
  CHECK(fixture.total == 3 && fixture.callbacks == 3);
  CHECK(fixture.values[0] == 1 && fixture.values[1] == 3 && fixture.values[2] == 3);
  fixture.callbacks = 0;
  CHECK_OK(datamunge_nn_parameter_copy(&target, &source, 0.25, blend_fixture, &fixture));
  CHECK(fixture.callbacks == 3);
  fixture.callbacks = 0;
  source.tensors    = wrong;
  CHECK_STATUS(
      datamunge_nn_parameter_copy(&target, &source, 0.25, blend_fixture, &fixture),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(fixture.callbacks == 0);
  CHECK_STATUS(
      datamunge_nn_parameter_load(
          &target, &source, datamunge_text_of("test"), true, load_fixture, &fixture),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(fixture.callbacks == 0);
  source.tensors    = reversed_shapes;
  source.names.user = duplicates;
  CHECK_STATUS(
      datamunge_nn_parameter_load(
          &target, &source, datamunge_text_of("test"), true, load_fixture, &fixture),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(fixture.callbacks == 0);
  source.names.user = reversed;
  CHECK_OK(datamunge_nn_parameter_load(
      &target, &source, datamunge_text_of("test"), true, load_fixture, &fixture));
  CHECK(fixture.callbacks == 3);
}

int main(void) {
  initializer_draws();
  orthogonal_draws();
  parameter_index();
  parameter_bulk();
  return check_finish();
}
