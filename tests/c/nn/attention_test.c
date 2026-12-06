/** @file attention_test.c
 *  @brief Direct tests of the packed CPU attention entry points. */

#include <datamunge/nn/attention.h>
#include <math.h>
#include <string.h>

#include "../check.h"

/** @brief Check strided mask/bias reads and a completely excluded query. */
static void masked_attention(void) {
  const double                        q[] = {0, 0}, k[] = {0, 0}, v[] = {2, 6};
  const double                        bias[]      = {0, log(2.0)};
  const unsigned char                 keep[]      = {1, 1, 0, 0};
  const int64_t                       keep_offset = 2;
  const datamunge_nn_AttentionProblem p           = {
                .batches     = 1,
                .queries     = 2,
                .keys        = 2,
                .key_width   = 1,
                .value_width = 1,
                .dtype       = DATAMUNGE_NN_FLOAT64,
                .scale       = 1,
                .query       = q,
                .key         = k,
                .value       = v,
                .bias        = {.data = bias, .query_stride = 0, .key_stride = 1},
                .keep = {.data = keep, .batch_offsets = &keep_offset, .query_stride = -2, .key_stride = 1}};
  double out[2], lse[2];
  CHECK_OK(datamunge_nn_attention_forward(&p, out, lse));
  CHECK(out[0] == 0 && lse[0] == INFINITY);
  CHECK(fabs(out[1] - 14.0 / 3) < 1e-14);
  CHECK(fabs(lse[1] - log(3.0)) < 1e-14);
  const double dy[] = {9, 3};
  double       dq[2], dk[2], dv[2];
  CHECK_OK(datamunge_nn_attention_backward(&p, out, lse, dy, dq, dk, dv));
  CHECK(dq[0] == 0 && dq[1] == 0 && dk[0] == 0 && dk[1] == 0);
  CHECK(fabs(dv[0] - 1) < 1e-14 && fabs(dv[1] - 2) < 1e-14);
}

/** @brief Preserve bottom-right causal alignment and support zero value width. */
static void zero_value_width(void) {
  const float                         q[] = {0, 0}, k[] = {0, 0, 0};
  const datamunge_nn_AttentionProblem p = {
      .batches     = 1,
      .queries     = 2,
      .keys        = 3,
      .key_width   = 1,
      .value_width = 0,
      .dtype       = DATAMUNGE_NN_FLOAT32,
      .scale       = 1,
      .query       = q,
      .key         = k,
      .causal      = true};
  float lse[2], dq[2], dk[3];
  CHECK_OK(datamunge_nn_attention_forward(&p, NULL, lse));
  CHECK(lse[0] == logf(2.0f) && lse[1] == logf(3.0f));
  CHECK_OK(datamunge_nn_attention_backward(&p, NULL, lse, NULL, dq, dk, NULL));
  CHECK(dq[0] == 0 && dq[1] == 0 && dk[0] == 0 && dk[1] == 0 && dk[2] == 0);
}

/** @brief Check empty keys and early detection of invalid or overflowing extents. */
static void empty_and_invalid(void) {
  const float                   q[] = {1, 2};
  datamunge_nn_AttentionProblem p   = {
        .batches     = 1,
        .queries     = 2,
        .keys        = 0,
        .key_width   = 1,
        .value_width = 1,
        .dtype       = DATAMUNGE_NN_FLOAT32,
        .scale       = 1,
        .query       = q,
        .causal      = true};
  float output[2], lse[2], dq[2];
  CHECK_OK(datamunge_nn_attention_forward(&p, output, lse));
  CHECK(output[0] == 0 && output[1] == 0 && lse[0] == INFINITY && lse[1] == INFINITY);
  CHECK_OK(datamunge_nn_attention_backward(&p, output, lse, output, dq, NULL, NULL));
  CHECK(dq[0] == 0 && dq[1] == 0);
  CHECK_STATUS(datamunge_nn_attention_forward(&p, output, NULL), DATAMUNGE_INVALID_ARGUMENT);
  p.key_width = 0;
  CHECK_STATUS(datamunge_nn_attention_forward(&p, output, lse), DATAMUNGE_INVALID_ARGUMENT);
  p.key_width = INT64_MAX;
  CHECK_STATUS(datamunge_nn_attention_forward(&p, output, lse), DATAMUNGE_OVERFLOW);
}

/** Exercise offset tables and both rotary pair layouts. */
static void position_tables(void) {
  double table[8], c[8], s[8], f[4];
  CHECK_OK(datamunge_nn_sinusoidal_encoding(2, 4, 10000, 1, table));
  CHECK(table[0] == sin(1) && table[1] == cos(1));
  CHECK(table[2] == sin(0.01) && table[3] == cos(0.01));
  CHECK(table[4] == sin(2) && table[5] == cos(2));
  CHECK_OK(datamunge_nn_sinusoidal_encoding(0, 4, 10000, INT64_MAX, NULL));
  CHECK_STATUS(datamunge_nn_sinusoidal_encoding(2, 4, 10000, INT64_MAX, table), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_sinusoidal_encoding(1, 3, 10000, 0, table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_sinusoidal_encoding(1, 4, INFINITY, 0, table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_rotary_frequencies(4, 10000, DATAMUNGE_NN_ROTARY_HALF_SPLIT, f));
  CHECK(f[0] == 1 && f[1] == 0.01 && f[2] == 1 && f[3] == 0.01);
  CHECK_OK(datamunge_nn_rotary_frequencies(4, 10000, DATAMUNGE_NN_ROTARY_INTERLEAVED, f));
  CHECK(f[0] == 1 && f[1] == 1 && f[2] == 0.01 && f[3] == 0.01);
  CHECK_OK(datamunge_nn_rotary_tables(2, 4, 10000, 1, DATAMUNGE_NN_ROTARY_HALF_SPLIT, c, s));
  CHECK(c[0] == cos(1) && c[1] == cos(0.01) && c[0] == c[2] && c[1] == c[3]);
  CHECK(s[4] == sin(2) && s[5] == sin(0.02) && s[4] == s[6] && s[5] == s[7]);
  CHECK_OK(datamunge_nn_rotary_tables(2, 4, 10000, 1, DATAMUNGE_NN_ROTARY_INTERLEAVED, c, s));
  CHECK(c[0] == c[1] && c[2] == c[3] && c[2] == cos(0.01));
  CHECK(s[4] == s[5] && s[6] == s[7] && s[6] == sin(0.02));
  CHECK_OK(datamunge_nn_rotary_tables(0, 4, 10000, 0, DATAMUNGE_NN_ROTARY_HALF_SPLIT, NULL, NULL));
  CHECK_STATUS(
      datamunge_nn_rotary_tables(2, 4, 10000, INT64_MAX, DATAMUNGE_NN_ROTARY_HALF_SPLIT, c, s),
      DATAMUNGE_OVERFLOW);
  CHECK_STATUS(
      datamunge_nn_rotary_frequencies(4, 10000, (datamunge_nn_RotaryLayout)25, f),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** Exercise bottom-right alignment, saturation, and empty positional bias dimensions. */
static void position_biases(void) {
  double  slopes[3], bias[12];
  int64_t buckets[12];
  CHECK_OK(datamunge_nn_alibi_slopes(3, slopes));
  CHECK(slopes[0] == 0.0625 && slopes[1] == 0.00390625 && slopes[2] == 0.25);
  CHECK_OK(datamunge_nn_alibi_bias(1, 3, 2, true, bias));
  CHECK(bias[0] == -1e9 && bias[1] == -1e9 && bias[2] == 0 && bias[3] == -1e9);
  CHECK(bias[4] == -slopes[1] && bias[5] == 0 && !signbit(bias[5]));
  CHECK_OK(datamunge_nn_alibi_bias(1, 3, 2, false, bias));
  CHECK(bias[0] == -slopes[1] && bias[1] == -2 * slopes[1] && bias[3] == -slopes[1]);
  CHECK_OK(datamunge_nn_alibi_bias(3, 0, 4, true, NULL));
  CHECK_STATUS(datamunge_nn_alibi_slopes(0, slopes), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_alibi_bias(3, INT64_MAX, 5, false, bias), DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_nn_relative_position_buckets(2, 4, true, 8, 3, buckets));
  CHECK(buckets[0] == 2 && buckets[1] == 1 && buckets[2] == 0 && buckets[3] == 5);
  CHECK(buckets[4] == 3 && buckets[5] == 2 && buckets[6] == 1 && buckets[7] == 0);
  CHECK_OK(datamunge_nn_relative_position_buckets(2, 4, false, 5, 3, buckets));
  CHECK(buckets[0] == 2 && buckets[1] == 1 && buckets[2] == 0 && buckets[3] == 0);
  CHECK(buckets[4] == 4 && buckets[5] == 2 && buckets[6] == 1 && buckets[7] == 0);
  CHECK_OK(datamunge_nn_relative_position_buckets(INT64_MAX, 0, true, 32, 128, NULL));
  CHECK_STATUS(
      datamunge_nn_relative_position_buckets(2, 4, true, 5, 10, buckets),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_relative_position_buckets(2, 4, false, 4, 2, buckets),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_relative_position_buckets(INT64_MAX, 4, true, 32, 128, buckets),
      DATAMUNGE_OVERFLOW);
}

/** @brief Check rectangular masks, reversed lengths, and pre-write validation. */
static void mask_builders(void) {
  const int64_t lengths[] = {-4, 1, 9};
  const int64_t valid[]   = {0, 1, 3};
  bool          keep[27]  = {false};
  CHECK_OK(datamunge_nn_causal_keep_mask(3, 2, keep));
  CHECK(!keep[0] && !keep[1] && keep[2] && !keep[3] && keep[4] && keep[5]);
  CHECK_OK(datamunge_nn_causal_keep_mask(0, 2, NULL));
  CHECK_STATUS(datamunge_nn_causal_keep_mask(-1, 2, keep), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_causal_keep_mask(INT64_MAX, 2, keep), DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_nn_padding_keep_mask(3, 3, lengths + 2, -1, keep));
  CHECK(keep[0] && keep[1] && keep[2] && keep[3] && !keep[4] && !keep[5]);
  CHECK(!keep[6] && !keep[7] && !keep[8]);
  CHECK_OK(datamunge_nn_padding_keep_mask(0, 3, NULL, 1, NULL));
  CHECK_STATUS(datamunge_nn_padding_keep_mask(3, 3, lengths, INT64_MAX, keep), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_padding_keep_mask(1, 3, NULL, 1, keep), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_causal_padding_keep_mask(3, 3, valid + 2, -1, keep));
  CHECK(keep[0] && !keep[1] && !keep[2] && keep[3] && keep[4] && !keep[5]);
  CHECK(keep[6] && keep[7] && keep[8] && keep[9] && !keep[10] && !keep[12]);
  CHECK(!keep[18] && !keep[26]);
  const int64_t invalid[] = {0, 4};
  CHECK_STATUS(
      datamunge_nn_causal_padding_keep_mask(2, 3, invalid, 1, keep), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(keep[0] && keep[8] && keep[9]);
  CHECK_STATUS(
      datamunge_nn_causal_padding_keep_mask(1, INT64_MAX, valid, 1, keep), DATAMUNGE_OVERFLOW);
}

/** @brief Check cache replacement, append sizing, and state validation. */
static void cache_plans(void) {
  const int64_t                      incoming_k[] = {2, 4, 3, 5}, incoming_v[] = {2, 4, 3, 7};
  const int64_t                      cached_k[] = {2, 4, 16, 5}, cached_v[] = {2, 4, 16, 7};
  const datamunge_nn_AttentionLayout k     = {{incoming_k, 4}, DATAMUNGE_NN_FLOAT32};
  const datamunge_nn_AttentionLayout v     = {{incoming_v, 4}, DATAMUNGE_NN_FLOAT32};
  datamunge_nn_KvCacheState          state = {
               .length   = 8,
               .buffered = true,
               .keys     = {{cached_k, 4}, DATAMUNGE_NN_FLOAT32},
               .values   = {{cached_v, 4}, DATAMUNGE_NN_FLOAT32}};
  datamunge_nn_KvCachePlan plan;
  CHECK_OK(datamunge_nn_kv_cache_plan(k, v, NULL, false, &plan));
  CHECK(plan.action == DATAMUNGE_NN_KV_GROW && plan.length == 3 && plan.capacity == 16);
  CHECK_OK(datamunge_nn_kv_cache_plan(k, v, NULL, true, &plan));
  CHECK(plan.action == DATAMUNGE_NN_KV_REPLACE && plan.length == 3 && plan.capacity == 3);
  CHECK_OK(datamunge_nn_kv_cache_plan(k, v, &state, false, &plan));
  CHECK(plan.action == DATAMUNGE_NN_KV_WRITE && plan.length == 11 && plan.capacity == 16);
  CHECK_OK(datamunge_nn_kv_cache_plan(k, v, &state, true, &plan));
  CHECK(plan.action == DATAMUNGE_NN_KV_CONCAT && plan.length == 11 && plan.capacity == 11);
  state.length = 15;
  CHECK_OK(datamunge_nn_kv_cache_plan(k, v, &state, false, &plan));
  CHECK(plan.action == DATAMUNGE_NN_KV_GROW && plan.length == 18 && plan.capacity == 32);
  state.values.dtype = DATAMUNGE_NN_FLOAT64;
  CHECK_STATUS(datamunge_nn_kv_cache_plan(k, v, &state, false, &plan), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(plan.action == DATAMUNGE_NN_KV_GROW && plan.length == 18 && plan.capacity == 32);
  const int64_t large_k[] = {2, 4, INT64_MAX, 5}, large_v[] = {2, 4, INT64_MAX, 7};
  state.keys.shape.dims   = large_k;
  state.values.shape.dims = large_v;
  state.values.dtype      = DATAMUNGE_NN_FLOAT32;
  state.length            = INT64_MAX;
  CHECK_STATUS(datamunge_nn_kv_cache_plan(k, v, &state, false, &plan), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_kv_cache_plan(k, v, NULL, false, NULL), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief A one-element Tensor backend and a verifier for a learned position request. */
typedef struct ScalarAttention {
  double slots[DATAMUNGE_NN_ATTN_SLOTS]; /**< Scalar inputs, results, and temporaries. */
  int    parameters;                     /**< Number of received parameter requests. */
} ScalarAttention;

/** @brief Evaluate native attention graph operations for a one-query, one-key problem. */
static datamunge_status scalar_attention(
    void*                      user,
    datamunge_nn_AttentionOp   op,
    datamunge_nn_AttentionSlot dest,
    datamunge_nn_AttentionSlot lhs,
    datamunge_nn_AttentionSlot rhs,
    double                     number) {
  ScalarAttention* work = user;
  double           a = work->slots[lhs], b = work->slots[rhs], result;
  switch (op) {
    case DATAMUNGE_NN_ATTN_MATMUL:
    case DATAMUNGE_NN_ATTN_MATMUL_TN:
    case DATAMUNGE_NN_ATTN_MATMUL_NT:
    case DATAMUNGE_NN_ATTN_MUL:
      result = a * b;
      break;
    case DATAMUNGE_NN_ATTN_SCALE:
      result = a * number;
      break;
    case DATAMUNGE_NN_ATTN_ADD:
      result = a + b;
      break;
    case DATAMUNGE_NN_ATTN_SUB:
      result = a - b;
      break;
    case DATAMUNGE_NN_ATTN_SUM_LAST:
    case DATAMUNGE_NN_ATTN_SUM_TO:
    case DATAMUNGE_NN_ATTN_KEEP_INPUT:
      result = a;
      break;
    case DATAMUNGE_NN_ATTN_ADDITIVE_SELECT:
      result = a ? 0 : number;
      break;
    case DATAMUNGE_NN_ATTN_SOFTMAX:
      result = 1;
      break;
    default:
      return DATAMUNGE_UNSUPPORTED;
  }
  work->slots[dest] = result;
  return DATAMUNGE_OK;
}

/** @brief Verify the shape, initializer, and name received by a learned-position callback. */
static datamunge_status scalar_parameter(void* user, const datamunge_nn_AttentionLayerStep* step) {
  ScalarAttention* work = user;
  if (step->op != DATAMUNGE_NN_ATTN_LAYER_PARAMETER || strcmp(step->suffix, "/pos") ||
      step->index != DATAMUNGE_NN_ATTN_LAYER_NORMAL || step->shape.rank != 2 ||
      step->shape.dims[0] != 12 || step->shape.dims[1] != 4)
    return DATAMUNGE_INVALID_ARGUMENT;
  ++work->parameters;
  work->slots[step->dest] = step->number;
  return DATAMUNGE_OK;
}

/** @brief Run materialized attention and its derivative through only the public C API. */
static void attention_formulas(void) {
  ScalarAttention work                     = {0};
  work.slots[DATAMUNGE_NN_ATTN_Q]          = 4;
  work.slots[DATAMUNGE_NN_ATTN_K]          = 5;
  work.slots[DATAMUNGE_NN_ATTN_V]          = 7;
  work.slots[DATAMUNGE_NN_ATTN_BIAS]       = -2;
  work.slots[DATAMUNGE_NN_ATTN_GO]         = 3;
  const datamunge_nn_AttentionBackend math = {.user = &work, .apply = scalar_attention};
  CHECK_OK(datamunge_nn_attention_plain_formula(&math, true, false, false, 0.25, 0));
  CHECK(work.slots[DATAMUNGE_NN_ATTN_WEIGHTS] == 1 && work.slots[DATAMUNGE_NN_ATTN_OUT] == 7);
  CHECK_OK(datamunge_nn_attention_backward_formula(
      &math, true, false, false, 0.25, true, true, true, true));
  CHECK(work.slots[DATAMUNGE_NN_ATTN_DQ] == 0 && work.slots[DATAMUNGE_NN_ATTN_DK] == 0);
  CHECK(work.slots[DATAMUNGE_NN_ATTN_DV] == 3 && work.slots[DATAMUNGE_NN_ATTN_DB] == 0);
  CHECK_STATUS(
      datamunge_nn_attention_plain_formula(NULL, false, false, false, 1, 0),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_attention_plain_formula(&math, false, true, false, 1, 0),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_attention_plain_formula(&math, false, false, false, 1, 0.5),
      DATAMUNGE_UNSUPPORTED);
  CHECK_OK(datamunge_nn_additive_mask_formula(&math, -17));
  CHECK(work.slots[DATAMUNGE_NN_ATTN_OUT] == -17);
  work.slots[DATAMUNGE_NN_ATTN_KEEP] = 1;
  CHECK_OK(datamunge_nn_additive_mask_formula(&math, -17));
  CHECK(work.slots[DATAMUNGE_NN_ATTN_OUT] == 0);
  const datamunge_nn_AttentionLayerBackend layer = {.math = math, .apply = scalar_parameter};
  CHECK_OK(datamunge_nn_learned_position_formula(&layer, 12, 4, 0.25));
  CHECK(work.parameters == 1 && work.slots[DATAMUNGE_NN_ATTN_OUT] == 0.25);
  CHECK_STATUS(
      datamunge_nn_learned_position_formula(&layer, 12, 3, 0.25), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(work.parameters == 1);
}

int main(void) {
  masked_attention();
  zero_value_width();
  empty_and_invalid();
  position_tables();
  position_biases();
  mask_builders();
  cache_plans();
  attention_formulas();
  return check_finish();
}
