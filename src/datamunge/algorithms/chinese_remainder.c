/** @file chinese_remainder.c
 *  @brief Generalized CRT by successive extended-gcd merges, with work limits and records. */
#include <datamunge/algorithms/chinese_remainder.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/wide_integer.h"

#include <string.h>

typedef datamunge_algorithms_crt_wide Wide;

static datamunge_status count(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "CRT: work counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

static datamunge_status validate(size_t residue_count, const int64_t* moduli, size_t modulus_count, size_t* checked) {
  if (residue_count != modulus_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chinese_remainder: remainders and moduli must have equal length");
  *checked = 0;
  for (size_t i = 0; i < modulus_count; ++i) {
    if (moduli[i] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chinese_remainder: every modulus must be strictly positive");
    DATAMUNGE_TRY(count(checked));
  }
  return DATAMUNGE_OK;
}

static int64_t normalize(Wide value, int64_t modulus) {
  const int64_t reduced = dm_i128_narrow(dm_i128_mod(value, dm_i128_word(modulus)));
  return reduced < 0 ? reduced + modulus : reduced;
}

typedef struct Context {
  datamunge_algorithms_CrtOptions options;
  datamunge_algorithms_CrtWork work;
} Context;

static datamunge_status begin_merge(Context* c) {
  if (c->options.max_merges && c->work.attempted_merges == c->options.max_merges)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CRT: attempted merge budget exhausted");
  return count(&c->work.attempted_merges);
}

static datamunge_status division(Context* c) {
  if (c->options.max_euclidean_steps && c->work.euclidean_steps == c->options.max_euclidean_steps)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CRT: Euclidean division budget exhausted");
  return count(&c->work.euclidean_steps);
}

static datamunge_status extended_gcd(int64_t a, int64_t b, Context* c, int64_t* gcd, Wide* first, Wide* second) {
  int64_t old_r = a, r = b;
  const Wide zero = dm_i128_word(0), one = dm_i128_word(1);
  Wide old_s = one, s = zero, old_t = zero, t = one;
  while (r) {
    DATAMUNGE_TRY(division(c));
    const Wide quotient = dm_i128_word(old_r / r);
    const int64_t remainder = old_r % r;
    old_r = r;
    r = remainder;
    Wide next = dm_i128_sub(old_s, dm_i128_mul(quotient, s));
    old_s = s;
    s = next;
    next = dm_i128_sub(old_t, dm_i128_mul(quotient, t));
    old_t = t;
    t = next;
  }
  *gcd = (int64_t)old_r;
  *first = old_s;
  *second = old_t;
  return DATAMUNGE_OK;
}

static datamunge_status merge(const datamunge_algorithms_CrtSolution* before, int64_t residue, int64_t modulus, size_t index,
                              Context* c, datamunge_algorithms_CrtMerge* step) {
  DATAMUNGE_TRY(begin_merge(c));
  memset(step, 0, sizeof *step);
  step->index = index;
  step->before = *before;
  step->input_remainder = residue;
  step->input_modulus = modulus;
  step->normalized_remainder = normalize(dm_i128_word(residue), modulus);
  step->difference = step->normalized_remainder - before->remainder;
  const size_t prior = c->work.euclidean_steps;
  DATAMUNGE_TRY(extended_gcd(before->modulus, modulus, c, &step->gcd, &step->bezout_first, &step->bezout_second));
  step->euclidean_steps = c->work.euclidean_steps - prior;
  step->reduced_modulus = modulus / step->gcd;
  if (step->difference % step->gcd) {
    step->status = DATAMUNGE_ALGORITHMS_CRT_INCONSISTENT;
    return DATAMUNGE_OK;
  }
  const int64_t reduced = step->reduced_modulus;
  step->correction_product = dm_i128_mul(dm_i128_word((step->difference / step->gcd) % reduced),
                  dm_i128_mod(step->bezout_first, dm_i128_word(reduced)));
  DATAMUNGE_TRY(count(&c->work.correction_products));
  step->multiplier = normalize(step->correction_product, reduced);
  step->candidate_modulus = dm_i128_mul(dm_i128_word(before->modulus), dm_i128_word(reduced));
  DATAMUNGE_TRY(count(&c->work.period_products));
  const Wide displaced = dm_i128_mul(dm_i128_word(before->modulus), dm_i128_word(step->multiplier));
  DATAMUNGE_TRY(count(&c->work.residue_products));
  step->candidate_remainder = dm_i128_mod(dm_i128_add(dm_i128_word(before->remainder), displaced), step->candidate_modulus);
  step->status = dm_i128_cmp(step->candidate_modulus, dm_i128_word(INT64_MAX)) > 0 ? DATAMUNGE_ALGORITHMS_CRT_OVERFLOW
                                                            : DATAMUNGE_ALGORITHMS_CRT_COMPLETE;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_CrtTrace_free(datamunge_algorithms_CrtTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

static datamunge_status run(const int64_t* residues, size_t residue_count, const int64_t* moduli, size_t modulus_count,
                            datamunge_algorithms_CrtOptions options, bool record, datamunge_algorithms_CrtTrace* out) {
  memset(out, 0, sizeof *out);
  Context c;
  memset(&c, 0, sizeof c);
  c.options = options;
  DATAMUNGE_TRY(validate(residue_count, moduli, modulus_count, &c.work.validated_moduli));
  datamunge_algorithms_CrtSolution accumulator = {true, 0, 1};
  size_t capacity = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < modulus_count; ++i) {
    datamunge_algorithms_CrtMerge step;
    if ((status = merge(&accumulator, residues[i], moduli[i], i, &c, &step)) != DATAMUNGE_OK) goto fail;
    if (record) {
      if (out->step_count == capacity) {
        size_t next = capacity ? capacity * 2 : 8;
        if (next > modulus_count) next = modulus_count;
        void* p = datamunge_realloc(out->steps, next * sizeof *out->steps);
        if (!p) {
          status = datamunge_error(DATAMUNGE_NO_MEMORY, "CRT: out of memory");
          goto fail;
        }
        out->steps = (datamunge_algorithms_CrtMerge*)p;
        capacity = next;
      }
      out->steps[out->step_count++] = step;
    }
    if (step.status != DATAMUNGE_ALGORITHMS_CRT_COMPLETE) {
      out->status = step.status;
      out->prefix = accumulator;
      out->work = c.work;
      if (step.status == DATAMUNGE_ALGORITHMS_CRT_INCONSISTENT) {
        out->has_solution = true;
        out->solution.solvable = false;
        out->solution.remainder = 0;
        out->solution.modulus = 0;
      }
      return DATAMUNGE_OK;
    }
    accumulator.solvable = true;
    accumulator.remainder = dm_i128_narrow(step.candidate_remainder);
    accumulator.modulus = dm_i128_narrow(step.candidate_modulus);
    if ((status = count(&c.work.completed_merges)) != DATAMUNGE_OK) goto fail;
  }
  out->status = DATAMUNGE_ALGORITHMS_CRT_COMPLETE;
  out->has_solution = true;
  out->solution = accumulator;
  out->prefix = accumulator;
  out->work = c.work;
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_CrtTrace_free(out);
  return status;
}

datamunge_status datamunge_algorithms_crt_normalize(int64_t value, int64_t modulus, int64_t* out) {
  if (modulus <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CRT: normalization modulus must be positive");
  *out = normalize(dm_i128_word(value), modulus);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_crt_residue_satisfies(int64_t candidate, const int64_t* remainders,
                                                            size_t remainder_count, const int64_t* moduli,
                                                            size_t modulus_count, bool* out) {
  size_t checked;
  DATAMUNGE_TRY(validate(remainder_count, moduli, modulus_count, &checked));
  *out = true;
  for (size_t i = 0; i < modulus_count; ++i)
    if (normalize(dm_i128_word(candidate), moduli[i]) != normalize(dm_i128_word(remainders[i]), moduli[i])) {
      *out = false;
      break;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chinese_remainder(const int64_t* remainders, size_t remainder_count,
                                                        const int64_t* moduli, size_t modulus_count,
                                                        datamunge_algorithms_CrtOptions options,
                                                        datamunge_algorithms_CrtSolution* out) {
  datamunge_algorithms_CrtTrace trace;
  DATAMUNGE_TRY(run(remainders, remainder_count, moduli, modulus_count, options, false, &trace));
  if (trace.status == DATAMUNGE_ALGORITHMS_CRT_OVERFLOW)
    return datamunge_error(DATAMUNGE_OVERFLOW, "chinese_remainder: compatible prefix period exceeds int64");
  *out = trace.solution;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chinese_remainder_trace(const int64_t* remainders, size_t remainder_count,
                                                              const int64_t* moduli, size_t modulus_count,
                                                              datamunge_algorithms_CrtOptions options,
                                                              datamunge_algorithms_CrtTrace* out) {
  return run(remainders, remainder_count, moduli, modulus_count, options, true, out);
}
