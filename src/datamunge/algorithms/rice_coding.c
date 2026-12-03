/** @file rice_coding.c
 *  @brief Rice adapters over one Golomb execution and finite length studies (rice_coding.h). */
#include <datamunge/algorithms/rice_coding.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

datamunge_status datamunge_algorithms_rice_encode_trace(const uint64_t* values, size_t count, int k, size_t cap,
                                                        datamunge_algorithms_GolombTrace* out) {
  int parameter = 0;
  size_t size = 0;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(datamunge_algorithms_golomb_rice_parameter(k, &parameter));
  DATAMUNGE_TRY(datamunge_algorithms_golomb_total(values, count, parameter, &size));
  if (cap && size > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Rice: emitted bit policy");
  return datamunge_algorithms_golomb_encode_trace(values, count, parameter, 0, out);
}

datamunge_status datamunge_algorithms_rice_decode_trace(const unsigned char* bits, size_t bit_count, int k, int count,
                                                        size_t cap, datamunge_algorithms_GolombTrace* out) {
  int parameter = 0;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(datamunge_algorithms_golomb_rice_parameter(k, &parameter));
  if (cap && bit_count > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Rice: complete input bit policy");
  DATAMUNGE_TRY(datamunge_algorithms_golomb_decode_trace(bits, bit_count, parameter, count, 0, out));
  if (out->word_count != (size_t)count) {
    datamunge_algorithms_GolombTrace_free(out);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rice: missing requested complete words");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rice_length_study(int max_k, size_t largest, double half_life, size_t max_bits,
                                                        datamunge_algorithms_RiceLengthRow** rows,
                                                        size_t* row_count) {
  int parameter = 0, k;
  uint64_t* values;
  datamunge_algorithms_RiceLengthRow* out;
  size_t i;
  *rows = NULL;
  *row_count = 0;
  DATAMUNGE_TRY(datamunge_algorithms_golomb_rice_parameter(max_k, &parameter));
  if (!isfinite(half_life) || half_life <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rice: half-life");
  if (largest > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Rice: support policy");
  values = (uint64_t*)datamunge_alloc((largest + 1) * sizeof(uint64_t));
  out = (datamunge_algorithms_RiceLengthRow*)datamunge_alloc(((size_t)max_k + 1) * sizeof(*out));
  if (!values || !out) {
    datamunge_free(values);
    datamunge_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Rice: out of memory");
  }
  for (i = 0; i <= largest; ++i) values[i] = i;
  for (k = 0; k <= max_k; ++k) {
    datamunge_algorithms_GolombTrace t;
    long double norm = 0, total = 0;
    datamunge_status st = datamunge_algorithms_rice_encode_trace(values, largest + 1, k, max_bits, &t);
    if (st != DATAMUNGE_OK) {
      datamunge_free(values);
      datamunge_free(out);
      return st;
    }
    for (i = 0; i < t.word_count; ++i) {
      const long double weight = exp2l(-(long double)t.words[i].value / half_life);
      norm += weight;
      total += weight * (t.words[i].end - t.words[i].begin);
    }
    (void)datamunge_algorithms_golomb_rice_parameter(k, &parameter);
    out[k].k = k;
    out[k].parameter = parameter;
    out[k].mean_bits = (double)(total / norm);
    out[k].normalization = (double)norm;
    out[k].emitted_bits = t.bit_count;
    datamunge_algorithms_GolombTrace_free(&t);
  }
  datamunge_free(values);
  *rows = out;
  *row_count = (size_t)max_k + 1;
  return DATAMUNGE_OK;
}
