/** @file double_dabble.c
 *  @brief Shift-and-add-three conversion, capture and capacity lookup (see double_dabble.h). */
#include <datamunge/algorithms/double_dabble.h>
#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Width check. */
static datamunge_status dd_validate(int bits) {
  if (bits < 0 || bits > 64) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Double Dabble width must be in [0,64]");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_double_dabble_capacity(int num_bits, size_t* out) {
  static const unsigned char capacity[65] = {1,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  4,  5,  5,  5,
                                             6,  6,  6,  7,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 10,
                                             11, 11, 11, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 15, 15, 15, 16,
                                             16, 16, 16, 17, 17, 17, 18, 18, 18, 19, 19, 19, 19, 20};
  DATAMUNGE_TRY(dd_validate(num_bits));
  *out = capacity[num_bits];
  return DATAMUNGE_OK;
}

/** @brief The shared recurrence; records stages when @p history. */
static datamunge_status dd_run(uint64_t value, int bits, bool history, datamunge_algorithms_DoubleDabbleTrace* t) {
  memset(t, 0, sizeof *t);
  DATAMUNGE_TRY(dd_validate(bits));
  t->value = value;
  t->num_bits = bits;
  t->retained_value = bits == 64 ? value : bits == 0 ? 0 : value & (((uint64_t)1 << bits) - 1);
  DATAMUNGE_TRY(datamunge_algorithms_double_dabble_capacity(bits, &t->capacity));
  if (history && bits) {
    t->steps = datamunge_calloc((size_t)bits, sizeof *t->steps);
    if (!t->steps) return DATAMUNGE_NO_MEMORY;
  }
  const size_t cap = t->capacity;
  int bcd[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS] = {0};
  uint64_t prefix = 0;
  for (int bit = bits - 1; bit >= 0; --bit) {
    datamunge_algorithms_DoubleDabbleStep scratch;
    datamunge_algorithms_DoubleDabbleStep* s = history ? &t->steps[t->step_count] : &scratch;
    s->bit_index = bit;
    s->input_bit = (int)((t->retained_value >> bit) & 1);
    s->corrections = 0;
    if (history) memcpy(s->before, bcd, cap * sizeof(int));
    for (size_t k = 0; k < cap; ++k) {
      ++t->work.digit_checks;
      if (bcd[k] >= 5) {
        bcd[k] += 3;
        ++s->corrections;
        ++t->work.add3_corrections;
      }
    }
    if (history) memcpy(s->corrected, bcd, cap * sizeof(int));
    int carry = s->input_bit;
    for (size_t k = cap; k-- > 0;) {
      const int shifted = (bcd[k] << 1) | carry;
      bcd[k] = shifted & 15;
      carry = (shifted >> 4) & 1;
      ++t->work.nibble_shifts;
      t->work.decimal_carries += (size_t)carry;
      if (history) s->carry_out[k] = carry;
    }
    prefix = (prefix << 1) | (uint64_t)s->input_bit;
    ++t->work.bits_processed;
    if (history) {
      s->prefix = prefix;
      memcpy(s->after, bcd, cap * sizeof(int));
      ++t->step_count;
    }
  }
  size_t first = 0;
  while (first + 1 < cap && bcd[first] == 0) ++first;
  t->digit_count = cap - first;
  memcpy(t->digits, bcd + first, t->digit_count * sizeof(int));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_double_dabble(uint64_t value, int num_bits, int* digits, size_t* count) {
  datamunge_algorithms_DoubleDabbleTrace t;
  DATAMUNGE_TRY(dd_run(value, num_bits, false, &t));
  memcpy(digits, t.digits, t.digit_count * sizeof(int));
  *count = t.digit_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_double_dabble_string(uint64_t value, int num_bits, char* text, size_t* size) {
  int digits[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS];
  size_t n = 0;
  DATAMUNGE_TRY(datamunge_algorithms_double_dabble(value, num_bits, digits, &n));
  for (size_t i = 0; i < n; ++i) text[i] = (char)('0' + digits[i]);
  text[n] = '\0';
  *size = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_double_dabble_trace(uint64_t value, int num_bits,
                                                          datamunge_algorithms_DoubleDabbleTrace* out) {
  const datamunge_status s = dd_run(value, num_bits, true, out);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DoubleDabbleTrace_free(out);
  return s;
}

void datamunge_algorithms_DoubleDabbleTrace_free(datamunge_algorithms_DoubleDabbleTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_double_dabble_work(uint64_t value, int num_bits, datamunge_algorithms_DoubleDabbleWork* out) {
  datamunge_algorithms_DoubleDabbleTrace t;
  DATAMUNGE_TRY(dd_run(value, num_bits, false, &t));
  *out = t.work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bcd_to_uint64(const int* digits, size_t count, uint64_t* out) {
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BCD digits must not be empty");
  for (size_t i = 0; i < count; ++i)
    if (digits[i] < 0 || digits[i] > 9) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BCD digit outside [0,9]");
  uint64_t value = 0;
  for (size_t i = 0; i < count; ++i) {
    if (value > (UINT64_MAX - (unsigned)digits[i]) / 10) return datamunge_error(DATAMUNGE_OVERFLOW, "BCD value exceeds uint64_t");
    value = value * 10 + (unsigned)digits[i];
  }
  *out = value;
  return DATAMUNGE_OK;
}
