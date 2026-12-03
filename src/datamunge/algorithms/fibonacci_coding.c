/** @file fibonacci_coding.c
 *  @brief Checked complete-width Fibonacci weights, emission and strict span parsing.
 */
#include <datamunge/algorithms/fibonacci_coding.h>
#include <datamunge/base/alloc.h>

#include <string.h>

/** @brief The 92 representable weights F(2)..F(93). */
static const uint64_t fib_weights[DATAMUNGE_ALGORITHMS_FIBONACCI_WEIGHTS] = {
    1ULL, 2ULL, 3ULL, 5ULL, 
    8ULL, 13ULL, 21ULL, 34ULL, 
    55ULL, 89ULL, 144ULL, 233ULL, 
    377ULL, 610ULL, 987ULL, 1597ULL, 
    2584ULL, 4181ULL, 6765ULL, 10946ULL, 
    17711ULL, 28657ULL, 46368ULL, 75025ULL, 
    121393ULL, 196418ULL, 317811ULL, 514229ULL, 
    832040ULL, 1346269ULL, 2178309ULL, 3524578ULL, 
    5702887ULL, 9227465ULL, 14930352ULL, 24157817ULL, 
    39088169ULL, 63245986ULL, 102334155ULL, 165580141ULL, 
    267914296ULL, 433494437ULL, 701408733ULL, 1134903170ULL, 
    1836311903ULL, 2971215073ULL, 4807526976ULL, 7778742049ULL, 
    12586269025ULL, 20365011074ULL, 32951280099ULL, 53316291173ULL, 
    86267571272ULL, 139583862445ULL, 225851433717ULL, 365435296162ULL, 
    591286729879ULL, 956722026041ULL, 1548008755920ULL, 2504730781961ULL, 
    4052739537881ULL, 6557470319842ULL, 10610209857723ULL, 17167680177565ULL, 
    27777890035288ULL, 44945570212853ULL, 72723460248141ULL, 117669030460994ULL, 
    190392490709135ULL, 308061521170129ULL, 498454011879264ULL, 806515533049393ULL, 
    1304969544928657ULL, 2111485077978050ULL, 3416454622906707ULL, 5527939700884757ULL, 
    8944394323791464ULL, 14472334024676221ULL, 23416728348467685ULL, 37889062373143906ULL, 
    61305790721611591ULL, 99194853094755497ULL, 160500643816367088ULL, 259695496911122585ULL, 
    420196140727489673ULL, 679891637638612258ULL, 1100087778366101931ULL, 1779979416004714189ULL, 
    2880067194370816120ULL, 4660046610375530309ULL, 7540113804746346429ULL, 12200160415121876738ULL, 
    
};

static datamunge_status fib_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fibonacci count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status fib_capture(size_t* captured, size_t count, size_t cap) {
  size_t c = 0;
  DATAMUNGE_TRY(fib_add(*captured, count, &c));
  if (cap && c > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fibonacci capture limit exceeded");
  *captured = c;
  return DATAMUNGE_OK;
}

static datamunge_status fib_record(datamunge_algorithms_FibonacciWork* work, size_t length) {
  DATAMUNGE_TRY(fib_add(work->values, 1, &work->values));
  DATAMUNGE_TRY(fib_add(work->payload_bits, length - 1, &work->payload_bits));
  DATAMUNGE_TRY(fib_add(work->terminator_bits, 1, &work->terminator_bits));
  DATAMUNGE_TRY(fib_add(work->bit_visits, length, &work->bit_visits));
  return DATAMUNGE_OK;
}

/** @brief Number of weights <= n, plus one (n positive). */
static size_t fib_length(uint64_t n) {
  size_t lo = 0, hi = DATAMUNGE_ALGORITHMS_FIBONACCI_WEIGHTS;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (fib_weights[mid] <= n) lo = mid + 1;
    else hi = mid;
  }
  return lo + 1;
}

/** @brief Writes the greedy digits and the terminator of @p n (length bits). */
static void fib_append(uint64_t n, size_t length, uint8_t* out) {
  uint8_t digits[DATAMUNGE_ALGORITHMS_FIBONACCI_WEIGHTS];
  memset(digits, 0, sizeof digits);
  for (size_t i = length - 1; i > 0; --i)
    if (fib_weights[i - 1] <= n) {
      digits[i - 1] = 1;
      n -= fib_weights[i - 1];
    }
  for (size_t i = 0; i < length - 1; ++i) out[i] = digits[i];
  out[length - 1] = 1;
}

static datamunge_status fib_plan(const uint64_t* values, size_t count, size_t* bits) {
  size_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    size_t length = 0;
    DATAMUNGE_TRY(datamunge_algorithms_fibonacci_code_length(values[i], &length));
    DATAMUNGE_TRY(fib_add(total, length, &total));
  }
  *bits = total;
  return DATAMUNGE_OK;
}

/** @brief Emits every word into a fresh bit array, optionally recording spans into @p words. */
static datamunge_status fib_emit(const uint64_t* values, size_t count, size_t bits,
                                 datamunge_algorithms_FibonacciWord* words, datamunge_algorithms_FibonacciEncoded* out) {
  datamunge_algorithms_FibonacciEncoded e;
  memset(&e, 0, sizeof e);
  e.bits = (uint8_t*)datamunge_alloc(bits ? bits : 1);
  if (!e.bits) return datamunge_error(DATAMUNGE_NO_MEMORY, "Fibonacci: out of memory");
  for (size_t i = 0; i < count; ++i) {
    const uint64_t n = values[i];
    const size_t begin = e.bit_count, length = fib_length(n);
    fib_append(n, length, e.bits + begin);
    e.bit_count += length;
    if (words) {
      words[i].value = n;
      words[i].begin = begin;
      words[i].delimiter_begin = e.bit_count - 2;
      words[i].end = e.bit_count;
    }
    const datamunge_status st = fib_record(&e.work, length);
    if (st != DATAMUNGE_OK) {
      datamunge_algorithms_FibonacciEncoded_free(&e);
      return st;
    }
  }
  *out = e;
  return DATAMUNGE_OK;
}

/** @brief Growable array helper: ensures room for one more element of @p size bytes. */
static datamunge_status fib_reserve(void** data, size_t* capacity, size_t used, size_t size) {
  if (used < *capacity) return DATAMUNGE_OK;
  const size_t next = *capacity ? *capacity * 2 : 16;
  void* p = datamunge_realloc(*data, next * size);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "Fibonacci: out of memory");
  *data = p;
  *capacity = next;
  return DATAMUNGE_OK;
}

/** @brief Shared whole-frame parser; on failure the caller releases the partial arrays. */
static datamunge_status fib_parse(const uint8_t* bits, size_t count, datamunge_algorithms_FibonacciDecoded* out,
                                  datamunge_algorithms_FibonacciTrace* trace, size_t cap) {
  size_t index = 0, begin = 0, value_capacity = 0, word_capacity = 0;
  uint64_t value = 0;
  bool previous = false;
  for (size_t p = 0; p < count; ++p) {
    const bool bit = bits[p] != 0;
    if (bit && previous) {
      if (trace) DATAMUNGE_TRY(fib_capture(&trace->captured_entries, 2, cap));
      DATAMUNGE_TRY(fib_reserve((void**)&out->values, &value_capacity, out->value_count, sizeof *out->values));
      out->values[out->value_count++] = value;
      if (trace) {
        DATAMUNGE_TRY(fib_reserve((void**)&trace->words, &word_capacity, trace->word_count, sizeof *trace->words));
        datamunge_algorithms_FibonacciWord* w = &trace->words[trace->word_count++];
        w->value = value;
        w->begin = begin;
        w->delimiter_begin = p - 1;
        w->end = p + 1;
      }
      DATAMUNGE_TRY(fib_record(&out->work, p + 1 - begin));
      begin = p + 1;
      index = 0;
      value = 0;
      previous = false;
    } else {
      if (index >= DATAMUNGE_ALGORITHMS_FIBONACCI_WEIGHTS)
        return datamunge_error(DATAMUNGE_OVERFLOW, "Fibonacci payload exceeds uint64 coding weights");
      if (bit) {
        if (fib_weights[index] > UINT64_MAX - value)
          return datamunge_error(DATAMUNGE_OVERFLOW, "Fibonacci decoded value exceeds uint64");
        value += fib_weights[index];
      }
      ++index;
      previous = bit;
    }
  }
  if (begin != count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unfinished Fibonacci codeword");
  return DATAMUNGE_OK;
}

void datamunge_algorithms_FibonacciEncoded_free(datamunge_algorithms_FibonacciEncoded* e) {
  if (!e) return;
  datamunge_free(e->bits);
  memset(e, 0, sizeof *e);
}

void datamunge_algorithms_FibonacciDecoded_free(datamunge_algorithms_FibonacciDecoded* d) {
  if (!d) return;
  datamunge_free(d->values);
  memset(d, 0, sizeof *d);
}

void datamunge_algorithms_FibonacciTrace_free(datamunge_algorithms_FibonacciTrace* t) {
  if (!t) return;
  datamunge_free(t->values);
  datamunge_free(t->bits);
  datamunge_free(t->words);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_fibonacci_coding_weight(size_t index, uint64_t* out) {
  if (index >= DATAMUNGE_ALGORITHMS_FIBONACCI_WEIGHTS)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Fibonacci coding weight index must be below92");
  *out = fib_weights[index];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fibonacci_code_length(uint64_t n, size_t* out) {
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fibonacci coding requires positive integers");
  *out = fib_length(n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fibonacci_encode_value(uint64_t n, uint8_t* out, size_t* length) {
  size_t len = 0;
  DATAMUNGE_TRY(datamunge_algorithms_fibonacci_code_length(n, &len));
  fib_append(n, len, out);
  *length = len;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fibonacci_encode_work(const uint64_t* values, size_t count,
                                                            datamunge_algorithms_FibonacciEncoded* out) {
  size_t bits = 0;
  DATAMUNGE_TRY(fib_plan(values, count, &bits));
  return fib_emit(values, count, bits, NULL, out);
}

datamunge_status datamunge_algorithms_fibonacci_encode_trace(const uint64_t* values, size_t count, size_t max_entries,
                                                             datamunge_algorithms_FibonacciTrace* out) {
  size_t bits = 0, twice = 0, entries = 0;
  DATAMUNGE_TRY(fib_plan(values, count, &bits));
  DATAMUNGE_TRY(fib_add(count, count, &twice));
  DATAMUNGE_TRY(fib_add(bits, twice, &entries));
  datamunge_algorithms_FibonacciTrace t;
  memset(&t, 0, sizeof t);
  DATAMUNGE_TRY(fib_capture(&t.captured_entries, entries, max_entries));
  t.encoding = true;
  t.values = (uint64_t*)datamunge_alloc(count ? count * sizeof *t.values : 1);
  t.words = (datamunge_algorithms_FibonacciWord*)datamunge_alloc(count ? count * sizeof *t.words : 1);
  if (!t.values || !t.words) {
    datamunge_algorithms_FibonacciTrace_free(&t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Fibonacci: out of memory");
  }
  if (count) memcpy(t.values, values, count * sizeof *values);
  t.value_count = count;
  datamunge_algorithms_FibonacciEncoded e;
  const datamunge_status st = fib_emit(values, count, bits, t.words, &e);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FibonacciTrace_free(&t);
    return st;
  }
  t.word_count = count;
  t.bits = e.bits;
  t.bit_count = e.bit_count;
  t.work = e.work;
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fibonacci_decode_work(const uint8_t* bits, size_t count,
                                                            datamunge_algorithms_FibonacciDecoded* out) {
  datamunge_algorithms_FibonacciDecoded d;
  memset(&d, 0, sizeof d);
  const datamunge_status st = fib_parse(bits, count, &d, NULL, 0);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FibonacciDecoded_free(&d);
    return st;
  }
  *out = d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fibonacci_decode_trace(const uint8_t* bits, size_t count, size_t max_entries,
                                                             datamunge_algorithms_FibonacciTrace* out) {
  datamunge_algorithms_FibonacciTrace t;
  datamunge_algorithms_FibonacciDecoded d;
  memset(&t, 0, sizeof t);
  memset(&d, 0, sizeof d);
  DATAMUNGE_TRY(fib_capture(&t.captured_entries, count, max_entries));
  t.bits = (uint8_t*)datamunge_alloc(count ? count : 1);
  if (!t.bits) return datamunge_error(DATAMUNGE_NO_MEMORY, "Fibonacci: out of memory");
  for (size_t i = 0; i < count; ++i) t.bits[i] = bits[i] != 0;
  t.bit_count = count;
  const datamunge_status st = fib_parse(t.bits, count, &d, &t, max_entries);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FibonacciDecoded_free(&d);
    datamunge_algorithms_FibonacciTrace_free(&t);
    return st;
  }
  t.values = d.values;
  t.value_count = d.value_count;
  t.work = d.work;
  *out = t;
  return DATAMUNGE_OK;
}
