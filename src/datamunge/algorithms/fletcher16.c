/** @file fletcher16.c
 *  @brief Canonical modulo-255 Fletcher byte folds, composition and complete corruption scans.
 */
#include <datamunge/algorithms/fletcher16.h>
#include <datamunge/base/alloc.h>

#include <string.h>

/** @brief Canonical residues before packing. */
typedef struct fl_state {
  uint16_t a, b;
} fl_state;

/** @brief Largest message copy (as std::string::max_size, rounded down to PTRDIFF_MAX - 1). */
#define FL_STRING_MAX ((size_t)PTRDIFF_MAX - 1)

static datamunge_status fl_unpack(uint16_t tag, fl_state* out) {
  out->a = (uint16_t)(tag & 255U);
  out->b = (uint16_t)(tag >> 8);
  if (out->a == 255 || out->b == 255)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fletcher state lanes must be below255");
  return DATAMUNGE_OK;
}

static uint16_t fl_pack(fl_state s) { return (uint16_t)((s.b << 8) | s.a); }

static fl_state fl_fold(fl_state state, const unsigned char* data, size_t n,
                        datamunge_algorithms_Fletcher16ByteStep* steps) {
  for (size_t index = 0; index < n; ++index) {
    const unsigned char byte = data[index];
    const fl_state before = state;
    state.a = (uint16_t)((state.a + byte) % 255U);
    state.b = (uint16_t)((state.b + state.a) % 255U);
    if (steps) {
      steps[index].index = index;
      steps[index].byte = byte;
      steps[index].before_a = before.a;
      steps[index].before_b = before.b;
      steps[index].after_a = state.a;
      steps[index].after_b = state.b;
    }
  }
  return state;
}

static fl_state fl_zero(void) {
  fl_state s = {0, 0};
  return s;
}

static datamunge_status fl_work(size_t n, size_t copies, size_t cap, size_t* out) {
  if (copies && n > SIZE_MAX / copies) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fletcher complete work overflow");
  const size_t work = n * copies;
  if (cap && work > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fletcher complete work cap");
  *out = work;
  return DATAMUNGE_OK;
}

static datamunge_status fl_string_capacity(size_t n) {
  if (n > FL_STRING_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fletcher message copy capacity");
  return DATAMUNGE_OK;
}

static uint16_t fl_delta(uint16_t changed, uint16_t original) {
  return (uint16_t)((changed + 255U - original) % 255U);
}

static datamunge_status fl_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Fletcher: out of memory"); }

void datamunge_algorithms_Fletcher16Trace_free(datamunge_algorithms_Fletcher16Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_Fletcher16FlipScan_free(datamunge_algorithms_Fletcher16FlipScan* scan) {
  if (!scan) return;
  datamunge_free(scan->flips);
  memset(scan, 0, sizeof *scan);
}

uint16_t datamunge_algorithms_fletcher16(datamunge_text data) {
  return fl_pack(fl_fold(fl_zero(), (const unsigned char*)data.data, data.size, NULL));
}

datamunge_status datamunge_algorithms_fletcher16_update(uint16_t checksum, datamunge_text data, uint16_t* out) {
  fl_state s;
  DATAMUNGE_TRY(fl_unpack(checksum, &s));
  *out = fl_pack(fl_fold(s, (const unsigned char*)data.data, data.size, NULL));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fletcher16_combine(uint16_t left, uint16_t right, uint64_t right_length,
                                                         uint16_t* out) {
  fl_state a, b, r;
  DATAMUNGE_TRY(fl_unpack(left, &a));
  DATAMUNGE_TRY(fl_unpack(right, &b));
  r.a = (uint16_t)((a.a + b.a) % 255U);
  r.b = (uint16_t)(((uint64_t)a.b + b.b + (right_length % 255U) * a.a) % 255U);
  *out = fl_pack(r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fletcher16_trace(datamunge_text data, size_t max_bytes,
                                                       datamunge_algorithms_Fletcher16Trace* out) {
  if ((max_bytes && data.size > max_bytes) ||
      data.size > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_Fletcher16ByteStep))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fletcher complete trace capacity");
  datamunge_algorithms_Fletcher16Trace t;
  memset(&t, 0, sizeof t);
  if (data.size) {
    t.steps = (datamunge_algorithms_Fletcher16ByteStep*)datamunge_alloc(data.size * sizeof *t.steps);
    if (!t.steps) return fl_oom();
  }
  const fl_state s = fl_fold(fl_zero(), (const unsigned char*)data.data, data.size, t.steps);
  t.step_count = data.size;
  t.sum1 = s.a;
  t.sum2 = s.b;
  t.checksum = fl_pack(s);
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fletcher16_flip_scan(datamunge_text data, size_t max_bytes_processed,
                                                           datamunge_algorithms_Fletcher16FlipScan* out) {
  if (data.size > SIZE_MAX / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fletcher bit count overflow");
  const size_t bits = data.size * 8;
  size_t work = 0;
  DATAMUNGE_TRY(fl_work(data.size, bits + 1, max_bytes_processed, &work));
  if (bits > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_Fletcher16Flip))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fletcher bit record capacity");
  DATAMUNGE_TRY(fl_string_capacity(data.size));
  datamunge_algorithms_Fletcher16FlipScan r;
  memset(&r, 0, sizeof r);
  r.bytes_processed = work;
  unsigned char* scratch = NULL;
  if (bits) {
    r.flips = (datamunge_algorithms_Fletcher16Flip*)datamunge_alloc(bits * sizeof *r.flips);
    scratch = (unsigned char*)datamunge_alloc(data.size);
    if (!r.flips || !scratch) {
      datamunge_free(r.flips);
      datamunge_free(scratch);
      return fl_oom();
    }
    memcpy(scratch, data.data, data.size);
  }
  const fl_state baseline = fl_fold(fl_zero(), (const unsigned char*)data.data, data.size, NULL);
  r.checksum = fl_pack(baseline);
  for (size_t bit = 0; bit < bits; ++bit) {
    const size_t index = bit / 8;
    const unsigned char before = scratch[index];
    scratch[index] = (unsigned char)(before ^ (1U << (bit % 8)));
    const fl_state s = fl_fold(fl_zero(), scratch, data.size, NULL);
    scratch[index] = before;
    datamunge_algorithms_Fletcher16Flip* f = &r.flips[bit];
    f->bit = bit;
    f->checksum = fl_pack(s);
    f->delta_a = fl_delta(s.a, baseline.a);
    f->delta_b = fl_delta(s.b, baseline.b);
    f->detected = f->checksum != r.checksum;
    if (f->detected) ++r.detected;
  }
  r.flip_count = bits;
  datamunge_free(scratch);
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fletcher16_replacement_scan(datamunge_text data, size_t index,
                                                                  size_t max_bytes_processed,
                                                                  datamunge_algorithms_Fletcher16ReplacementScan* out) {
  if (index >= data.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fletcher replacement index outside message");
  size_t work = 0;
  DATAMUNGE_TRY(fl_work(data.size, 257, max_bytes_processed, &work));
  DATAMUNGE_TRY(fl_string_capacity(data.size));
  unsigned char* scratch = (unsigned char*)datamunge_alloc(data.size);
  if (!scratch) return fl_oom();
  memcpy(scratch, data.data, data.size);
  datamunge_algorithms_Fletcher16ReplacementScan r;
  memset(&r, 0, sizeof r);
  r.index = index;
  r.original = (uint8_t)data.data[index];
  r.bytes_processed = work;
  r.checksum = fl_pack(fl_fold(fl_zero(), (const unsigned char*)data.data, data.size, NULL));
  for (unsigned value = 0; value < 256; ++value) {
    scratch[index] = (unsigned char)value;
    datamunge_algorithms_Fletcher16Replacement* c = &r.replacements[value];
    c->replacement = (uint8_t)value;
    c->checksum = fl_pack(fl_fold(fl_zero(), scratch, data.size, NULL));
    c->changed = value != r.original;
    c->detected = c->checksum != r.checksum;
    if (c->changed) ++r.changed;
    if (c->detected) ++r.detected;
    if (c->changed && !c->detected) ++r.missed;
  }
  datamunge_free(scratch);
  *out = r;
  return DATAMUNGE_OK;
}

uint16_t datamunge_algorithms_fletcher16_transposition_delta(uint64_t distance, uint8_t left, uint8_t right) {
  return (uint16_t)(((distance % 255U) * ((right + 255U - left) % 255U)) % 255U);
}

uint32_t datamunge_algorithms_byte_sum32(datamunge_text data) {
  uint32_t sum = 0;
  for (size_t i = 0; i < data.size; ++i) sum += (unsigned char)data.data[i];
  return sum;
}

datamunge_status datamunge_algorithms_checksum_swap_bytes(datamunge_text data, size_t first, size_t second,
                                                          char* out) {
  if (first >= data.size || second >= data.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "checksum swap index outside message");
  DATAMUNGE_TRY(fl_string_capacity(data.size));
  memcpy(out, data.data, data.size);
  const char tmp = out[first];
  out[first] = out[second];
  out[second] = tmp;
  return DATAMUNGE_OK;
}
