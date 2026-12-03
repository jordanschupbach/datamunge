/** @file pearson_hashing.c
 *  @brief Pearson hashing kernels and the fixed default permutation (see pearson_hashing.h). */
#include <datamunge/algorithms/pearson_hashing.h>
#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <string.h>

/** @brief The fixed permutation, preserved byte for byte. */
static const uint8_t pearson_table[256] = {
      98,  6,   85,  150, 36,  23,  112, 164, 135, 207, 169, 5,   26,  64,  165, 219, 61,  20,  68,
      89,  130, 63,  52,  102, 24,  229, 132, 245, 80,  216, 195, 115, 90,  168, 156, 203, 177, 120,
      2,   190, 188, 7,   100, 185, 174, 243, 162, 10,  237, 18,  253, 225, 8,   208, 172, 244, 255,
      126, 101, 79,  145, 235, 228, 121, 123, 251, 67,  250, 161, 0,   107, 97,  241, 111, 181, 82,
      249, 33,  69,  55,  59,  153, 29,  9,   213, 167, 84,  93,  30,  46,  94,  75,  151, 114, 73,
      222, 197, 96,  210, 45,  16,  227, 248, 202, 51,  152, 252, 125, 81,  206, 215, 186, 39,  158,
      178, 187, 131, 136, 1,   49,  50,  17,  141, 91,  47,  129, 60,  99,  154, 35,  86,  171, 105,
      34,  38,  200, 147, 58,  77,  118, 173, 246, 76,  254, 133, 232, 196, 144, 198, 124, 53,  4,
      108, 74,  223, 234, 134, 230, 157, 139, 189, 205, 199, 128, 176, 19,  211, 236, 127, 192, 231,
      70,  233, 88,  146, 44,  183, 201, 22,  83,  13,  214, 116, 109, 159, 32,  95,  226, 140, 220,
      57,  12,  221, 31,  209, 182, 143, 92,  149, 184, 148, 62,  113, 65,  37,  27,  106, 166, 3,
      14,  204, 72,  21,  41,  56,  66,  28,  193, 40,  217, 25,  54,  179, 117, 238, 87,  240, 155,
      180, 170, 242, 212, 191, 163, 78,  218, 137, 194, 175, 110, 43,  119, 224, 71,  122, 142, 42,
      160, 104, 48,  247, 103, 15,  11,  138, 239};

const uint8_t* datamunge_algorithms_pearson_default_table(void) { return pearson_table; }

/** @brief Checks that every byte value occurs once in @p t. */
static datamunge_status ph_validate(const uint8_t* t) {
  bool seen[256] = {false};
  for (int i = 0; i < 256; ++i) {
    if (seen[t[i]]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Pearson table must be a permutation");
    seen[t[i]] = true;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pearson_hash(const char* data, size_t n, const uint8_t* table, uint8_t* out) {
  const uint8_t* t = table ? table : pearson_table;
  DATAMUNGE_TRY(ph_validate(t));
  uint8_t h = 0;
  for (size_t i = 0; i < n; ++i) h = t[(uint8_t)(h ^ (uint8_t)data[i])];
  *out = h;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_PearsonTrace_free(datamunge_algorithms_PearsonTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_pearson_hash_trace(const char* data, size_t n, const uint8_t* table,
                                                         size_t max_steps, datamunge_algorithms_PearsonTrace* out) {
  memset(out, 0, sizeof *out);
  const uint8_t* t = table ? table : pearson_table;
  DATAMUNGE_TRY(ph_validate(t));
  if (max_steps && n > max_steps) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Pearson history cap");
  if (n > SIZE_MAX / sizeof *out->steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "Pearson: out of memory");
  out->steps = (datamunge_algorithms_PearsonStep*)datamunge_alloc(n * sizeof *out->steps);
  if (!out->steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "Pearson: out of memory");
  uint8_t h = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint8_t b = (uint8_t)data[i], before = h, idx = (uint8_t)(before ^ b);
    h = t[idx];
    const datamunge_algorithms_PearsonStep s = {i, b, before, idx, h};
    out->steps[i] = s;
  }
  out->step_count = n;
  out->hash = h;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pearson_hash_wide(const char* data, size_t n, int width, const uint8_t* table,
                                                        uint64_t* out) {
  const uint8_t* t = table ? table : pearson_table;
  DATAMUNGE_TRY(ph_validate(t));
  if (width < 1 || width > 8) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Pearson width must be in [1,8]");
  uint64_t r = 0;
  for (int j = 0; j < width; ++j) {
    uint8_t h = n == 0 ? 0 : t[((unsigned)(unsigned char)data[0] + (unsigned)j) % 256u];
    for (size_t i = n == 0 ? 0 : 1; i < n; ++i) h = t[h ^ (unsigned char)data[i]];
    r = (r << 8) | h;
  }
  *out = r;
  return DATAMUNGE_OK;
}
