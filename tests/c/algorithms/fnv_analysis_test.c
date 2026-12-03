/* C tests for algorithms/fnv_analysis.h. */
#include <datamunge/algorithms/fnv_analysis.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* "costarring" and "liquid" collide in 32-bit FNV-1a; "a" repeats. */
  const datamunge_text keys[5] = {{"a", 1}, {"costarring", 10}, {"a", 1}, {"liquid", 6}, {"liquid", 6}};
  datamunge_algorithms_FNVBucketProfile p;
  CHECK_OK(datamunge_algorithms_fnv_bucket_profile(keys, 5, 4, 32, &p));
  CHECK(p.bits == 32 && p.keys == 5 && p.distinct_keys == 3 && p.bytes == 24 && p.buckets == 4);
  CHECK(p.hash_pairs == 1);
  /* The three liquid/costarring records share a bucket (3 pairs) and the two "a" records (1). */
  CHECK(p.bucket_pairs == 4);
  size_t total = 0;
  for (size_t i = 0; i < 4; ++i) total += p.counts[i];
  CHECK(total == 5);
  double s[11];
  datamunge_algorithms_fnv_bucket_summary(&p, s);
  CHECK(s[0] == 32 && s[1] == 5 && s[2] == 3 && s[4] == 4 && s[6] == 3 && s[7] == 1.25 && s[10] == 5 * 4 / 8.0);
  CHECK(s[5] == 2);

  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_fnv_bucket_plot(&b, &p));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 1 && v.series[0].kind == DATAMUNGE_PLOT_KIND_BAR && v.series[0].nx == 4);
  CHECK(v.n_ablines == 1 && v.ablines[0].value == 1.25 && v.ablines[0].stroke_width == 1.5);
  CHECK(text_is(v.title, "FNV-1a-32: 5 keys, 4 buckets"));
  CHECK(v.settings->y_max == 3 * 1.35 + 1);
  datamunge_plot_RPlot_free(rp);
  datamunge_algorithms_FNVBucketProfile_free(&p);
  CHECK(p.counts == NULL);

  datamunge_algorithms_FNVBucketProfile empty;
  memset(&empty, 0, sizeof empty);
  datamunge_algorithms_fnv_bucket_summary(&empty, s);
  CHECK(s[7] == 0 && s[10] == 0);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_STATUS(datamunge_algorithms_fnv_bucket_plot(&b, &empty), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FNVBucketProfile::plot: no buckets");
  datamunge_plot_RPlot_free(rp);

  CHECK_STATUS(datamunge_algorithms_fnv_bucket_profile(keys, 5, 0, 64, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fnv_bucket_profile: width or bucket count");
  CHECK_STATUS(datamunge_algorithms_fnv_bucket_profile(keys, 5, 4, 16, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_fnv_bucket_profile(keys, 5, SIZE_MAX, 64, &p), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "fnv_bucket_profile: bucket capacity");
  CHECK_OK(datamunge_algorithms_fnv_bucket_profile(NULL, 0, 1, 64, &p));
  CHECK(p.counts[0] == 0 && p.keys == 0);
  datamunge_algorithms_FNVBucketProfile_free(&p);

  size_t count = 0;
  const char* const* words = datamunge_algorithms_fnv_example_words(&count);
  CHECK(count == 32 && strcmp(words[0], "the") == 0 && strcmp(words[31], "eight") == 0);
  unsigned char bytes[256];
  CHECK_OK(datamunge_algorithms_fnv_byte_keys(4, 1, bytes, &count));
  CHECK(count == 16 && bytes[0] == 1 && bytes[15] == 241);
  CHECK_OK(datamunge_algorithms_fnv_byte_keys(0, 0, bytes, &count));
  CHECK(count == 256 && bytes[255] == 255);
  CHECK_STATUS(datamunge_algorithms_fnv_byte_keys(9, 0, bytes, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fnv_byte_keys: residue or bit count");
  CHECK_STATUS(datamunge_algorithms_fnv_byte_keys(2, 4, bytes, &count), DATAMUNGE_INVALID_ARGUMENT);

  double* t = NULL;
  size_t rows = 0;
  CHECK_OK(datamunge_algorithms_fnv_bit_flips((const unsigned char*)"ab", 2, 32, 0, &t, &rows));
  CHECK(rows == 16 && t[9] == 9 && t[16 + 9] == 1 && t[32 + 9] == 1);
  int in_range = 1;
  for (size_t i = 0; i < 16; ++i) in_range &= t[48 + i] >= 1 && t[48 + i] <= 32;
  CHECK(in_range);
  datamunge_free(t);
  CHECK_OK(datamunge_algorithms_fnv_bit_flips(NULL, 0, 64, 0, &t, &rows));
  CHECK(t == NULL && rows == 0);
  CHECK_STATUS(datamunge_algorithms_fnv_bit_flips((const unsigned char*)"ab", 2, 48, 0, &t, &rows),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fnv_bit_flips: width");
  CHECK_STATUS(datamunge_algorithms_fnv_bit_flips((const unsigned char*)"ab", 2, 64, 15, &t, &rows),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "fnv_bit_flips: whole row quota");
  CHECK_STATUS(datamunge_algorithms_fnv_bit_flips((const unsigned char*)"ab", SIZE_MAX / 4, 64, 0, &t, &rows),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "fnv_bit_flips: row count");
  return check_finish();
}
