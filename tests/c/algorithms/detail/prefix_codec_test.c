/* C tests for algorithms/detail/prefix_codec.h. */
#include <datamunge/algorithms/detail/prefix_codec.h>
#include <datamunge/base/alloc.h>

#include "../../check.h"

int main(void) {
  /* code: 0 -> "0", 1 -> "10", 2 -> inactive, 3 -> "11" */
  const unsigned char wb[] = {0, 1, 0, 1, 1};
  const size_t off[] = {0, 1, 3, 3, 5};
  datamunge_algorithms_PrefixNode* nodes = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_prefix_codec_tree(wb, off, 4, 0, 0, &nodes, &count));
  CHECK(count == 5 && nodes[1].symbol == 0 && nodes[0].symbol == DATAMUNGE_ALGORITHMS_PREFIX_MISSING);
  datamunge_free(nodes);
  CHECK_STATUS(datamunge_algorithms_prefix_codec_tree(wb, off, 4, 4, 0, &nodes, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "prefix codec: capacity/policy");
  const unsigned char bad[] = {0, 0, 1};
  const size_t bad_off[] = {0, 1, 3};
  CHECK_STATUS(datamunge_algorithms_prefix_codec_tree(bad, bad_off, 2, 0, 0, &nodes, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prefix codec: prefix conflict");
  const size_t dup_off[] = {0, 1, 2};
  CHECK_STATUS(datamunge_algorithms_prefix_codec_tree(bad, dup_off, 2, 0, 0, &nodes, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prefix codec: duplicate/prefix word");

  const int src[] = {3, 0, 1, 0};
  datamunge_algorithms_PrefixCodecResult r;
  CHECK_OK(datamunge_algorithms_prefix_codec_encode(wb, off, 4, src, 4, 0, 0, 0, 1, 0, &r));
  CHECK(r.bit_count == 6 && r.bits[0] == 1 && r.bits[1] == 1 && r.bits[2] == 0 && r.bits[3] == 1 && r.bits[4] == 0);
  CHECK(r.span_count == 4 && r.spans[2].symbol == 1 && r.spans[2].begin == 3 && r.spans[2].end == 5);
  CHECK(r.bit_visits == 6 && r.nodes == 5 && r.symbols == NULL);
  unsigned char payload[6];
  for (size_t i = 0; i < 6; ++i) payload[i] = r.bits[i];
  datamunge_algorithms_PrefixCodecResult_free(&r);
  const int absent[] = {2};
  CHECK_STATUS(datamunge_algorithms_prefix_codec_encode(wb, off, 4, absent, 1, 0, 0, 0, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prefix codec: absent source symbol");
  CHECK_STATUS(datamunge_algorithms_prefix_codec_encode(wb, off, 4, src, 4, 0, 3, 0, 0, 0, &r), DATAMUNGE_LENGTH_ERROR);

  CHECK_OK(datamunge_algorithms_prefix_codec_decode(wb, off, 4, payload, 6, 4, 0, 0, 0, 1, 0, &r));
  CHECK(r.symbol_count == 4 && r.symbols[0] == 3 && r.symbols[2] == 1 && r.span_count == 4 && r.bit_visits == 6);
  datamunge_algorithms_PrefixCodecResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_prefix_codec_decode(wb, off, 4, payload, 6, 3, 0, 0, 0, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prefix codec: extra complete payload");
  CHECK_STATUS(datamunge_algorithms_prefix_codec_decode(wb, off, 4, payload, 5, 4, 0, 0, 0, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prefix codec: truncated/wrong-count payload");
  const unsigned char one[] = {1};
  const size_t partial_off[] = {0, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_algorithms_prefix_codec_decode(wb, partial_off, 4, one, 1, 1, 0, 0, 0, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prefix codec: absent branch");
  CHECK_OK(datamunge_algorithms_prefix_codec_admit(3, 4, 7));
  CHECK_STATUS(datamunge_algorithms_prefix_codec_admit(3, 5, 7), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_prefix_codec_admit((size_t)-1, 1, 0), DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_PrefixCodecResult_free(NULL);
  return check_finish();
}
