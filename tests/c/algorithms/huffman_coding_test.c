/* C tests for datamunge/algorithms/huffman_coding.h */
#include "../check.h"
#include <datamunge/algorithms/huffman_coding.h>
#include <datamunge/base/alloc.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
  const uint64_t counts[6] = {45, 13, 12, 16, 9, 5};
  const uint64_t big[3] = {UINT64_MAX, UINT64_MAX, 0};
  datamunge_algorithms_HuffmanOptions none = {0, 0};
  datamunge_algorithms_HuffmanOptions caps = {0, 2};
  datamunge_algorithms_HuffmanCountsRun r;
  datamunge_algorithms_HuffmanCountsTrace t;
  datamunge_algorithms_HuffmanBuildTrace b;
  datamunge_algorithms_HuffmanCode empty;
  char text[80], *enc = NULL, *dec = NULL;
  size_t enc_n = 0, dec_n = 0;
  double avg = -1;
  const char* msg = "abracadabra";

  /* CLRS example: lengths 1,3,3,3,4,4; cost 224 */
  CHECK_OK(datamunge_algorithms_huffman_counts_run(counts, 6, none, &r));
  CHECK(r.lengths[0] == 1 && r.lengths[1] == 3 && r.lengths[2] == 3 && r.lengths[3] == 3);
  CHECK(r.lengths[4] == 4 && r.lengths[5] == 4 && r.node_count == 11 && r.root == 10);
  datamunge_algorithms_huffman_weight_text(&r.weighted_bits, text);
  CHECK_STR(text, "224");
  datamunge_algorithms_huffman_weight_text(&r.total_weight, text);
  CHECK_STR(text, "100");
  CHECK(r.work.heap_pushes == 11 && r.work.heap_pops == 10 && r.work.tree_visits == 11);
  datamunge_algorithms_HuffmanCountsRun_free(&r);
  CHECK_OK(datamunge_algorithms_huffman_counts_trace(counts, 6, none, &t));
  CHECK(t.merge_count == 5 && t.merges[0].left == 5 && t.merges[0].right == 4 && t.merges[0].parent == 6);
  datamunge_algorithms_huffman_weight_text(&t.merges[0].parent_weight, text);
  CHECK_STR(text, "14");
  datamunge_algorithms_HuffmanCountsTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_huffman_counts_trace(counts, 6, caps, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Huffman policy limit");
  /* exact weights beyond 64 bits */
  CHECK_OK(datamunge_algorithms_huffman_counts_run(big, 3, none, &r));
  datamunge_algorithms_huffman_weight_text(&r.total_weight, text);
  CHECK_STR(text, "36893488147419103230");
  datamunge_algorithms_HuffmanCountsRun_free(&r);
  CHECK_OK(datamunge_algorithms_huffman_counts_run(big, 0, none, &r));
  CHECK(r.root == DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE && r.node_count == 0);
  datamunge_algorithms_HuffmanCountsRun_free(&r);

  /* byte round trip */
  CHECK_OK(datamunge_algorithms_huffman_build_trace(msg, strlen(msg), none, &b));
  CHECK(b.frequencies['a'] == 5 && b.run.code.code_count == 5 && b.merge_count == 4);
  CHECK(b.run.construction.work.histogram_bytes == 11 && b.run.code.code_sizes['a'] == 1);
  CHECK_OK(datamunge_algorithms_huffman_validate(&b.run.code));
  CHECK_OK(datamunge_algorithms_huffman_encode(&b.run.code, msg, strlen(msg), &enc, &enc_n));
  datamunge_algorithms_huffman_weight_text(&b.run.construction.weighted_bits, text);
  CHECK(enc_n == (size_t)strtoul(text, NULL, 10) && strlen(enc) == enc_n);
  CHECK_OK(datamunge_algorithms_huffman_decode(&b.run.code, enc, enc_n, &dec, &dec_n));
  CHECK(dec_n == 11 && strcmp(dec, msg) == 0);
  CHECK_OK(datamunge_algorithms_huffman_average_bits(&b.run.code, msg, strlen(msg), &avg));
  CHECK(avg == (double)enc_n / 11.0);
  CHECK_STATUS(datamunge_algorithms_huffman_encode(&b.run.code, "z", 1, &enc, &enc_n), DATAMUNGE_OUT_OF_RANGE);
  datamunge_free(enc);
  datamunge_free(dec);
  CHECK_STATUS(datamunge_algorithms_huffman_decode(&b.run.code, "2", 1, &dec, &dec_n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Huffman nonbinary payload");
  CHECK_STATUS(datamunge_algorithms_huffman_decode(&b.run.code, "1", 1, &dec, &dec_n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Huffman incomplete payload suffix");
  b.run.code.code_sizes['a'] = 2;
  CHECK_STATUS(datamunge_algorithms_huffman_validate(&b.run.code), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Huffman map/path mismatch");
  b.run.code.code_sizes['a'] = 1;
  b.run.code.tree[b.run.code.root].left = b.run.code.tree[b.run.code.root].right;
  CHECK_STATUS(datamunge_algorithms_huffman_validate(&b.run.code), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Huffman child invariant");
  datamunge_algorithms_HuffmanBuildTrace_free(&b);

  /* singleton and empty models */
  CHECK_OK(datamunge_algorithms_huffman_build_trace("qqq", 3, none, &b));
  CHECK(b.run.code.code_sizes['q'] == 1 && b.run.code.codes['q'][0] == '0');
  CHECK_OK(datamunge_algorithms_huffman_decode(&b.run.code, "00", 2, &dec, &dec_n));
  CHECK(dec_n == 2 && strcmp(dec, "qq") == 0);
  datamunge_free(dec);
  CHECK_STATUS(datamunge_algorithms_huffman_decode(&b.run.code, "01", 2, &dec, &dec_n), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_HuffmanBuildTrace_free(&b);
  memset(&empty, 0, sizeof empty);
  empty.root = -1;
  CHECK_OK(datamunge_algorithms_huffman_validate(&empty));
  CHECK_STATUS(datamunge_algorithms_huffman_decode(&empty, "0", 1, &dec, &dec_n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Huffman nonempty payload for empty model");
  empty.root = 0;
  CHECK_STATUS(datamunge_algorithms_huffman_validate(&empty), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Huffman root/empty model");
  {
    const datamunge_algorithms_HuffmanOptions small = {3, 0};
    CHECK_STATUS(datamunge_algorithms_huffman_build_trace("abcd", 4, small, &b), DATAMUNGE_LENGTH_ERROR);
  }
  return check_finish();
}
