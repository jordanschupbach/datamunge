/** @file prefix_codec.c
 *  @brief Private shared checked trie and actual word-emission producers for static prefix codes.
 */
#include <datamunge/algorithms/detail/prefix_codec.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_PrefixNode pc_node;
typedef datamunge_algorithms_PrefixCodecResult pc_result;
typedef datamunge_algorithms_PrefixWordSpan pc_span;

#define PC_MISSING DATAMUNGE_ALGORITHMS_PREFIX_MISSING
#define PC_OOM "prefix codec: out of memory"

void datamunge_algorithms_PrefixCodecResult_free(pc_result* r) {
  if (!r) return;
  datamunge_free(r->bits);
  datamunge_free(r->symbols);
  datamunge_free(r->spans);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_prefix_codec_admit(size_t used, size_t count, size_t cap) {
  if (count > PC_MISSING - used || (cap && (used > cap || count > cap - used)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prefix codec: capacity/policy");
  return DATAMUNGE_OK;
}

static datamunge_status pc_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 16;
  if (next < need) next = need;
  void* q = datamunge_realloc(*p, next * elem);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, PC_OOM);
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

static datamunge_status pc_tree(const unsigned char* word_bits, const size_t* offsets, size_t symbol_count,
                                size_t max_nodes, size_t max_bits, pc_node** out, size_t* out_count) {
  size_t count = 0, cap = 0;
  pc_node* nodes = NULL;
  datamunge_status st = pc_grow((void**)&nodes, &cap, 1, sizeof *nodes);
  if (st == DATAMUNGE_OK) {
    nodes[0].child[0] = nodes[0].child[1] = nodes[0].symbol = PC_MISSING;
    count = 1;
    st = datamunge_algorithms_prefix_codec_admit(0, 1, max_nodes);
  }
  size_t bits = 0;
  for (size_t symbol = 0; st == DATAMUNGE_OK && symbol < symbol_count; ++symbol) {
    const size_t begin = offsets[symbol], length = offsets[symbol + 1] - offsets[symbol];
    if (!length) continue;
    st = datamunge_algorithms_prefix_codec_admit(bits, length, max_bits);
    if (st != DATAMUNGE_OK) break;
    bits += length;
    size_t node = 0;
    for (size_t k = 0; k < length; ++k) {
      const int bit = word_bits[begin + k] != 0;
      if (nodes[node].symbol != PC_MISSING) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prefix codec: prefix conflict");
        break;
      }
      size_t next = nodes[node].child[bit];
      if (next == PC_MISSING) {
        st = datamunge_algorithms_prefix_codec_admit(count, 1, max_nodes);
        if (st == DATAMUNGE_OK) st = pc_grow((void**)&nodes, &cap, count + 1, sizeof *nodes);
        if (st != DATAMUNGE_OK) break;
        next = count++;
        nodes[node].child[bit] = next;
        nodes[next].child[0] = nodes[next].child[1] = nodes[next].symbol = PC_MISSING;
      }
      node = next;
    }
    if (st != DATAMUNGE_OK) break;
    if (nodes[node].symbol != PC_MISSING || nodes[node].child[0] != PC_MISSING || nodes[node].child[1] != PC_MISSING) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prefix codec: duplicate/prefix word");
      break;
    }
    nodes[node].symbol = symbol;
  }
  if (st != DATAMUNGE_OK) {
    datamunge_free(nodes);
    return st;
  }
  *out = nodes;
  *out_count = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_prefix_codec_tree(const unsigned char* word_bits, const size_t* word_offsets,
                                                        size_t symbol_count, size_t max_nodes, size_t max_bits,
                                                        pc_node** nodes, size_t* node_count) {
  return pc_tree(word_bits, word_offsets, symbol_count, max_nodes, max_bits, nodes, node_count);
}

static datamunge_status pc_encode(const unsigned char* word_bits, const size_t* offsets, size_t symbol_count,
                                  const int* symbols, size_t n, size_t max_bits, size_t max_symbols, size_t max_nodes,
                                  int capture, size_t max_trace, pc_node** nodes, pc_result* out) {
  DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(0, n, max_symbols));
  if (capture) DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(0, n, max_trace));
  size_t node_count = 0;
  DATAMUNGE_TRY(pc_tree(word_bits, offsets, symbol_count, max_nodes, max_bits, nodes, &node_count));
  size_t size = 0;
  for (size_t i = 0; i < n; ++i) {
    const int symbol = symbols[i];
    if (symbol < 0 || (size_t)symbol >= symbol_count || offsets[symbol] == offsets[symbol + 1])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prefix codec: absent source symbol");
    const size_t length = offsets[symbol + 1] - offsets[symbol];
    DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(size, length, max_bits));
    size += length;
  }
  out->nodes = node_count;
  out->bits = (unsigned char*)datamunge_alloc(size ? size : 1);
  if (!out->bits) return datamunge_error(DATAMUNGE_NO_MEMORY, PC_OOM);
  if (capture && n) {
    out->spans = (pc_span*)datamunge_alloc(n * sizeof(pc_span));
    if (!out->spans) return datamunge_error(DATAMUNGE_NO_MEMORY, PC_OOM);
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t symbol = (size_t)symbols[i];
    const size_t begin = out->bit_count;
    for (size_t k = offsets[symbol]; k < offsets[symbol + 1]; ++k) {
      out->bits[out->bit_count++] = word_bits[k] != 0;
      ++out->bit_visits;
    }
    if (capture) {
      pc_span s = {symbol, begin, out->bit_count};
      out->spans[out->span_count++] = s;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_prefix_codec_encode(const unsigned char* word_bits, const size_t* word_offsets,
                                                          size_t symbol_count, const int* symbols, size_t count,
                                                          size_t max_bits, size_t max_symbols, size_t max_nodes,
                                                          int capture, size_t max_trace, pc_result* out) {
  pc_result r;
  memset(&r, 0, sizeof r);
  pc_node* nodes = NULL;
  const datamunge_status st = pc_encode(word_bits, word_offsets, symbol_count, symbols, count, max_bits, max_symbols,
                                        max_nodes, capture, max_trace, &nodes, &r);
  datamunge_free(nodes);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_PrefixCodecResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

static datamunge_status pc_decode(const unsigned char* word_bits, const size_t* offsets, size_t symbol_count,
                                  const unsigned char* bits, size_t bit_count, size_t count, size_t max_bits,
                                  size_t max_symbols, size_t max_nodes, int capture, size_t max_trace, pc_node** nodes_out,
                                  pc_result* out) {
  DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(0, bit_count, max_bits));
  DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(0, count, max_symbols));
  if (capture) DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(0, count, max_trace));
  size_t node_count = 0;
  DATAMUNGE_TRY(pc_tree(word_bits, offsets, symbol_count, max_nodes, max_bits, nodes_out, &node_count));
  const pc_node* nodes = *nodes_out;
  out->nodes = node_count;
  /* The C++ reserved count ints up front. */
  if (count > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  out->symbols = (int*)datamunge_alloc((count ? count : 1) * sizeof(int));
  if (!out->symbols) return datamunge_error(DATAMUNGE_NO_MEMORY, PC_OOM);
  size_t node = 0, begin = 0, span_cap = 0;
  for (size_t i = 0; i < bit_count; ++i) {
    node = nodes[node].child[bits[i] != 0];
    ++out->bit_visits;
    if (node == PC_MISSING) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prefix codec: absent branch");
    if (nodes[node].symbol != PC_MISSING) {
      if (out->symbol_count >= count)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prefix codec: extra complete payload");
      if (nodes[node].symbol > (size_t)INT_MAX)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prefix codec: int symbol capacity");
      out->symbols[out->symbol_count++] = (int)nodes[node].symbol;
      if (capture) {
        DATAMUNGE_TRY(pc_grow((void**)&out->spans, &span_cap, out->span_count + 1, sizeof(pc_span)));
        pc_span s = {nodes[node].symbol, begin, i + 1};
        out->spans[out->span_count++] = s;
      }
      begin = i + 1;
      node = 0;
    }
  }
  if (node || out->symbol_count != count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prefix codec: truncated/wrong-count payload");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_prefix_codec_decode(const unsigned char* word_bits, const size_t* word_offsets,
                                                          size_t symbol_count, const unsigned char* bits,
                                                          size_t bit_count, size_t count, size_t max_bits,
                                                          size_t max_symbols, size_t max_nodes, int capture,
                                                          size_t max_trace, pc_result* out) {
  pc_result r;
  memset(&r, 0, sizeof r);
  pc_node* nodes = NULL;
  const datamunge_status st = pc_decode(word_bits, word_offsets, symbol_count, bits, bit_count, count, max_bits,
                                        max_symbols, max_nodes, capture, max_trace, &nodes, &r);
  datamunge_free(nodes);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_PrefixCodecResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
