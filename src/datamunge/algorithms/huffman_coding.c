/** @file huffman_coding.c
 *  @brief Exact-weight Huffman heap construction, merge records and checked byte codecs
 *         (huffman_coding.h). */
#include <datamunge/algorithms/huffman_coding.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_HuffmanWeight Weight;
typedef datamunge_algorithms_HuffmanCountNode CountNode;
typedef datamunge_algorithms_HuffmanMerge Merge;
typedef datamunge_algorithms_HuffmanCountsRun CountsRun;
typedef datamunge_algorithms_HuffmanCode Code;

/* libstdc++ max_size() of the C++ containers the results are copied into. */
#define NODES_MAX ((size_t)PTRDIFF_MAX / 32)   /* vector<HuffmanCountNode> */
#define LENGTHS_MAX ((size_t)PTRDIFF_MAX / sizeof(int))
#define MERGES_MAX ((size_t)PTRDIFF_MAX / 120) /* vector<HuffmanMerge> */
#define STRING_MAX (((size_t)PTRDIFF_MAX - 1) / 2)

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Huffman: out of memory"); }

/* ---- exact 256-bit weights -------------------------------------------------------------- */

static Weight w_from(uint64_t v) {
  Weight w;
  memset(&w, 0, sizeof w);
  w.words[0] = (uint32_t)v;
  w.words[1] = (uint32_t)(v >> 32);
  return w;
}

static int w_zero(const Weight* w) {
  int i;
  for (i = 0; i < 8; ++i)
    if (w->words[i]) return 0;
  return 1;
}

static datamunge_status w_add(Weight* a, const Weight* b) {
  uint64_t carry = 0;
  int i;
  for (i = 0; i < 8; ++i) {
    const uint64_t sum = (uint64_t)a->words[i] + b->words[i] + carry;
    a->words[i] = (uint32_t)sum;
    carry = sum >> 32;
  }
  if (carry) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman exact accumulator capacity");
  return DATAMUNGE_OK;
}

static int w_cmp(const Weight* a, const Weight* b) {
  int i;
  for (i = 8; i-- > 0;)
    if (a->words[i] != b->words[i]) return a->words[i] < b->words[i] ? -1 : 1;
  return 0;
}

static datamunge_status w_times32(const Weight* a, uint32_t factor, Weight* out) {
  uint64_t carry = 0;
  int i;
  for (i = 0; i < 8; ++i) {
    const uint64_t product = (uint64_t)a->words[i] * factor + carry;
    out->words[i] = (uint32_t)product;
    carry = product >> 32;
  }
  if (carry) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman exact product capacity");
  return DATAMUNGE_OK;
}

static datamunge_status w_mul(const Weight* a, uint64_t factor, Weight* out) {
  Weight low, high;
  int i;
  DATAMUNGE_TRY(w_times32(a, (uint32_t)factor, &low));
  DATAMUNGE_TRY(w_times32(a, (uint32_t)(factor >> 32), &high));
  if (high.words[7]) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman exact shifted product capacity");
  for (i = 7; i > 0; --i) high.words[i] = high.words[i - 1];
  high.words[0] = 0;
  DATAMUNGE_TRY(w_add(&low, &high));
  *out = low;
  return DATAMUNGE_OK;
}

size_t datamunge_algorithms_huffman_weight_text(const Weight* weight, char* out) {
  Weight value = *weight;
  size_t n = 0, i;
  if (w_zero(&value)) {
    out[0] = '0';
    out[1] = '\0';
    return 1;
  }
  while (!w_zero(&value)) {
    uint64_t remainder = 0;
    int k;
    for (k = 8; k-- > 0;) {
      const uint64_t current = (remainder << 32) | value.words[k];
      value.words[k] = (uint32_t)(current / 10);
      remainder = current % 10;
    }
    out[n++] = (char)('0' + remainder);
  }
  for (i = 0; i < n / 2; ++i) {
    const char t = out[i];
    out[i] = out[n - 1 - i];
    out[n - 1 - i] = t;
  }
  out[n] = '\0';
  return n;
}

static double w_double(const Weight* w) {
  char digits[80];
  (void)datamunge_algorithms_huffman_weight_text(w, digits);
  return datamunge_text_strtod(digits, NULL);
}

/* ---- construction ------------------------------------------------------------------------ */

static datamunge_status add_count(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status admit(size_t value, size_t cap) {
  if (cap && value > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman policy limit");
  return DATAMUNGE_OK;
}

/* Min-heap of (weight, id); ids are unique, so pop order equals std::priority_queue's. */
typedef struct Item {
  Weight weight;
  size_t id;
} Item;

static int item_less(const Item* a, const Item* b) {
  const int c = w_cmp(&a->weight, &b->weight);
  return c < 0 || (c == 0 && a->id < b->id);
}

static void heap_push(Item* h, size_t* n, Item x) {
  size_t i = (*n)++;
  while (i > 0) {
    const size_t p = (i - 1) / 2;
    if (!item_less(&x, &h[p])) break;
    h[i] = h[p];
    i = p;
  }
  h[i] = x;
}

static Item heap_pop(Item* h, size_t* n) {
  const Item top = h[0];
  const Item last = h[--*n];
  size_t i = 0;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= *n) break;
    if (c + 1 < *n && item_less(&h[c + 1], &h[c])) ++c;
    if (!item_less(&h[c], &last)) break;
    h[i] = h[c];
    i = c;
  }
  if (*n) h[i] = last;
  return top;
}

typedef struct Frame {
  size_t id;
  int depth;
  char bit; /* edge label into this node ('0'/'1'); unused at the root */
} Frame;

static void frame_push(Frame* stack, size_t* top, size_t id, int depth, char bit) {
  stack[*top].id = id;
  stack[*top].depth = depth;
  stack[*top].bit = bit;
  ++*top;
}

static datamunge_status execute_body(const uint64_t* counts, size_t n, datamunge_algorithms_HuffmanOptions options,
                                     Merge** records, size_t* record_count, size_t input_entries, CountsRun* run,
                                     Item** heap_out, Frame** stack_out) {
  Weight total = w_from(0), merge_cost = w_from(0), weighted = w_from(0);
  size_t s, m, merges, nodes = 0, heap_n = 0;
  Item* heap;
  DATAMUNGE_TRY(admit(input_entries, options.max_input_entries));
  for (s = 0; s < n; ++s) {
    const Weight c = w_from(counts[s]);
    DATAMUNGE_TRY(w_add(&total, &c));
    run->active_symbols += counts[s] > 0;
    DATAMUNGE_TRY(add_count(run->work.counts_visited, 1, &run->work.counts_visited));
  }
  m = run->active_symbols;
  merges = m ? m - 1 : 0;
  if (records) DATAMUNGE_TRY(admit(merges, options.max_merge_records));
  DATAMUNGE_TRY(add_count(m, merges, &nodes));
  if (nodes > NODES_MAX || n > LENGTHS_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman container size");
  run->total_weight = total;
  if (n && !(run->lengths = (int*)datamunge_calloc(n, sizeof(int)))) return no_memory();
  run->length_count = n;
  if (nodes && !(run->nodes = (CountNode*)datamunge_alloc(nodes * sizeof(CountNode)))) return no_memory();
  if (records) {
    if (merges > MERGES_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
    if (merges && !(*records = (Merge*)datamunge_alloc(merges * sizeof(Merge)))) return no_memory();
  }
  if (m && !(*heap_out = (Item*)datamunge_alloc(m * sizeof(Item)))) return no_memory();
  heap = *heap_out;
  for (s = 0; s < n; ++s)
    if (counts[s]) {
      Item it;
      const size_t id = run->node_count++;
      run->nodes[id].symbol = s;
      run->nodes[id].leaf = 1;
      run->nodes[id].left = DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE;
      run->nodes[id].right = DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE;
      it.weight = w_from(counts[s]);
      it.id = id;
      heap_push(heap, &heap_n, it);
      DATAMUNGE_TRY(add_count(run->work.heap_pushes, 1, &run->work.heap_pushes));
    }
  while (heap_n > 1) {
    const Item a = heap_pop(heap, &heap_n);
    const Item b = heap_pop(heap, &heap_n);
    Item parent;
    const size_t id = run->node_count;
    Weight sum = a.weight;
    DATAMUNGE_TRY(add_count(run->work.heap_pops, 2, &run->work.heap_pops));
    DATAMUNGE_TRY(w_add(&sum, &b.weight));
    run->nodes[id].symbol = 0;
    run->nodes[id].leaf = 0;
    run->nodes[id].left = a.id;
    run->nodes[id].right = b.id;
    ++run->node_count;
    if (records) {
      Merge* r = &(*records)[(*record_count)++];
      r->left = a.id;
      r->right = b.id;
      r->parent = id;
      r->left_weight = a.weight;
      r->right_weight = b.weight;
      r->parent_weight = sum;
    }
    parent.weight = sum;
    parent.id = id;
    heap_push(heap, &heap_n, parent);
    DATAMUNGE_TRY(add_count(run->work.heap_pushes, 1, &run->work.heap_pushes));
    DATAMUNGE_TRY(w_add(&merge_cost, &sum));
  }
  if (heap_n) {
    size_t top = 0;
    Frame* stack;
    run->root = heap[0].id;
    if (!(*stack_out = (Frame*)datamunge_alloc((run->node_count + 1) * sizeof(Frame)))) return no_memory();
    stack = *stack_out;
    frame_push(stack, &top, run->root, 0, 0);
    while (top) {
      const Frame f = stack[--top];
      const CountNode* node = &run->nodes[f.id];
      DATAMUNGE_TRY(add_count(run->work.tree_visits, 1, &run->work.tree_visits));
      if (node->leaf) {
        const int length = f.depth ? f.depth : 1;
        Weight term;
        const Weight count = w_from(counts[node->symbol]);
        run->lengths[node->symbol] = length;
        DATAMUNGE_TRY(w_mul(&count, (uint64_t)length, &term));
        DATAMUNGE_TRY(w_add(&weighted, &term));
      } else {
        if (f.depth == INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman depth exceeds int");
        frame_push(stack, &top, node->right, f.depth + 1, '1');
        frame_push(stack, &top, node->left, f.depth + 1, '0');
      }
    }
  }
  run->weighted_bits = weighted;
  run->merge_cost = merge_cost;
  return DATAMUNGE_OK;
}

static datamunge_status execute(const uint64_t* counts, size_t n, datamunge_algorithms_HuffmanOptions options,
                                Merge** records, size_t* record_count, size_t input_entries, CountsRun* run) {
  Item* heap = NULL;
  Frame* stack = NULL;
  datamunge_status st;
  memset(run, 0, sizeof(*run));
  run->root = DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE;
  if (records) {
    *records = NULL;
    *record_count = 0;
  }
  st = execute_body(counts, n, options, records, record_count, input_entries, run, &heap, &stack);
  datamunge_free(heap);
  datamunge_free(stack);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HuffmanCountsRun_free(run);
    if (records) {
      datamunge_free(*records);
      *records = NULL;
      *record_count = 0;
    }
  }
  return st;
}

datamunge_status datamunge_algorithms_huffman_counts_run(const uint64_t* counts, size_t n,
                                                         datamunge_algorithms_HuffmanOptions options, CountsRun* out) {
  return execute(counts, n, options, NULL, NULL, n, out);
}

datamunge_status datamunge_algorithms_huffman_counts_trace(const uint64_t* counts, size_t n,
                                                           datamunge_algorithms_HuffmanOptions options,
                                                           datamunge_algorithms_HuffmanCountsTrace* out) {
  return execute(counts, n, options, &out->merges, &out->merge_count, n, &out->run);
}

/* ---- byte codes --------------------------------------------------------------------------- */

static datamunge_status histogram(const char* text, size_t size, datamunge_algorithms_HuffmanOptions options,
                                  uint64_t counts[256]) {
  size_t i;
  DATAMUNGE_TRY(admit(size, options.max_input_entries));
  memset(counts, 0, 256 * sizeof(uint64_t));
  for (i = 0; i < size; ++i) {
    const unsigned char c = (unsigned char)text[i];
    if (counts[c] == UINT64_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman byte count");
    ++counts[c];
  }
  return DATAMUNGE_OK;
}

/* Projects the 256-position construction into the byte tree and assigns path codewords. */
static datamunge_status project(const CountsRun* run, Code* code) {
  size_t i, total = 0, offset = 0, top = 0;
  Frame* stack;
  char path[256];
  memset(code, 0, sizeof(*code));
  code->root = -1;
  if (!run->node_count) return DATAMUNGE_OK;
  for (i = 0; i < run->length_count; ++i) total += (size_t)run->lengths[i];
  if (!(code->tree = (datamunge_algorithms_HuffmanCodeNode*)datamunge_alloc(run->node_count *
                                                                            sizeof(datamunge_algorithms_HuffmanCodeNode))) ||
      !(code->storage = (char*)datamunge_alloc(total + 1)) ||
      !(stack = (Frame*)datamunge_alloc((run->node_count + 1) * sizeof(Frame)))) {
    datamunge_free(code->tree);
    datamunge_free(code->storage);
    memset(code, 0, sizeof(*code));
    code->root = -1;
    return no_memory();
  }
  code->tree_size = run->node_count;
  for (i = 0; i < run->node_count; ++i) {
    const CountNode* n = &run->nodes[i];
    code->tree[i].symbol = (char)(unsigned char)n->symbol;
    code->tree[i].leaf = n->leaf;
    code->tree[i].left = n->leaf ? -1 : (int)n->left;
    code->tree[i].right = n->leaf ? -1 : (int)n->right;
  }
  code->root = (int)run->root;
  frame_push(stack, &top, (size_t)code->root, 0, 0);
  while (top) {
    const Frame f = stack[--top];
    const datamunge_algorithms_HuffmanCodeNode* n = &code->tree[f.id];
    if (f.depth) path[f.depth - 1] = f.bit; /* ancestors' bits stay below (pre-order DFS) */
    if (n->leaf) {
      const unsigned char s = (unsigned char)n->symbol;
      const size_t len = f.depth ? (size_t)f.depth : 1;
      char* dst = code->storage + offset;
      if (f.depth)
        memcpy(dst, path, len);
      else
        dst[0] = '0';
      code->codes[s] = dst;
      code->code_sizes[s] = len;
      code->order[code->code_count++] = s;
      offset += len;
    } else {
      frame_push(stack, &top, (size_t)n->right, f.depth + 1, '1');
      frame_push(stack, &top, (size_t)n->left, f.depth + 1, '0');
    }
  }
  code->storage[offset] = '\0';
  datamunge_free(stack);
  return DATAMUNGE_OK;
}

static datamunge_status build(const char* text, size_t size, datamunge_algorithms_HuffmanOptions options,
                              Merge** records, size_t* record_count, uint64_t counts[256],
                              datamunge_algorithms_HuffmanBuildRun* run) {
  datamunge_status st;
  memset(run, 0, sizeof(*run));
  run->code.root = -1;
  run->construction.root = DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE;
  DATAMUNGE_TRY(histogram(text, size, options, counts));
  DATAMUNGE_TRY(execute(counts, 256, options, records, record_count, size, &run->construction));
  run->construction.work.histogram_bytes = size;
  st = project(&run->construction, &run->code);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HuffmanBuildRun_free(run);
    if (records) {
      datamunge_free(*records);
      *records = NULL;
      *record_count = 0;
    }
  }
  return st;
}

datamunge_status datamunge_algorithms_huffman_build_run(const char* text, size_t size,
                                                        datamunge_algorithms_HuffmanOptions options,
                                                        datamunge_algorithms_HuffmanBuildRun* out) {
  uint64_t counts[256];
  return build(text, size, options, NULL, NULL, counts, out);
}

datamunge_status datamunge_algorithms_huffman_build_trace(const char* text, size_t size,
                                                          datamunge_algorithms_HuffmanOptions options,
                                                          datamunge_algorithms_HuffmanBuildTrace* out) {
  uint64_t counts[256];
  datamunge_status st;
  out->merges = NULL;
  out->merge_count = 0;
  memset(out->frequencies, 0, sizeof out->frequencies);
  st = build(text, size, options, &out->merges, &out->merge_count, counts, &out->run);
  if (st == DATAMUNGE_OK) memcpy(out->frequencies, counts, sizeof counts);
  return st;
}

/* ---- validation and codecs ----------------------------------------------------------------- */

datamunge_status datamunge_algorithms_huffman_validate(const Code* code) {
  unsigned char visited[511], symbols[256];
  Frame stack[1024];
  char path[256];
  size_t seen = 0, leaves = 0, top = 0;
  if (code->root == -1 && code->tree_size == 0 && code->code_count == 0) return DATAMUNGE_OK;
  if (code->root < 0 || (size_t)code->root >= code->tree_size || code->tree_size > 511 || code->code_count == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman root/empty model");
  memset(visited, 0, sizeof visited);
  memset(symbols, 0, sizeof symbols);
  frame_push(stack, &top, (size_t)code->root, 0, 0);
  while (top) {
    const Frame f = stack[--top];
    const int id = (int)f.id;
    const datamunge_algorithms_HuffmanCodeNode* node;
    if (id < 0 || (size_t)id >= code->tree_size || visited[id] || f.depth > 255)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman repeated/invalid node");
    if (f.depth) path[f.depth - 1] = f.bit;
    visited[id] = 1;
    ++seen;
    node = &code->tree[id];
    if (node->leaf) {
      const unsigned char symbol = (unsigned char)node->symbol;
      const char* expect = f.depth ? path : "0";
      const size_t expect_size = f.depth ? (size_t)f.depth : 1;
      if (node->left != -1 || node->right != -1 || symbols[symbol])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman leaf invariant");
      symbols[symbol] = 1;
      ++leaves;
      if (!code->codes[symbol] || code->code_sizes[symbol] != expect_size ||
          memcmp(code->codes[symbol], expect, expect_size) != 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman map/path mismatch");
    } else {
      if (node->left < 0 || node->right < 0 || node->left == node->right || (size_t)node->left >= code->tree_size ||
          (size_t)node->right >= code->tree_size)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman child invariant");
      frame_push(stack, &top, (size_t)node->right, f.depth + 1, '1');
      frame_push(stack, &top, (size_t)node->left, f.depth + 1, '0');
    }
  }
  if (seen != code->tree_size || leaves != code->code_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman disconnected/model map invariant");
  return DATAMUNGE_OK;
}

static datamunge_status code_at(const Code* code, char ch, size_t* size) {
  const unsigned char c = (unsigned char)ch;
  if (!code->codes[c]) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "unordered_map::at");
  *size = code->code_sizes[c];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_huffman_encode(const Code* code, const char* text, size_t size, char** out,
                                                     size_t* out_size) {
  size_t bits = 0, i, at = 0;
  char* buf;
  DATAMUNGE_TRY(datamunge_algorithms_huffman_validate(code));
  for (i = 0; i < size; ++i) {
    size_t len = 0;
    DATAMUNGE_TRY(code_at(code, text[i], &len));
    DATAMUNGE_TRY(add_count(bits, len, &bits));
  }
  if (bits > STRING_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman payload size");
  if (!(buf = (char*)datamunge_alloc(bits + 1))) return no_memory();
  for (i = 0; i < size; ++i) {
    const unsigned char c = (unsigned char)text[i];
    memcpy(buf + at, code->codes[c], code->code_sizes[c]);
    at += code->code_sizes[c];
  }
  buf[bits] = '\0';
  *out = buf;
  *out_size = bits;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_huffman_decode(const Code* code, const char* bits, size_t size, char** out,
                                                     size_t* out_size) {
  size_t i, n = 0;
  char* buf;
  int node;
  DATAMUNGE_TRY(datamunge_algorithms_huffman_validate(code));
  for (i = 0; i < size; ++i)
    if (bits[i] != '0' && bits[i] != '1')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman nonbinary payload");
  if (code->root < 0) {
    if (size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman nonempty payload for empty model");
    if (!(buf = (char*)datamunge_alloc(1))) return no_memory();
    buf[0] = '\0';
    *out = buf;
    *out_size = 0;
    return DATAMUNGE_OK;
  }
  if (code->tree[code->root].leaf) {
    for (i = 0; i < size; ++i)
      if (bits[i] != '0')
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman singleton requires zero digits");
    if (!(buf = (char*)datamunge_alloc(size + 1))) return no_memory();
    memset(buf, code->tree[code->root].symbol, size);
    buf[size] = '\0';
    *out = buf;
    *out_size = size;
    return DATAMUNGE_OK;
  }
  if (!(buf = (char*)datamunge_alloc(size + 1))) return no_memory();
  node = code->root;
  for (i = 0; i < size; ++i) {
    node = bits[i] == '0' ? code->tree[node].left : code->tree[node].right;
    if (code->tree[node].leaf) {
      buf[n++] = code->tree[node].symbol;
      node = code->root;
    }
  }
  if (node != code->root) {
    datamunge_free(buf);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman incomplete payload suffix");
  }
  buf[n] = '\0';
  *out = buf;
  *out_size = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_huffman_average_bits(const Code* code, const char* text, size_t size,
                                                           double* out) {
  Weight total = w_from(0);
  size_t i;
  DATAMUNGE_TRY(datamunge_algorithms_huffman_validate(code));
  for (i = 0; i < size; ++i) {
    size_t len = 0;
    Weight w;
    DATAMUNGE_TRY(code_at(code, text[i], &len));
    w = w_from((uint64_t)len);
    DATAMUNGE_TRY(w_add(&total, &w));
  }
  *out = size ? w_double(&total) / (double)size : 0;
  return DATAMUNGE_OK;
}

/* ---- release ------------------------------------------------------------------------------- */

void datamunge_algorithms_HuffmanCountsRun_free(CountsRun* run) {
  if (!run) return;
  datamunge_free(run->lengths);
  datamunge_free(run->nodes);
  memset(run, 0, sizeof(*run));
  run->root = DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE;
}

void datamunge_algorithms_HuffmanCountsTrace_free(datamunge_algorithms_HuffmanCountsTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_HuffmanCountsRun_free(&trace->run);
  datamunge_free(trace->merges);
  trace->merges = NULL;
  trace->merge_count = 0;
}

void datamunge_algorithms_HuffmanBuildRun_free(datamunge_algorithms_HuffmanBuildRun* run) {
  if (!run) return;
  datamunge_free(run->code.tree);
  datamunge_free(run->code.storage);
  memset(&run->code, 0, sizeof run->code);
  run->code.root = -1;
  datamunge_algorithms_HuffmanCountsRun_free(&run->construction);
}

void datamunge_algorithms_HuffmanBuildTrace_free(datamunge_algorithms_HuffmanBuildTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_HuffmanBuildRun_free(&trace->run);
  datamunge_free(trace->merges);
  trace->merges = NULL;
  trace->merge_count = 0;
  memset(trace->frequencies, 0, sizeof trace->frequencies);
}
