/** @file tokenization.c
 *  @brief Native UTF-8 boundaries, BPE, WordPiece, and token batches. */
#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>
#include <datamunge/nn/tokenization.h>

#include <stdlib.h>

/** @brief Reserved BPE end-of-word token with internal ID zero. */
static const datamunge_text end_word = {"</w>", 4};
/** @brief Fallback token for unknown BPE scalars and WordPiece words. */
static const datamunge_text unknown = {"[UNK]", 5};
/** @brief Required WordPiece vocabulary token at ID zero. */
static const datamunge_text padding = {"[PAD]", 5};
/** @brief Unquoted magic token in the serialized format. */
static const datamunge_text bpe_magic = {"TFLOW_BPE_V1", 12};

/** @brief Record and return an argument or input grammar error. */
static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

/** @brief Record and return a tokenizer allocation error. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating tokenizer storage");
}

/** @brief Record and return a tokenizer storage size error. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tokenizer storage is too large");
}

/** @brief Recognize the six ASCII whitespace bytes used by the tokenizers. */
static bool ascii_space(char byte) {
  return byte == ' ' || (byte >= '\t' && byte <= '\r');
}

/** @brief Order sized token strings lexicographically by unsigned byte value. */
static int compare_text(datamunge_text left, datamunge_text right) {
  const size_t common = left.size < right.size ? left.size : right.size;
  const int order = common ? memcmp(left.data, right.data, common) : 0;
  return order ? order : (left.size > right.size) - (left.size < right.size);
}

/** @brief Check length and byte equality, including embedded NULs. */
static bool same_text(datamunge_text left, datamunge_text right) {
  return left.size == right.size && (!left.size || (left.data && right.data && !memcmp(left.data, right.data, left.size)));
}

/** @brief Check one UTF-8 scalar and report its byte width. */
static datamunge_status scalar_width(const char* input, size_t size, size_t* width) {
  const uint8_t lead = (uint8_t)input[0];
  uint32_t value, minimum;
  if (lead < 0x80) {
    *width = 1;
    return DATAMUNGE_OK;
  }
  if (lead >= 0xc2 && lead <= 0xdf) {
    *width = 2;
    value = lead & 31u;
    minimum = 0x80;
  } else if (lead >= 0xe0 && lead <= 0xef) {
    *width = 3;
    value = lead & 15u;
    minimum = 0x800;
  } else if (lead >= 0xf0 && lead <= 0xf4) {
    *width = 4;
    value = lead & 7u;
    minimum = 0x10000;
  } else {
    return invalid("invalid UTF-8 leading byte");
  }
  if (size < *width) return invalid("truncated UTF-8");
  for (size_t i = 1; i < *width; ++i) {
    const uint8_t byte = (uint8_t)input[i];
    if ((byte & 0xc0u) != 0x80) return invalid("invalid UTF-8 continuation");
    value = (value << 6) | (byte & 63u);
  }
  if (value < minimum || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff))
    return invalid("invalid Unicode scalar");
  return DATAMUNGE_OK;
}

/** @brief Validate the entire input and count its Unicode scalar values. */
static datamunge_status validate_text(datamunge_text text, size_t* count) {
  if (!text.data && text.size) return invalid("missing tokenizer input");
  *count = 0;
  for (size_t at = 0; at < text.size; ++*count) {
    size_t width = 0;
    DATAMUNGE_TRY(scalar_width(text.data + at, text.size - at, &width));
    at += width;
  }
  return DATAMUNGE_OK;
}

/** @brief Advance past ASCII whitespace. */
static void skip_space(datamunge_text text, size_t* at) {
  while (*at < text.size && ascii_space(text.data[*at])) ++*at;
}

/** @brief Borrow the next ASCII-whitespace-delimited word, or return an empty view. */
static datamunge_text next_word(datamunge_text text, size_t* at) {
  skip_space(text, at);
  const size_t start = *at;
  while (*at < text.size && !ascii_space(text.data[*at])) ++*at;
  return start == *at ? datamunge_text_n(NULL, 0) : datamunge_text_n(text.data + start, *at - start);
}

datamunge_status datamunge_nn_tokenize_text(
    datamunge_text text, bool words, datamunge_nn_TokenVisitor visitor, void* context) {
  if (!visitor || (!text.data && text.size)) return invalid("missing tokenizer input or visitor");
  if (words) {
    size_t count;
    DATAMUNGE_TRY(validate_text(text, &count));
    size_t at = 0;
    for (datamunge_text word = next_word(text, &at); word.size; word = next_word(text, &at))
      DATAMUNGE_TRY(visitor(context, word));
  } else {
    for (size_t at = 0; at < text.size;) {
      size_t width = 0;
      DATAMUNGE_TRY(scalar_width(text.data + at, text.size - at, &width));
      DATAMUNGE_TRY(visitor(context, datamunge_text_n(text.data + at, width)));
      at += width;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Grow storage for one more element, retaining the old block on failure. */
static void* grow(void* array, size_t* capacity, size_t element_size, datamunge_status* status) {
  const size_t limit = SIZE_MAX / element_size;
  if (*capacity == limit) {
    *status = too_large();
    return NULL;
  }
  size_t next = *capacity <= limit / 2 ? *capacity * 2 : limit;
  if (!next) next = limit < 16 ? limit : 16;
  void* result = datamunge_realloc(array, next * element_size);
  if (!result) {
    *status = no_memory();
    return NULL;
  }
  *capacity = next;
  return result;
}

/** @brief Interned tokens with stable string storage and a half-full linear-probing index. */
typedef struct Symbols {
  datamunge_text* tokens; /**< Owned byte strings in ID order. */
  size_t count;           /**< Number of interned strings. */
  size_t capacity;        /**< Allocated entries in tokens. */
  size_t* table;          /**< Hash buckets storing ID plus one or zero when empty. */
  size_t table_size;      /**< Allocated buckets, zero or a power of two. */
} Symbols;

/** @brief Release interned byte strings and their lookup tables. */
static void free_symbols(Symbols* symbols) {
  for (size_t i = 0; i < symbols->count; ++i) datamunge_free((void*)symbols->tokens[i].data);
  datamunge_free(symbols->tokens);
  datamunge_free(symbols->table);
}

/** @brief Find the table slot of an existing symbol or the first empty slot. */
static size_t symbol_slot(const Symbols* symbols, datamunge_text token) {
  const size_t mask = symbols->table_size - 1;
  size_t at = (size_t)datamunge_algorithms_fnv1a_64(token) & mask;
  while (symbols->table[at] && !same_text(symbols->tokens[symbols->table[at] - 1], token))
    at = (at + 1) & mask;
  return at;
}

/** @brief Find an interned ID, or return SIZE_MAX for a missing symbol. */
static size_t find_symbol(const Symbols* symbols, datamunge_text token) {
  return symbols->table_size ? symbols->table[symbol_slot(symbols, token)] - 1 : SIZE_MAX;
}

/** @brief Double the lookup table and rehash previously interned strings. */
static datamunge_status grow_symbol_table(Symbols* symbols) {
  if (symbols->table_size > SIZE_MAX / sizeof(size_t) / 2) return too_large();
  const size_t next = symbols->table_size ? symbols->table_size * 2 : 32;
  size_t* table = datamunge_calloc(next, sizeof(*table));
  if (!table) return no_memory();
  datamunge_free(symbols->table);
  symbols->table = table;
  symbols->table_size = next;
  for (size_t i = 0; i < symbols->count; ++i) table[symbol_slot(symbols, symbols->tokens[i])] = i + 1;
  return DATAMUNGE_OK;
}

/** @brief Reuse an ID or copy the token and assign the next ID. */
static datamunge_status intern(Symbols* symbols, datamunge_text token, size_t* id) {
  *id = find_symbol(symbols, token);
  if (*id != SIZE_MAX) return DATAMUNGE_OK;
  if (symbols->count >= symbols->table_size / 2) DATAMUNGE_TRY(grow_symbol_table(symbols));
  if (symbols->count == symbols->capacity) {
    datamunge_status status = DATAMUNGE_OK;
    datamunge_text* tokens = grow(symbols->tokens, &symbols->capacity, sizeof(*tokens), &status);
    if (!tokens) return status;
    symbols->tokens = tokens;
  }
  char* owned = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(token, &owned));
  *id = symbols->count;
  symbols->table[symbol_slot(symbols, token)] = *id + 1;
  symbols->tokens[symbols->count++] = datamunge_text_n(owned, token.size);
  return DATAMUNGE_OK;
}

/** @brief One merge stored as left, right, and concatenated symbol IDs. */
typedef struct Merge {
  size_t left;   /**< First symbol ID. */
  size_t right;  /**< Second symbol ID. */
  size_t result; /**< Interned concatenation ID. */
} Merge;

/** @brief Native BPE model with its scalar alphabet and ranked pairs. */
struct datamunge_nn_Bpe {
  Symbols symbols;            /**< IDs 1 through alphabet_count are scalar strings. */
  size_t alphabet_count;      /**< Size of the scalar alphabet. */
  size_t unknown_id;          /**< Interned fallback for unseen scalars. */
  Merge* rules;              /**< Rules in application order. */
  datamunge_nn_BpePair* pairs; /**< Borrowed public views into symbols. */
  size_t count;              /**< Number of ranked rules and public pairs. */
  size_t rule_capacity;      /**< Allocated rule entries. */
  size_t pair_capacity;      /**< Allocated pair entries. */
};

/** @brief Create a model with the end-of-word symbol as ID zero. */
static datamunge_status new_bpe(datamunge_nn_Bpe** out) {
  datamunge_nn_Bpe* model = datamunge_calloc(1, sizeof(*model));
  if (!model) return no_memory();
  size_t id;
  const datamunge_status status = intern(&model->symbols, end_word, &id);
  if (status != DATAMUNGE_OK) {
    datamunge_nn_Bpe_free(model);
    return status;
  }
  *out = model;
  return DATAMUNGE_OK;
}

void datamunge_nn_Bpe_free(datamunge_nn_Bpe* model) {
  if (!model) return;
  free_symbols(&model->symbols);
  datamunge_free(model->rules);
  datamunge_free(model->pairs);
  datamunge_free(model);
}

const datamunge_nn_BpePair* datamunge_nn_Bpe_merges(const datamunge_nn_Bpe* model, size_t* count) {
  if (count) *count = model ? model->count : 0;
  return model ? model->pairs : NULL;
}

/** @brief Intern the concatenation and store a rule with its public byte views. */
static datamunge_status add_merge(datamunge_nn_Bpe* model, size_t left, size_t right) {
  const datamunge_nn_BpePair pair = {model->symbols.tokens[left], model->symbols.tokens[right]};
  if (pair.left.size >= SIZE_MAX - pair.right.size) return too_large();
  datamunge_text_buffer joined = {0};
  datamunge_text_append(&joined, pair.left);
  datamunge_text_append(&joined, pair.right);
  size_t result = 0;
  const datamunge_status status = joined.failed ? no_memory()
      : intern(&model->symbols, datamunge_text_n(joined.data, joined.size), &result);
  datamunge_text_buffer_free(&joined);
  if (status != DATAMUNGE_OK) return status;
  if (model->count == model->rule_capacity) {
    datamunge_status growth = DATAMUNGE_OK;
    Merge* rules = grow(model->rules, &model->rule_capacity, sizeof(*rules), &growth);
    if (!rules) return growth;
    model->rules = rules;
  }
  if (model->count == model->pair_capacity) {
    datamunge_status growth = DATAMUNGE_OK;
    datamunge_nn_BpePair* pairs = grow(model->pairs, &model->pair_capacity, sizeof(*pairs), &growth);
    if (!pairs) return growth;
    model->pairs = pairs;
  }
  model->rules[model->count] = (Merge){left, right, result};
  model->pairs[model->count++] = pair;
  return DATAMUNGE_OK;
}

/** @brief Replace pair occurrences left to right in place, returning the new count. */
static size_t apply_merge(size_t* ids, size_t count, Merge rule) {
  size_t write = 0;
  for (size_t read = 0; read < count; ++read) {
    if (read + 1 < count && ids[read] == rule.left && ids[read + 1] == rule.right) {
      ids[write++] = rule.result;
      ++read;
    } else {
      ids[write++] = ids[read];
    }
  }
  return write;
}

/** @brief Owned symbol-ID sequence and positive corpus weight. */
typedef struct TrainingWord {
  size_t* ids;     /**< Owned tokens initially followed by the end marker. */
  size_t count;    /**< Number of tokens after any completed merges. */
  uint64_t weight; /**< Positive corpus frequency. */
} TrainingWord;

/** @brief Observed adjacent pair and its total weighted frequency. */
typedef struct PairCount {
  size_t left;        /**< First symbol ID. */
  size_t right;       /**< Second symbol ID. */
  uint64_t frequency; /**< Observed weighted count, zero for an empty bucket. */
} PairCount;

/** @brief Reusable training counters with at least one empty hash bucket. */
typedef struct PairCounts {
  PairCount* table; /**< Open-addressed buckets. */
  size_t size;      /**< Allocated buckets, zero or a power of two. */
  size_t used;      /**< Number of observed pairs. */
} PairCounts;

/** @brief Locate a pair counter or the next free slot by linear probing. */
static PairCount* pair_bucket(PairCounts counts, size_t left, size_t right) {
  const size_t mask = counts.size - 1;
  const uint64_t mixed = left * UINT64_C(0x9e3779b97f4a7c15) ^ right * UINT64_C(0xbf58476d1ce4e5b9);
  size_t slot = (size_t)(mixed ^ (mixed >> 32)) & mask;
  while (counts.table[slot].frequency && (counts.table[slot].left != left || counts.table[slot].right != right))
    slot = (slot + 1) & mask;
  return &counts.table[slot];
}

/** @brief Accumulate an adjacent pair frequency with overflow checking. */
static datamunge_status count_pair(PairCounts* counts, size_t left, size_t right, uint64_t frequency) {
  if (counts->used >= counts->size / 2) {
    if (counts->size > SIZE_MAX / sizeof(PairCount) / 2) return too_large();
    PairCounts next = {NULL, counts->size ? counts->size * 2 : 32, counts->used};
    next.table = datamunge_calloc(next.size, sizeof(*next.table));
    if (!next.table) return no_memory();
    for (size_t i = 0; i < counts->size; ++i) {
      const PairCount entry = counts->table[i];
      if (entry.frequency) *pair_bucket(next, entry.left, entry.right) = entry;
    }
    datamunge_free(counts->table);
    *counts = next;
  }
  PairCount* entry = pair_bucket(*counts, left, right);
  if (frequency > UINT64_MAX - entry->frequency) return invalid("BPE pair frequency overflow");
  if (!entry->frequency) {
    *entry = (PairCount){left, right, 0};
    ++counts->used;
  }
  entry->frequency += frequency;
  return DATAMUNGE_OK;
}

/** @brief Compare pair strings using the deterministic frequency-tie order. */
static bool pair_before(PairCount left, PairCount right, const datamunge_text* symbols) {
  const int order = compare_text(symbols[left.left], symbols[right.left]);
  return order ? order < 0 : compare_text(symbols[left.right], symbols[right.right]) < 0;
}

/** @brief Count weighted pairs, choose a winner, and apply one merge when its count qualifies. */
static datamunge_status train_merge(
    datamunge_nn_Bpe* model, TrainingWord* words, size_t count, uint64_t min_count, PairCounts* counts) {
  if (counts->table) memset(counts->table, 0, counts->size * sizeof(*counts->table));
  counts->used = 0;
  for (size_t i = 0; i < count; ++i) {
    const TrainingWord word = words[i];
    for (size_t j = 1; j < word.count; ++j)
      DATAMUNGE_TRY(count_pair(counts, word.ids[j - 1], word.ids[j], word.weight));
  }
  PairCount best = {0};
  for (size_t i = 0; i < counts->size; ++i) {
    const PairCount entry = counts->table[i];
    if (entry.frequency >= min_count &&
        (entry.frequency > best.frequency || (entry.frequency == best.frequency &&
         pair_before(entry, best, model->symbols.tokens)))) best = entry;
  }
  if (best.frequency) {
    DATAMUNGE_TRY(add_merge(model, best.left, best.right));
    for (size_t i = 0; i < count; ++i)
      words[i].count = apply_merge(words[i].ids, words[i].count, model->rules[model->count - 1]);
  }
  return DATAMUNGE_OK;
}

/** @brief Width of a previously validated UTF-8 scalar. */
static size_t valid_width(char lead) {
  const uint8_t byte = (uint8_t)lead;
  return byte < 0x80 ? 1 : byte < 0xe0 ? 2 : byte < 0xf0 ? 3 : 4;
}

/** @brief Validate a weighted training word and build its indexed scalar sequence. */
static datamunge_status read_corpus_word(Symbols* symbols, datamunge_nn_WeightedWord entry, TrainingWord* word) {
  if (!entry.count) return invalid("BPE corpus keys must be nonempty words");
  size_t chars;
  DATAMUNGE_TRY(validate_text(entry.word, &chars));
  size_t at = 0;
  if (!chars || next_word(entry.word, &at).size != entry.word.size)
    return invalid("BPE corpus keys must be nonempty words");
  if (chars >= SIZE_MAX / sizeof(*word->ids)) return too_large();
  word->ids = datamunge_alloc((chars + 1) * sizeof(*word->ids));
  if (!word->ids) return no_memory();
  word->weight = entry.count;
  for (at = 0; at < entry.word.size;) {
    const size_t width = valid_width(entry.word.data[at]);
    DATAMUNGE_TRY(intern(symbols, datamunge_text_n(entry.word.data + at, width), &word->ids[word->count++]));
    at += width;
  }
  word->ids[word->count++] = 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_Bpe_train(
    const datamunge_nn_WeightedWord* corpus, size_t count, size_t max_merges,
    uint64_t min_count, datamunge_nn_Bpe** out) {
  if (!out) return invalid("missing BPE model destination");
  *out = NULL;
  if (!corpus || !count || !min_count) return invalid("BPE needs a corpus and positive minimum count");
  if (count > SIZE_MAX / sizeof(TrainingWord)) return too_large();
  TrainingWord* words = datamunge_calloc(count, sizeof(*words));
  if (!words) return no_memory();
  datamunge_nn_Bpe* model = NULL;
  PairCounts counts = {0};
  datamunge_status status = new_bpe(&model);
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i)
    status = read_corpus_word(&model->symbols, corpus[i], &words[i]);
  if (status == DATAMUNGE_OK) {
    model->alphabet_count = model->symbols.count - 1;
    while (status == DATAMUNGE_OK && model->count < max_merges) {
      const size_t before = model->count;
      status = train_merge(model, words, count, min_count, &counts);
      if (before == model->count) break;
    }
  }
  if (status == DATAMUNGE_OK) status = intern(&model->symbols, unknown, &model->unknown_id);
  datamunge_free(counts.table);
  for (size_t i = 0; i < count; ++i) datamunge_free(words[i].ids);
  datamunge_free(words);
  if (status == DATAMUNGE_OK) *out = model;
  else datamunge_nn_Bpe_free(model);
  return status;
}

datamunge_status datamunge_nn_Bpe_encode_word(
    const datamunge_nn_Bpe* model, datamunge_text word, datamunge_nn_TokenVisitor visitor, void* context) {
  if (!visitor) return invalid("missing token visitor");
  size_t chars;
  DATAMUNGE_TRY(validate_text(word, &chars));
  if (!chars) return DATAMUNGE_OK;
  if (!model) {
    for (size_t i = 0; i < chars; ++i) DATAMUNGE_TRY(visitor(context, unknown));
    return visitor(context, end_word);
  }
  size_t local[128];
  if (chars >= SIZE_MAX / sizeof(*local)) return too_large();
  size_t* ids = chars < sizeof(local) / sizeof(*local) ? local : datamunge_alloc((chars + 1) * sizeof(*ids));
  if (!ids) return no_memory();
  size_t count = 0;
  for (size_t at = 0; at < word.size;) {
    const size_t width = valid_width(word.data[at]);
    const size_t id = find_symbol(&model->symbols, datamunge_text_n(word.data + at, width));
    ids[count++] = id <= model->alphabet_count ? id : model->unknown_id;
    at += width;
  }
  ids[count++] = 0;
  for (size_t i = 0; i < model->count; ++i) count = apply_merge(ids, count, model->rules[i]);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i)
    status = visitor(context, model->symbols.tokens[ids[i]]);
  if (ids != local) datamunge_free(ids);
  return status;
}

/** @brief Sort alphabet entries in the order used by the wire format. */
static int compare_symbols(const void* left, const void* right) {
  return compare_text(*(const datamunge_text*)left, *(const datamunge_text*)right);
}

/** @brief Append a token with quote and backslash escaping. */
static void append_quoted(datamunge_text_buffer* buffer, datamunge_text token) {
  datamunge_text_append(buffer, datamunge_text_n("\"", 1));
  size_t start = 0;
  for (size_t i = 0; i < token.size; ++i) {
    if (token.data[i] == '"' || token.data[i] == '\\') {
      datamunge_text_append(buffer, datamunge_text_n(token.data + start, i - start));
      datamunge_text_append(buffer, datamunge_text_n("\\", 1));
      start = i;
    }
  }
  datamunge_text_append(buffer, datamunge_text_n(token.data + start, token.size - start));
  datamunge_text_append(buffer, datamunge_text_n("\"", 1));
}

datamunge_status datamunge_nn_Bpe_save(const datamunge_nn_Bpe* model, char** out, size_t* size) {
  if (!out || !size) return invalid("missing BPE text destination");
  *out = NULL;
  *size = 0;
  const size_t chars = model ? model->alphabet_count : 0;
  const size_t merges = model ? model->count : 0;
  datamunge_text_buffer buffer = {0};
  datamunge_text_appendf(&buffer, "TFLOW_BPE_V1 %zu %zu\n", chars, merges);
  if (chars) {
    datamunge_text* alphabet = datamunge_alloc(chars * sizeof(*alphabet));
    if (!alphabet) {
      datamunge_text_buffer_free(&buffer);
      return no_memory();
    }
    memcpy(alphabet, model->symbols.tokens + 1, chars * sizeof(*alphabet));
    qsort(alphabet, chars, sizeof(*alphabet), compare_symbols);
    for (size_t i = 0; i < chars; ++i) {
      append_quoted(&buffer, alphabet[i]);
      datamunge_text_append(&buffer, datamunge_text_n("\n", 1));
    }
    datamunge_free(alphabet);
  }
  for (size_t i = 0; i < merges; ++i) {
    append_quoted(&buffer, model->pairs[i].left);
    datamunge_text_append(&buffer, datamunge_text_n(" ", 1));
    append_quoted(&buffer, model->pairs[i].right);
    datamunge_text_append(&buffer, datamunge_text_n("\n", 1));
  }
  const size_t bytes = buffer.size;
  DATAMUNGE_TRY(datamunge_text_take(&buffer, out));
  *size = bytes;
  return DATAMUNGE_OK;
}

/** @brief Parse an optionally signed decimal count with unsigned stream semantics. */
static bool read_size(datamunge_text text, size_t* at, size_t* out) {
  skip_space(text, at);
  bool negative = false;
  if (*at < text.size && (text.data[*at] == '+' || text.data[*at] == '-')) {
    negative = text.data[*at] == '-';
    ++*at;
  }
  const size_t start = *at;
  size_t value = 0;
  while (*at < text.size && text.data[*at] >= '0' && text.data[*at] <= '9') {
    const size_t digit = (size_t)(text.data[*at] - '0');
    if (value > (SIZE_MAX - digit) / 10) return false;
    value = value * 10 + digit;
    ++*at;
  }
  *out = negative ? (size_t)0 - value : value;
  return *at != start;
}

/** @brief Read a plain or quoted token, borrowing bytes or unescaping into scratch space. */
static datamunge_status read_token(
    datamunge_text text, size_t* at, datamunge_text_buffer* scratch, datamunge_text* out, const char* message) {
  skip_space(text, at);
  if (*at == text.size) return invalid(message);
  if (text.data[*at] != '"') {
    *out = next_word(text, at);
    return DATAMUNGE_OK;
  }
  size_t start = ++*at;
  bool escaped = false;
  scratch->size = 0;
  while (*at < text.size) {
    const char byte = text.data[*at];
    if (byte == '"') {
      datamunge_text chunk = datamunge_text_n(text.data + start, *at - start);
      ++*at;
      if (escaped) {
        datamunge_text_append(scratch, chunk);
        if (scratch->failed) return no_memory();
        chunk = datamunge_text_n(scratch->data, scratch->size);
      }
      *out = chunk;
      return DATAMUNGE_OK;
    }
    if (byte == '\\') {
      escaped = true;
      datamunge_text_append(scratch, datamunge_text_n(text.data + start, *at - start));
      if (++*at == text.size) break;
      start = *at;
    }
    ++*at;
  }
  return invalid(message);
}

/** @brief Require a unique, valid Unicode scalar for each declared alphabet entry. */
static datamunge_status read_alphabet(
    datamunge_nn_Bpe* model, datamunge_text text, size_t* at, size_t count, datamunge_text_buffer* scratch) {
  for (size_t i = 0; i < count; ++i) {
    datamunge_text token;
    DATAMUNGE_TRY(read_token(text, at, scratch, &token, "invalid BPE alphabet"));
    size_t chars;
    DATAMUNGE_TRY(validate_text(token, &chars));
    if (chars != 1 || find_symbol(&model->symbols, token) != SIZE_MAX) return invalid("invalid BPE alphabet");
    size_t id;
    DATAMUNGE_TRY(intern(&model->symbols, token, &id));
  }
  model->alphabet_count = count;
  return DATAMUNGE_OK;
}

/** @brief Load pair rules in order, accepting only tokens already available at each rank. */
static datamunge_status read_merges(
    datamunge_nn_Bpe* model, datamunge_text text, size_t* at, size_t count, datamunge_text_buffer* scratch) {
  const char* message = "invalid BPE merge dependency";
  for (size_t i = 0; i < count; ++i) {
    datamunge_text token;
    DATAMUNGE_TRY(read_token(text, at, scratch, &token, message));
    const size_t left = find_symbol(&model->symbols, token);
    DATAMUNGE_TRY(read_token(text, at, scratch, &token, message));
    const size_t right = find_symbol(&model->symbols, token);
    if (left == SIZE_MAX || right == SIZE_MAX) return invalid(message);
    DATAMUNGE_TRY(add_merge(model, left, right));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_Bpe_load(datamunge_text text, datamunge_nn_Bpe** out) {
  if (!out) return invalid("missing BPE model destination");
  *out = NULL;
  if (!text.data && text.size) return invalid("missing BPE model text");
  size_t at = 0, chars, merges;
  if (!same_text(next_word(text, &at), bpe_magic) || !read_size(text, &at, &chars) ||
      !read_size(text, &at, &merges) || !chars || chars > 1000000 || merges > 1000000)
    return invalid("invalid BPE model header");
  datamunge_nn_Bpe* model = NULL;
  DATAMUNGE_TRY(new_bpe(&model));
  datamunge_text_buffer scratch = {0};
  datamunge_status status = read_alphabet(model, text, &at, chars, &scratch);
  if (status == DATAMUNGE_OK) status = read_merges(model, text, &at, merges, &scratch);
  datamunge_text_buffer_free(&scratch);
  if (status == DATAMUNGE_OK) {
    skip_space(text, &at);
    status = at == text.size ? intern(&model->symbols, unknown, &model->unknown_id) : invalid("trailing BPE model data");
  }
  if (status == DATAMUNGE_OK) *out = model;
  else datamunge_nn_Bpe_free(model);
  return status;
}

/** @brief One byte edge and optional terminal in the vocabulary trie. */
typedef struct PieceNode {
  size_t child;       /**< First outgoing edge, or zero. */
  size_t sibling;     /**< Next edge of the same parent, or zero. */
  size_t id_plus_one; /**< Vocabulary ID plus one at a terminal, or zero. */
  uint8_t byte;       /**< Incoming byte edge. */
} PieceNode;

/** @brief Native WordPiece encoder with a byte trie over the supplied vocabulary. */
struct datamunge_nn_WordPiece {
  datamunge_text* vocabulary; /**< Owned tokens indexed by vocabulary ID. */
  size_t count;              /**< Vocabulary size. */
  size_t max_chars;          /**< Maximum Unicode scalar count per input word. */
  PieceNode* nodes;          /**< Trie with its root at index zero. */
  size_t node_count;         /**< Number of used nodes. */
  size_t node_capacity;      /**< Number of allocated nodes. */
  size_t continuation;       /**< Node for the ## prefix, or zero when absent. */
};

/** @brief Find an outgoing byte edge, with zero denoting a missing edge. */
static size_t piece_child(const PieceNode* nodes, size_t parent, uint8_t byte) {
  size_t child = nodes[parent].child;
  while (child && nodes[child].byte != byte) child = nodes[child].sibling;
  return child;
}

/** @brief Append a trie node and return its stable array index. */
static datamunge_status piece_node(datamunge_nn_WordPiece* model, PieceNode node, size_t* index) {
  if (model->node_count == model->node_capacity) {
    datamunge_status status = DATAMUNGE_OK;
    PieceNode* nodes = grow(model->nodes, &model->node_capacity, sizeof(*nodes), &status);
    if (!nodes) return status;
    model->nodes = nodes;
  }
  *index = model->node_count++;
  model->nodes[*index] = node;
  return DATAMUNGE_OK;
}

/** @brief Insert one valid unique vocabulary piece and copy its bytes into owned storage. */
static datamunge_status add_piece(datamunge_nn_WordPiece* model, datamunge_text token) {
  size_t chars;
  DATAMUNGE_TRY(validate_text(token, &chars));
  if (!chars) return invalid("empty/duplicate WordPiece token");
  size_t parent = 0;
  for (size_t i = 0; i < token.size; ++i) {
    const uint8_t byte = (uint8_t)token.data[i];
    size_t child = piece_child(model->nodes, parent, byte);
    if (!child) {
      DATAMUNGE_TRY(piece_node(model, (PieceNode){0, model->nodes[parent].child, 0, byte}, &child));
      model->nodes[parent].child = child;
    }
    parent = child;
  }
  if (model->nodes[parent].id_plus_one) return invalid("empty/duplicate WordPiece token");
  char* owned = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(token, &owned));
  model->vocabulary[model->count++] = datamunge_text_n(owned, token.size);
  model->nodes[parent].id_plus_one = model->count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_WordPiece_create(
    const datamunge_text* vocabulary, size_t count, size_t max_chars, datamunge_nn_WordPiece** out) {
  if (!out) return invalid("missing WordPiece destination");
  *out = NULL;
  if (!vocabulary || count < 2 || !max_chars || !same_text(vocabulary[0], padding) || !same_text(vocabulary[1], unknown))
    return invalid("WordPiece needs PAD=0, UNK=1 and positive max length");
  if (count - 1 > INT32_MAX || count > SIZE_MAX / sizeof(*vocabulary)) return too_large();
  datamunge_nn_WordPiece* model = datamunge_calloc(1, sizeof(*model));
  if (!model) return no_memory();
  model->max_chars = max_chars;
  model->vocabulary = datamunge_alloc(count * sizeof(*model->vocabulary));
  size_t root;
  datamunge_status status = model->vocabulary ? piece_node(model, (PieceNode){0}, &root) : no_memory();
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i)
    status = add_piece(model, vocabulary[i]);
  if (status == DATAMUNGE_OK) {
    const size_t prefix = piece_child(model->nodes, 0, '#');
    model->continuation = prefix ? piece_child(model->nodes, prefix, '#') : 0;
    *out = model;
  } else {
    datamunge_nn_WordPiece_free(model);
  }
  return status;
}

const datamunge_text* datamunge_nn_WordPiece_vocabulary(const datamunge_nn_WordPiece* model, size_t* count) {
  if (count) *count = model ? model->count : 0;
  return model ? model->vocabulary : NULL;
}

void datamunge_nn_WordPiece_free(datamunge_nn_WordPiece* model) {
  if (!model) return;
  for (size_t i = 0; i < model->count; ++i) datamunge_free((void*)model->vocabulary[i].data);
  datamunge_free(model->vocabulary);
  datamunge_free(model->nodes);
  datamunge_free(model);
}

/** @brief Find longest pieces, replacing all partial matches with UNK if a suffix fails. */
static size_t match_pieces(const datamunge_nn_WordPiece* model, datamunge_text word, int32_t* ids) {
  size_t used = 0;
  for (size_t start = 0; start < word.size;) {
    size_t node = start ? model->continuation : 0;
    size_t found = 0, end = start;
    if (!start || node) {
      for (size_t i = start; i < word.size; ++i) {
        node = piece_child(model->nodes, node, (uint8_t)word.data[i]);
        if (!node) break;
        if (model->nodes[node].id_plus_one) {
          found = model->nodes[node].id_plus_one;
          end = i + 1;
        }
      }
    }
    if (!found) {
      ids[0] = 1;
      return 1;
    }
    ids[used++] = (int32_t)(found - 1);
    start = end;
  }
  return used;
}

/** @brief Validate one word, apply the scalar limit, and deliver the matched IDs. */
static datamunge_status encode_piece_word(
    const datamunge_nn_WordPiece* model, datamunge_text word, datamunge_nn_TokenIdVisitor visitor, void* context) {
  size_t chars;
  DATAMUNGE_TRY(validate_text(word, &chars));
  if (chars > model->max_chars) return visitor(context, 1);
  int32_t local[128];
  if (chars > SIZE_MAX / sizeof(*local)) return too_large();
  int32_t* ids = chars <= sizeof(local) / sizeof(*local) ? local : datamunge_alloc(chars * sizeof(*ids));
  if (!ids) return no_memory();
  const size_t count = match_pieces(model, word, ids);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i) status = visitor(context, ids[i]);
  if (ids != local) datamunge_free(ids);
  return status;
}

datamunge_status datamunge_nn_WordPiece_encode(
    const datamunge_nn_WordPiece* model, datamunge_text text, bool sentence,
    datamunge_nn_TokenIdVisitor visitor, void* context) {
  if (!model || !visitor) return invalid("missing WordPiece encoder or visitor");
  if (!sentence) return encode_piece_word(model, text, visitor, context);
  size_t chars;
  DATAMUNGE_TRY(validate_text(text, &chars));
  size_t at = 0;
  for (datamunge_text word = next_word(text, &at); word.size; word = next_word(text, &at))
    DATAMUNGE_TRY(encode_piece_word(model, word, visitor, context));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_pad_tokens(
    const datamunge_nn_TokenSequence* sequences, size_t count, size_t max_length, int32_t* ids, float* mask) {
  if (!sequences || !count || !max_length) return invalid("token batching needs sequences and positive max length");
  if (!ids || !mask) return invalid("missing token batch output");
  if (count > SIZE_MAX / sizeof(*sequences) || count > SIZE_MAX / sizeof(*ids) / max_length ||
      count > SIZE_MAX / sizeof(*mask) / max_length) return too_large();
  for (size_t i = 0; i < count; ++i) {
    const size_t kept = sequences[i].count < max_length ? sequences[i].count : max_length;
    if (kept && !sequences[i].ids) return invalid("missing token sequence IDs");
    for (size_t j = 0; j < kept; ++j) {
      if (sequences[i].ids[j] < 0) return invalid("negative token ID");
      ids[j] = sequences[i].ids[j];
      mask[j] = 1.0f;
    }
    for (size_t j = kept; j < max_length; ++j) {
      ids[j] = 0;
      mask[j] = 0.0f;
    }
    ids += max_length;
    mask += max_length;
  }
  return DATAMUNGE_OK;
}
