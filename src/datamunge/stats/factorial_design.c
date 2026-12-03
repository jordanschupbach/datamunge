/** @file factorial_design.c
 *  @brief Bit-mask effects, generated columns and defining-relation cosets for two-level designs. */
#include <datamunge/stats/factorial_design.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Factor letters A..Z without I, as in FrF2. */
static const char letters[] = "ABCDEFGHJKLMNOPQRSTUVWXYZ";

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "factorial design: out of memory"); }

/* Name of an effect mask, letters in factor order (mask below 2^25). */
static char* word(uint32_t mask) {
  char buf[33];
  size_t len = 0;
  for (size_t j = 0; mask >> j; ++j)
    if (mask >> j & 1U) buf[len++] = letters[j];
  char* out = (char*)datamunge_alloc(len + 1);
  if (out) {
    memcpy(out, buf, len);
    out[len] = '\0';
  }
  return out;
}

static int letter_index(char name) {
  for (int j = 0; letters[j]; ++j)
    if (letters[j] == name) return j;
  return -1;
}

static int popcount32(uint32_t x) {
  int c = 0;
  for (; x; x &= x - 1) ++c;
  return c;
}

/* Length, then alphabetical (std::string comparison of ASCII letters). */
static int shorter_first(const char* a, const char* b) {
  const size_t la = strlen(a), lb = strlen(b);
  if (la != lb) return la < lb ? -1 : 1;
  return strcmp(a, b);
}

static int cmp_words(const void* a, const void* b) { return shorter_first(*(char* const*)a, *(char* const*)b); }

static void free_words(char** w, size_t n) {
  if (!w) return;
  for (size_t i = 0; i < n; ++i) datamunge_free(w[i]);
  datamunge_free(w);
}

void datamunge_stats_TwoLevelDesign_clear(datamunge_stats_TwoLevelDesign* design) {
  if (!design) return;
  datamunge_free(design->runs);
  free_words(design->factors, design->factor_count);
  free_words(design->generators, design->generator_count);
  free_words(design->defining_relation, design->defining_relation_count);
  datamunge_free(design->word_length_pattern);
  memset(design, 0, sizeof *design);
}

/* Builds a design from the factor count and generator masks over the base factors. */
static datamunge_status build(size_t factors, const uint32_t* generator_masks, size_t q,
                              datamunge_stats_TwoLevelDesign* out) {
  const size_t p = factors - q, n = (size_t)1 << p;
  const size_t relation = ((size_t)1 << q) - 1;
  datamunge_stats_TwoLevelDesign d;
  memset(&d, 0, sizeof d);
  d.run_count = n;
  d.factor_count = factors;
  d.generator_count = q;
  d.defining_relation_count = relation;
  d.word_length_pattern_size = factors >= 3 ? factors - 2 : 0;
  d.runs = (double*)datamunge_calloc(n * factors, sizeof(double));
  d.factors = (char**)datamunge_calloc(factors, sizeof(char*));
  d.generators = (char**)datamunge_calloc(q ? q : 1, sizeof(char*));
  d.defining_relation = (char**)datamunge_calloc(relation ? relation : 1, sizeof(char*));
  d.word_length_pattern = (size_t*)datamunge_calloc(d.word_length_pattern_size ? d.word_length_pattern_size : 1,
                                                    sizeof(size_t));
  uint32_t* words = (uint32_t*)datamunge_calloc(q ? q : 1, sizeof(uint32_t));
  if (!d.runs || !d.factors || !d.generators || !d.defining_relation || !d.word_length_pattern || !words) goto oom;
  for (size_t j = 0; j < factors; ++j) {
    d.factors[j] = (char*)datamunge_alloc(2);
    if (!d.factors[j]) goto oom;
    d.factors[j][0] = letters[j];
    d.factors[j][1] = '\0';
  }
  for (size_t r = 0; r < n; ++r) {
    double* row = d.runs + r * factors;
    for (size_t j = 0; j < p; ++j) row[j] = (r >> j & 1U) ? 1.0 : -1.0;
    for (size_t g = 0; g < q; ++g) {
      double product = 1;
      for (size_t j = 0; j < p; ++j)
        if (generator_masks[g] >> j & 1U) product *= row[j];
      row[p + g] = product;
    }
  }
  for (size_t g = 0; g < q; ++g) {
    char* w = word(generator_masks[g]);
    if (!w) goto oom;
    const size_t len = strlen(w);
    d.generators[g] = (char*)datamunge_alloc(len + 3);
    if (!d.generators[g]) {
      datamunge_free(w);
      goto oom;
    }
    d.generators[g][0] = letters[p + g];
    d.generators[g][1] = '=';
    memcpy(d.generators[g] + 2, w, len + 1);
    datamunge_free(w);
    words[g] = generator_masks[g] | ((uint32_t)1 << (p + g));
  }
  for (uint32_t subset = 1; subset < ((uint32_t)1 << q); ++subset) {
    uint32_t product = 0;
    for (size_t g = 0; g < q; ++g)
      if (subset >> g & 1U) product ^= words[g];
    d.defining_relation[subset - 1] = word(product);
    if (!d.defining_relation[subset - 1]) goto oom;
  }
  /* The words are distinct, so the order is unique. */
  qsort(d.defining_relation, relation, sizeof(char*), cmp_words);
  for (size_t i = 0; i < relation; ++i) {
    const size_t len = strlen(d.defining_relation[i]);
    if (len >= 3) ++d.word_length_pattern[len - 3];
  }
  d.resolution = relation == 0 ? 0 : strlen(d.defining_relation[0]);
  datamunge_free(words);
  *out = d;
  return DATAMUNGE_OK;
oom:
  datamunge_free(words);
  datamunge_stats_TwoLevelDesign_clear(&d);
  return no_memory();
}

datamunge_status datamunge_stats_full_factorial_design(size_t factors, datamunge_stats_TwoLevelDesign* out) {
  if (factors < 1 || factors > 20)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "full_factorial_design: need 1 to 20 factors");
  return build(factors, NULL, 0, out);
}

datamunge_status datamunge_stats_fractional_factorial_design(size_t factors, const datamunge_text* generators,
                                                             size_t q, datamunge_stats_TwoLevelDesign* out) {
  if (factors < 2 || factors > 20)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fractional_factorial_design: need 2 to 20 factors");
  if (q == 0 || q >= factors)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fractional_factorial_design: need between 1 and k-1 generators");
  const size_t p = factors - q;
  uint32_t masks[20];
  for (size_t g = 0; g < q; ++g) {
    uint32_t mask = 0;
    for (size_t i = 0; i < generators[g].size; ++i) {
      const int j = letter_index(generators[g].data[i]);
      if (j < 0 || (size_t)j >= p)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "fractional_factorial_design: generator letters must name base factors");
      if (mask >> j & 1U)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fractional_factorial_design: repeated letter in a generator");
      mask |= (uint32_t)1 << j;
    }
    if (popcount32(mask) < 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "fractional_factorial_design: generator words need at least two letters");
    for (size_t h = 0; h < g; ++h)
      if (masks[h] == mask)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fractional_factorial_design: generator words must be distinct");
    masks[g] = mask;
  }
  return build(factors, masks, q, out);
}

void datamunge_stats_AliasSets_clear(datamunge_stats_AliasSets* sets) {
  if (!sets) return;
  free_words(sets->words, sets->word_count);
  datamunge_free(sets->offsets);
  memset(sets, 0, sizeof *sets);
}

/* (coset key, effect) pairs, ordered by key then effect. */
typedef struct {
  uint32_t key, effect;
} KeyedEffect;

static int cmp_keyed(const void* a, const void* b) {
  const KeyedEffect *x = (const KeyedEffect*)a, *y = (const KeyedEffect*)b;
  if (x->key != y->key) return x->key < y->key ? -1 : 1;
  return (x->effect > y->effect) - (x->effect < y->effect);
}

/* A group of words; groups are ordered by their first word. */
typedef struct {
  char** words;
  size_t count;
} WordGroup;

static int cmp_groups(const void* a, const void* b) {
  return shorter_first(((const WordGroup*)a)->words[0], ((const WordGroup*)b)->words[0]);
}

datamunge_status datamunge_stats_alias_sets(size_t factor_count, const datamunge_text* defining_relation,
                                            size_t word_count, size_t max_order, datamunge_stats_AliasSets* out) {
  const size_t k = factor_count;
  if (max_order < 1 || max_order > k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alias_sets: max_order must be between 1 and the number of factors");
  if (k > 25) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alias_sets: at most 25 factors");
  uint32_t* group = (uint32_t*)datamunge_alloc((word_count + 1) * sizeof(uint32_t));
  if (!group) return no_memory();
  group[0] = 0;
  for (size_t w = 0; w < word_count; ++w) {
    uint32_t mask = 0;
    for (size_t i = 0; i < defining_relation[w].size; ++i) {
      const int j = letter_index(defining_relation[w].data[i]);
      if (j < 0) {
        datamunge_free(group);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alias_sets: unknown factor letter in the defining relation");
      }
      mask |= (uint32_t)1 << j;
    }
    group[w + 1] = mask;
  }
  /* Coset representative: the smallest mask in effect * group. */
  const uint32_t limit = (uint32_t)1 << k;
  size_t count = 0;
  for (uint32_t effect = 1; effect < limit; ++effect)
    if ((size_t)popcount32(effect) <= max_order) ++count;
  KeyedEffect* keyed = (KeyedEffect*)datamunge_alloc((count ? count : 1) * sizeof(KeyedEffect));
  if (!keyed) {
    datamunge_free(group);
    return no_memory();
  }
  size_t used = 0;
  for (uint32_t effect = 1; effect < limit; ++effect) {
    if ((size_t)popcount32(effect) > max_order) continue;
    uint32_t key = effect;
    for (size_t g = 0; g <= word_count; ++g) {
      const uint32_t e = effect ^ group[g];
      key = e < key ? e : key;
    }
    if (key == 0) continue; /* aliased with the mean */
    keyed[used].key = key;
    keyed[used].effect = effect;
    ++used;
  }
  datamunge_free(group);
  qsort(keyed, used, sizeof(KeyedEffect), cmp_keyed);
  /* Keep cosets with more than one member. */
  size_t groups = 0, words = 0;
  for (size_t i = 0; i < used;) {
    size_t j = i;
    while (j < used && keyed[j].key == keyed[i].key) ++j;
    if (j - i > 1) ++groups, words += j - i;
    i = j;
  }
  datamunge_stats_AliasSets r;
  memset(&r, 0, sizeof r);
  WordGroup* list = (WordGroup*)datamunge_calloc(groups ? groups : 1, sizeof(WordGroup));
  char** all = (char**)datamunge_calloc(words ? words : 1, sizeof(char*));
  r.offsets = (size_t*)datamunge_calloc(groups + 1, sizeof(size_t));
  r.words = (char**)datamunge_calloc(words ? words : 1, sizeof(char*));
  size_t made = 0;
  datamunge_status s = DATAMUNGE_OK;
  if (!list || !all || !r.offsets || !r.words) {
    s = no_memory();
    goto done;
  }
  for (size_t i = 0, g = 0; i < used;) {
    size_t j = i;
    while (j < used && keyed[j].key == keyed[i].key) ++j;
    if (j - i > 1) {
      list[g].words = all + made;
      list[g].count = j - i;
      for (size_t m = i; m < j; ++m) {
        all[made] = word(keyed[m].effect);
        if (!all[made]) {
          s = no_memory();
          goto done;
        }
        ++made;
      }
      /* Members are distinct effects: their order is unique. */
      qsort(list[g].words, list[g].count, sizeof(char*), cmp_words);
      ++g;
    }
    i = j;
  }
  qsort(list, groups, sizeof(WordGroup), cmp_groups);
  for (size_t g = 0, w = 0; g < groups; ++g) {
    r.offsets[g] = w;
    for (size_t m = 0; m < list[g].count; ++m) r.words[w++] = list[g].words[m];
  }
  r.offsets[groups] = words;
  r.word_count = words;
  r.group_count = groups;
  made = 0; /* ownership moved to r.words */
done:
  if (all)
    for (size_t i = 0; i < made; ++i) datamunge_free(all[i]);
  datamunge_free(all);
  datamunge_free(list);
  datamunge_free(keyed);
  if (s != DATAMUNGE_OK) {
    datamunge_free(r.offsets);
    datamunge_free(r.words);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}
