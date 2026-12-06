/** @file genetic_programming.c
 *  @brief Program evaluation, representation-specific variation and budgeted genetic search
 *         (see genetic_programming.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/genetic_programming.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_optim_ProgramInstruction instruction;

enum { CONSTANT = DATAMUNGE_OPTIM_PROGRAM_CONSTANT,
       ADD = DATAMUNGE_OPTIM_PROGRAM_ADD,
       SUBTRACT = DATAMUNGE_OPTIM_PROGRAM_SUBTRACT,
       MULTIPLY = DATAMUNGE_OPTIM_PROGRAM_MULTIPLY,
       DIVIDE = DATAMUNGE_OPTIM_PROGRAM_DIVIDE,
       SINE = DATAMUNGE_OPTIM_PROGRAM_SINE,
       COSINE = DATAMUNGE_OPTIM_PROGRAM_COSINE };

enum { TREE = DATAMUNGE_OPTIM_PROGRAM_SEARCH_TREE,
       CARTESIAN = DATAMUNGE_OPTIM_PROGRAM_SEARCH_CARTESIAN,
       GENE = DATAMUNGE_OPTIM_PROGRAM_SEARCH_GENE_EXPRESSION };

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "genetic programming: out of memory");
}

/* Operand count of a known operation; SIZE_MAX for an unknown one. */
static size_t arity(int operation) {
  switch (operation) {
    case CONSTANT: return 0;
    case SINE:
    case COSINE: return 1;
    case ADD:
    case SUBTRACT:
    case MULTIPLY:
    case DIVIDE: return 2;
    default: return SIZE_MAX;
  }
}

datamunge_status datamunge_optim_genetic_program_validate(size_t inputs, instruction* instructions, size_t count,
                                                          size_t output) {
  if (inputs == 0 || count > SIZE_MAX - inputs || output >= inputs + count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid genetic program input or output size");
  for (size_t i = 0; i < count; ++i) {
    instruction* in = &instructions[i];
    const size_t n = arity(in->operation);
    if (n == SIZE_MAX) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Unknown program operation");
    if ((n == 0 && !isfinite(in->literal)) || (n > 0 && in->first >= inputs + i) || (n > 1 && in->second >= inputs + i))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid genetic program instruction");
    if (n < 2) in->second = 0;
    if (n == 0) in->first = 0;
  }
  return DATAMUNGE_OK;
}

/* One protected operation on earlier slots, saturated to the finite double range. */
static double execute(const instruction* in, const double* values) {
  const long double max_value = DBL_MAX;
  if (in->operation == CONSTANT) return in->literal;
  const long double a = values[in->first];
  const long double b = values[in->second];
  long double result = 0;
  switch (in->operation) {
    case ADD: result = a + b; break;
    case SUBTRACT: result = a - b; break;
    case MULTIPLY: result = a * b; break;
    case DIVIDE: result = fabsl(b) < 1e-12L ? a : a / b; break;
    case SINE: result = sinl(a); break;
    case COSINE: result = cosl(a); break;
    default: break;
  }
  return (double)(result < -max_value ? -max_value : (max_value < result ? max_value : result));
}

datamunge_status datamunge_optim_genetic_program_evaluate(size_t inputs, const instruction* instructions, size_t count,
                                                          size_t output, const double* input, size_t input_size,
                                                          double* out) {
  bool finite = input_size == inputs;
  for (size_t i = 0; i < input_size && finite; ++i) finite = isfinite(input[i]);
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid genetic program input values");
  if (count > SIZE_MAX / sizeof(double) - inputs) return no_memory();
  double* values = datamunge_alloc((inputs + count) * sizeof *values);
  if (!values) return no_memory();
  if (inputs) memcpy(values, input, inputs * sizeof *values);
  for (size_t i = 0; i < count; ++i) values[inputs + i] = execute(&instructions[i], values);
  const size_t size = inputs + count;
  if (output >= size) {
    datamunge_free(values);
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE,
                           "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", output, size);
  }
  *out = values[output];
  datamunge_free(values);
  return DATAMUNGE_OK;
}

datamunge_optim_ProgramSearchOptions datamunge_optim_ProgramSearchOptions_default(void) {
  datamunge_optim_ProgramSearchOptions o = {1000, 42, TREE, 1, 6, 32, 0.15, 0.8};
  return o;
}

void datamunge_optim_ProgramSearchResult_free(datamunge_optim_ProgramSearchResult* r) {
  if (!r) return;
  datamunge_free(r->instructions);
  memset(r, 0, sizeof *r);
}

/* ------------------------------------------------------------------ genomes */

/* A function symbol or terminal of a prefix tree or head-tail gene. */
typedef struct symbol {
  int op;
  bool variable;
  size_t input;
  double literal;
} symbol;

typedef struct symvec {
  symbol* data;
  size_t size, cap;
} symvec;

typedef struct instvec {
  instruction* data;
  size_t size, cap;
} instvec;

typedef struct genome {
  symvec symbols;
  instvec graph;
  size_t output;
  double loss;
} genome;

static datamunge_status grow(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 8;
  while (c < need) {
    if (c > SIZE_MAX / 2 / elem) return no_memory();
    c *= 2;
  }
  void* p = datamunge_realloc(*data, c * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = c;
  return DATAMUNGE_OK;
}

static datamunge_status sym_push(symvec* v, symbol s) {
  DATAMUNGE_TRY(grow((void**)&v->data, &v->cap, v->size + 1, sizeof *v->data));
  v->data[v->size++] = s;
  return DATAMUNGE_OK;
}

static datamunge_status sym_append(symvec* v, const symbol* s, size_t n) {
  if (!n) return DATAMUNGE_OK;
  DATAMUNGE_TRY(grow((void**)&v->data, &v->cap, v->size + n, sizeof *v->data));
  memcpy(v->data + v->size, s, n * sizeof *s);
  v->size += n;
  return DATAMUNGE_OK;
}

static datamunge_status inst_push(instvec* v, instruction in) {
  DATAMUNGE_TRY(grow((void**)&v->data, &v->cap, v->size + 1, sizeof *v->data));
  v->data[v->size++] = in;
  return DATAMUNGE_OK;
}

static void genome_free(genome* g) {
  datamunge_free(g->symbols.data);
  datamunge_free(g->graph.data);
  memset(g, 0, sizeof *g);
}

static datamunge_status genome_copy(genome* dst, const genome* src) {
  memset(dst, 0, sizeof *dst);
  dst->output = src->output;
  dst->loss = src->loss;
  if (sym_append(&dst->symbols, src->symbols.data, src->symbols.size) != DATAMUNGE_OK) {
    genome_free(dst);
    return no_memory();
  }
  if (src->graph.size) {
    if (grow((void**)&dst->graph.data, &dst->graph.cap, src->graph.size, sizeof *dst->graph.data) != DATAMUNGE_OK) {
      genome_free(dst);
      return no_memory();
    }
    memcpy(dst->graph.data, src->graph.data, src->graph.size * sizeof *src->graph.data);
    dst->graph.size = src->graph.size;
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ variation */

typedef struct variation {
  const datamunge_optim_ProgramSearchOptions* options;
  datamunge_random_Source rng;
} variation;

static datamunge_status uniform(variation* v, double* u) { return datamunge_random_uniform01(&v->rng, u); }

static datamunge_status pick(variation* v, size_t count, size_t* out) {
  uint64_t x;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&v->rng, 0, count - 1, &x));
  *out = (size_t)x;
  return DATAMUNGE_OK;
}

/* A function (non-terminal positions only) or terminal: input or Gaussian constant. */
static datamunge_status random_symbol(variation* v, bool terminal, symbol* out) {
  double u;
  size_t k;
  memset(out, 0, sizeof *out);
  if (!terminal) {
    DATAMUNGE_TRY(uniform(v, &u));
    if (u < 0.55) {
      DATAMUNGE_TRY(pick(v, 6, &k));
      out->op = (int)(1 + k);
      return DATAMUNGE_OK;
    }
  }
  DATAMUNGE_TRY(uniform(v, &u));
  if (u < 0.6) {
    DATAMUNGE_TRY(pick(v, v->options->input_count, &k));
    out->op = CONSTANT;
    out->variable = true;
    out->input = k;
    return DATAMUNGE_OK;
  }
  out->op = CONSTANT;
  return datamunge_random_normal(&v->rng, &out->literal);
}

/* Appends a random prefix tree of height at most depth. */
static datamunge_status random_tree(variation* v, symvec* symbols, size_t depth) {
  symbol root;
  DATAMUNGE_TRY(random_symbol(v, depth == 1, &root));
  DATAMUNGE_TRY(sym_push(symbols, root));
  for (size_t child = 0; child < arity(root.op); ++child) DATAMUNGE_TRY(random_tree(v, symbols, depth - 1));
  return DATAMUNGE_OK;
}

/* A random Cartesian node over `earlier` available slots. */
static datamunge_status random_node(variation* v, size_t earlier, instruction* out) {
  size_t op, first, second;
  DATAMUNGE_TRY(pick(v, 7, &op));
  DATAMUNGE_TRY(pick(v, earlier, &first));
  DATAMUNGE_TRY(pick(v, earlier, &second));
  out->operation = (int)op;
  out->first = first;
  out->second = second;
  return datamunge_random_normal(&v->rng, &out->literal);
}

/* End (half-open) and node-count height of the prefix subtree at start. */
static size_t tree_geometry(const symbol* symbols, size_t start, size_t* height) {
  size_t end = start + 1, h = 0;
  for (size_t child = 0; child < arity(symbols[start].op); ++child) {
    size_t child_height;
    end = tree_geometry(symbols, end, &child_height);
    if (h < child_height) h = child_height;
  }
  *height = h + 1;
  return end;
}

/* Replaces a random subtree of *tree by donor unless the result exceeds the height limit. */
static datamunge_status replace_subtree(variation* v, symvec* tree, const symbol* donor, size_t donor_size) {
  size_t cut, ignored, height;
  DATAMUNGE_TRY(pick(v, tree->size, &cut));
  const size_t end = tree_geometry(tree->data, cut, &ignored);
  symvec changed = {NULL, 0, 0};
  datamunge_status st = sym_append(&changed, tree->data, cut);
  if (st == DATAMUNGE_OK) st = sym_append(&changed, donor, donor_size);
  if (st == DATAMUNGE_OK) st = sym_append(&changed, tree->data + end, tree->size - end);
  if (st != DATAMUNGE_OK) {
    datamunge_free(changed.data);
    return st;
  }
  tree_geometry(changed.data, 0, &height);
  if (height <= v->options->size) {
    datamunge_free(tree->data);
    *tree = changed;
  } else {
    datamunge_free(changed.data);
  }
  return DATAMUNGE_OK;
}

/* Initial genotype; zero expresses the explicit zero constant. */
static datamunge_status initialize(variation* v, bool zero, genome* out) {
  const datamunge_optim_ProgramSearchOptions* o = v->options;
  memset(out, 0, sizeof *out);
  datamunge_status st = DATAMUNGE_OK;
  if (o->method == CARTESIAN) {
    for (size_t i = 0; i < o->size && st == DATAMUNGE_OK; ++i) {
      instruction node;
      st = random_node(v, o->input_count + i, &node);
      if (st == DATAMUNGE_OK) st = inst_push(&out->graph, node);
    }
    if (st == DATAMUNGE_OK) {
      if (zero) {
        memset(&out->graph.data[0], 0, sizeof out->graph.data[0]);
        out->output = o->input_count;
      } else {
        st = pick(v, o->input_count + o->size, &out->output);
      }
    }
  } else if (o->method == GENE) {
    for (size_t i = 0; i < 2 * o->size + 1 && st == DATAMUNGE_OK; ++i) {
      symbol s;
      st = random_symbol(v, i >= o->size, &s);
      if (st == DATAMUNGE_OK) st = sym_push(&out->symbols, s);
    }
    if (st == DATAMUNGE_OK && zero) memset(&out->symbols.data[0], 0, sizeof out->symbols.data[0]);
  } else if (zero) {
    symbol s;
    memset(&s, 0, sizeof s);
    st = sym_push(&out->symbols, s);
  } else {
    size_t depth;
    st = pick(v, o->size, &depth);
    if (st == DATAMUNGE_OK) st = random_tree(v, &out->symbols, 1 + depth);
  }
  if (st != DATAMUNGE_OK) genome_free(out);
  return st;
}

/* Child of parent (and donor) by representation-specific crossover and mutation. */
static datamunge_status vary_into(variation* v, const genome* donor, genome* out) {
  const datamunge_optim_ProgramSearchOptions* o = v->options;
  double u;
  if (o->method == CARTESIAN) {
    for (size_t i = 0; i < out->graph.size; ++i) {
      instruction* node = &out->graph.data[i];
      const size_t boundary = o->input_count + i;
      DATAMUNGE_TRY(uniform(v, &u));
      if (u < o->mutation) {
        size_t op;
        DATAMUNGE_TRY(pick(v, 7, &op));
        node->operation = (int)op;
        DATAMUNGE_TRY(datamunge_random_normal(&v->rng, &node->literal));
      }
      DATAMUNGE_TRY(uniform(v, &u));
      if (u < o->mutation) DATAMUNGE_TRY(pick(v, boundary, &node->first));
      DATAMUNGE_TRY(uniform(v, &u));
      if (u < o->mutation) DATAMUNGE_TRY(pick(v, boundary, &node->second));
    }
    DATAMUNGE_TRY(uniform(v, &u));
    if (u < o->mutation) DATAMUNGE_TRY(pick(v, o->input_count + o->size, &out->output));
  } else if (o->method == GENE) {
    symbol* s = out->symbols.data;
    const size_t n = out->symbols.size;
    DATAMUNGE_TRY(uniform(v, &u));
    if (u < o->crossover) {
      size_t cut;
      DATAMUNGE_TRY(pick(v, n - 1, &cut));
      ++cut;
      memcpy(s + cut, donor->symbols.data + cut, (donor->symbols.size - cut) * sizeof *s);
    }
    for (size_t i = 0; i < n; ++i) {
      DATAMUNGE_TRY(uniform(v, &u));
      if (u < o->mutation) DATAMUNGE_TRY(random_symbol(v, i >= o->size, &s[i]));
    }
    if (o->size > 1) {
      DATAMUNGE_TRY(uniform(v, &u));
      if (u < o->mutation) {
        size_t from, into;
        DATAMUNGE_TRY(pick(v, o->size, &from));
        DATAMUNGE_TRY(pick(v, o->size - 1, &into));
        ++into;
        size_t count = 3;
        if (o->size - from < count) count = o->size - from;
        if (o->size - into < count) count = o->size - into;
        symbol segment[3];
        memcpy(segment, s + from, count * sizeof *s);
        memmove(s + into + count, s + into, (o->size - count - into) * sizeof *s);
        memcpy(s + into, segment, count * sizeof *s);
      }
    }
  } else {
    DATAMUNGE_TRY(uniform(v, &u));
    if (u < o->crossover) {
      size_t cut, ignored;
      DATAMUNGE_TRY(pick(v, donor->symbols.size, &cut));
      const size_t end = tree_geometry(donor->symbols.data, cut, &ignored);
      DATAMUNGE_TRY(replace_subtree(v, &out->symbols, donor->symbols.data + cut, end - cut));
    }
    DATAMUNGE_TRY(uniform(v, &u));
    if (u < o->mutation) {
      size_t depth;
      DATAMUNGE_TRY(pick(v, o->size, &depth));
      symvec replacement = {NULL, 0, 0};
      datamunge_status st = random_tree(v, &replacement, 1 + depth);
      if (st == DATAMUNGE_OK) st = replace_subtree(v, &out->symbols, replacement.data, replacement.size);
      datamunge_free(replacement.data);
      DATAMUNGE_TRY(st);
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status vary(variation* v, const genome* parent, const genome* donor, genome* out) {
  DATAMUNGE_TRY(genome_copy(out, parent));
  const datamunge_status st = vary_into(v, donor, out);
  if (st != DATAMUNGE_OK) genome_free(out);
  return st;
}

/* ------------------------------------------------------------------ compilation */

/* Postorder compilation of the prefix subtree at *index; *slot receives its result slot. */
static datamunge_status compile_tree(const symbol* tokens, size_t* index, size_t inputs, instvec* out, size_t* slot) {
  const symbol* current = &tokens[(*index)++];
  if (current->variable) {
    *slot = current->input;
    return DATAMUNGE_OK;
  }
  const size_t children = arity(current->op);
  size_t first = 0, second = 0;
  if (children > 0) DATAMUNGE_TRY(compile_tree(tokens, index, inputs, out, &first));
  if (children == 2) DATAMUNGE_TRY(compile_tree(tokens, index, inputs, out, &second));
  *slot = inputs + out->size;
  instruction in = {current->op, first, second, current->literal};
  return inst_push(out, in);
}

/* Breadth-first decoding of a head-tail gene; scratch holds 2 * symbols.size entries. */
static datamunge_status compile_gene(const symvec* symbols, size_t inputs, size_t* scratch, instvec* out,
                                     size_t* output) {
  size_t* first = scratch;
  size_t* slots = scratch + symbols->size;
  size_t end = 1;
  for (size_t i = 0; i < end; ++i) {
    first[i] = end;
    end += arity(symbols->data[i].op);
  }
  for (size_t i = end; i-- > 0;) {
    const symbol* current = &symbols->data[i];
    if (current->variable) {
      slots[i] = current->input;
      continue;
    }
    const size_t count = arity(current->op);
    slots[i] = inputs + out->size;
    instruction in = {current->op, count > 0 ? slots[first[i]] : 0, count == 2 ? slots[first[i] + 1] : 0,
                      current->literal};
    DATAMUNGE_TRY(inst_push(out, in));
  }
  *output = slots[0];
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ search */

typedef struct search {
  variation v;
  datamunge_optim_ProgramObjective objective;
  void* user;
  datamunge_optim_ProgramSearchResult* result;
  instvec program;
  size_t* scratch;
} search;

/* Compiles and scores genome g, keeping the earliest best program. */
static datamunge_status evaluate(search* s, genome* g) {
  const datamunge_optim_ProgramSearchOptions* o = s->v.options;
  s->program.size = 0;
  size_t output = 0;
  if (o->method == CARTESIAN) {
    DATAMUNGE_TRY(grow((void**)&s->program.data, &s->program.cap, g->graph.size, sizeof *s->program.data));
    memcpy(s->program.data, g->graph.data, g->graph.size * sizeof *g->graph.data);
    s->program.size = g->graph.size;
    output = g->output;
  } else if (o->method == GENE) {
    DATAMUNGE_TRY(compile_gene(&g->symbols, o->input_count, s->scratch, &s->program, &output));
  } else {
    size_t index = 0;
    DATAMUNGE_TRY(compile_tree(g->symbols.data, &index, o->input_count, &s->program, &output));
  }
  DATAMUNGE_TRY(datamunge_optim_genetic_program_validate(o->input_count, s->program.data, s->program.size, output));
  double loss = 0;
  DATAMUNGE_TRY(s->objective(s->user, o->input_count, s->program.data, s->program.size, output, &loss));
  if (!isfinite(loss)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Genetic program objective must be finite");
  g->loss = loss;
  datamunge_optim_ProgramSearchResult* r = s->result;
  ++r->evaluations;
  if (loss < r->value) {
    instruction* copy = NULL;
    if (s->program.size) {
      copy = datamunge_alloc(s->program.size * sizeof *copy);
      if (!copy) return no_memory();
      memcpy(copy, s->program.data, s->program.size * sizeof *copy);
    }
    datamunge_free(r->instructions);
    r->instructions = copy;
    r->instruction_count = s->program.size;
    r->output = output;
    r->value = loss;
  }
  return DATAMUNGE_OK;
}

static datamunge_status run_cartesian(search* s) {
  const datamunge_optim_ProgramSearchOptions* o = s->v.options;
  genome parent, retained, candidate;
  memset(&retained, 0, sizeof retained);
  DATAMUNGE_TRY(initialize(&s->v, true, &parent));
  datamunge_status st = evaluate(s, &parent);
  while (st == DATAMUNGE_OK && s->result->evaluations < o->evaluations) {
    st = genome_copy(&retained, &parent);
    for (size_t i = 0; st == DATAMUNGE_OK && i < o->population && s->result->evaluations < o->evaluations; ++i) {
      st = vary(&s->v, &parent, &parent, &candidate);
      if (st != DATAMUNGE_OK) break;
      st = evaluate(s, &candidate);
      if (st == DATAMUNGE_OK && candidate.loss <= retained.loss) {
        genome_free(&retained);
        retained = candidate;
      } else {
        genome_free(&candidate);
      }
    }
    genome_free(&parent);
    parent = retained;
    memset(&retained, 0, sizeof retained);
  }
  genome_free(&parent);
  genome_free(&retained);
  return st;
}

/* Three-way tournament over population[0..size). */
static datamunge_status choose(search* s, const genome* population, size_t size, size_t* winner) {
  DATAMUNGE_TRY(pick(&s->v, size, winner));
  for (int i = 0; i < 2; ++i) {
    size_t candidate;
    DATAMUNGE_TRY(pick(&s->v, size, &candidate));
    if (population[candidate].loss < population[*winner].loss) *winner = candidate;
  }
  return DATAMUNGE_OK;
}

static datamunge_status run_population(search* s) {
  const datamunge_optim_ProgramSearchOptions* o = s->v.options;
  const size_t count = o->evaluations < o->population ? o->evaluations : o->population;
  genome* population = datamunge_calloc(count, sizeof *population);
  genome* next = datamunge_calloc(count, sizeof *next);
  size_t size = 0, next_size = 0;
  datamunge_status st = population && next ? DATAMUNGE_OK : no_memory();
  for (size_t i = 0; st == DATAMUNGE_OK && i < count; ++i) {
    st = initialize(&s->v, i == 0, &population[size]);
    if (st != DATAMUNGE_OK) break;
    ++size;
    st = evaluate(s, &population[size - 1]);
  }
  while (st == DATAMUNGE_OK && s->result->evaluations < o->evaluations) {
    size_t best = 0;
    for (size_t i = 1; i < size; ++i)
      if (population[i].loss < population[best].loss) best = i;
    st = genome_copy(&next[0], &population[best]);
    if (st != DATAMUNGE_OK) break;
    next_size = 1;
    while (st == DATAMUNGE_OK && next_size < count && s->result->evaluations < o->evaluations) {
      size_t parent, donor = 0;
      st = choose(s, population, size, &parent);
      if (st == DATAMUNGE_OK) st = choose(s, population, size, &donor);
      if (st == DATAMUNGE_OK) st = vary(&s->v, &population[parent], &population[donor], &next[next_size]);
      if (st != DATAMUNGE_OK) break;
      ++next_size;
      st = evaluate(s, &next[next_size - 1]);
    }
    for (size_t i = 0; i < size; ++i) genome_free(&population[i]);
    genome* swap = population;
    population = next;
    next = swap;
    size = next_size;
    next_size = 0;
  }
  for (size_t i = 0; population && i < size; ++i) genome_free(&population[i]);
  for (size_t i = 0; next && i < next_size; ++i) genome_free(&next[i]);
  datamunge_free(population);
  datamunge_free(next);
  return st;
}

datamunge_status datamunge_optim_genetic_programming_search(datamunge_optim_ProgramObjective objective, void* user,
                                                            const datamunge_optim_ProgramSearchOptions* o,
                                                            datamunge_optim_ProgramSearchResult* out) {
  memset(out, 0, sizeof *out);
  const bool cartesian = o->method == CARTESIAN, tree = o->method == TREE;
  if (!objective || o->evaluations == 0 || o->input_count == 0 || o->population < 2 || o->size == 0 ||
      o->size > (SIZE_MAX - 1) / 2 || (tree && o->size > 12) || (!tree && !cartesian && o->method != GENE) ||
      o->input_count > SIZE_MAX - 2 * o->size - 1 ||
      !(o->mutation >= 0 && o->mutation <= 1 && o->crossover >= 0 && o->crossover <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid genetic programming options or objective");
  out->inputs = o->input_count;
  out->value = INFINITY;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  search s;
  memset(&s, 0, sizeof s);
  s.v.options = o;
  s.v.rng = datamunge_random_MersenneTwister64_source(&engine);
  s.objective = objective;
  s.user = user;
  s.result = out;
  datamunge_status st = DATAMUNGE_OK;
  if (o->method == GENE) {
    if (o->size > SIZE_MAX / 4 - 1) {
      st = no_memory();
    } else {
      s.scratch = datamunge_calloc(2 * (2 * o->size + 1), sizeof *s.scratch);
      if (!s.scratch) st = no_memory();
    }
  }
  if (st == DATAMUNGE_OK) st = cartesian ? run_cartesian(&s) : run_population(&s);
  datamunge_free(s.program.data);
  datamunge_free(s.scratch);
  if (st != DATAMUNGE_OK) datamunge_optim_ProgramSearchResult_free(out);
  return st;
}
