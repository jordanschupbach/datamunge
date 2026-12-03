/** @file soundex.c
 *  @brief Invocation-local ASCII Soundex producer and branch capture. */
#include <datamunge/algorithms/soundex.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static char upper(unsigned char c) { return c >= 'a' && c <= 'z' ? (char)(c - 'a' + 'A') : (char)c; }

static char group(char c) {
  switch (c) {
    case 'B': case 'F': case 'P': case 'V': return '1';
    case 'C': case 'G': case 'J': case 'K': case 'Q': case 'S': case 'X': case 'Z': return '2';
    case 'D': case 'T': return '3';
    case 'L': return '4';
    case 'M': case 'N': return '5';
    case 'R': return '6';
    default: return '0';
  }
}

typedef struct sx_ctx {
  datamunge_algorithms_SoundexRun* r;
  datamunge_algorithms_SoundexOptions o;
  int capture;
  size_t retained, cap, code_size;
} sx_ctx;

static datamunge_status record(sx_ctx* c, size_t offset, unsigned char raw, char up, char digit, char previous,
                               const char* action) {
  if (!c->capture) return DATAMUNGE_OK;
  const size_t extras[3] = {1, c->code_size, strlen(action)};
  for (int k = 0; k < 3; ++k) {
    if (extras[k] > SIZE_MAX - c->retained) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "soundex: history capacity");
    c->retained += extras[k];
    if (c->o.max_history_values && c->retained > c->o.max_history_values)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "soundex: history policy");
  }
  datamunge_algorithms_SoundexRun* r = c->r;
  if (r->history_size == c->cap) {
    const size_t cap = c->cap ? 2 * c->cap : 8;
    datamunge_algorithms_SoundexStep* p = (datamunge_algorithms_SoundexStep*)datamunge_realloc(r->history, cap * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    r->history = p;
    c->cap = cap;
  }
  datamunge_algorithms_SoundexStep* s = &r->history[r->history_size++];
  s->offset = offset;
  s->original = raw;
  s->uppercase = up;
  s->group = digit;
  s->previous = previous;
  s->action = action;
  memcpy(s->partial, r->code, sizeof s->partial);
  s->partial_size = c->code_size;
  return DATAMUNGE_OK;
}

static datamunge_status encode(sx_ctx* c, datamunge_text name) {
  datamunge_algorithms_SoundexRun* r = c->r;
  if (!name.size) return DATAMUNGE_OK;
  const unsigned char* s = (const unsigned char*)name.data;
  const char first = upper(s[0]);
  r->code[0] = first;
  c->code_size = 1;
  char last = group(first);
  r->scanned_bytes = 1;
  DATAMUNGE_TRY(record(c, 0, s[0], first, last, '0', "retain-first"));
  for (size_t i = 1; i < name.size && c->code_size < 4; ++i) {
    const unsigned char raw = s[i];
    const char up = upper(raw), digit = group(up), previous = last;
    const char* action;
    if (digit != '0') {
      if (digit != last) {
        r->code[c->code_size++] = digit;
        ++r->emitted_digits;
        action = "append";
      } else
        action = "suppress";
      last = digit;
    } else if (up == 'H' || up == 'W')
      action = "transparent";
    else {
      last = '0';
      action = "reset";
    }
    ++r->scanned_bytes;
    DATAMUNGE_TRY(record(c, i, raw, up, digit, previous, action));
  }
  r->padding = 4 - c->code_size;
  while (c->code_size < 4) r->code[c->code_size++] = '0';
  return record(c, r->scanned_bytes, 0, 0, '0', last, "pad");
}

datamunge_status datamunge_algorithms_soundex_run(datamunge_text name, datamunge_algorithms_SoundexOptions o, int capture,
                                                  datamunge_algorithms_SoundexRun* out) {
  if (o.max_bytes && name.size > o.max_bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "soundex: bytes");
  memset(out, 0, sizeof *out);
  sx_ctx c;
  memset(&c, 0, sizeof c);
  c.r = out;
  c.o = o;
  c.capture = capture;
  const datamunge_status st = encode(&c, name);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SoundexRun_free(out);
  return st;
}

void datamunge_algorithms_SoundexRun_free(datamunge_algorithms_SoundexRun* run) {
  if (!run) return;
  datamunge_free(run->history);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_soundex(datamunge_text name, char out[5]) {
  datamunge_algorithms_SoundexRun r;
  datamunge_algorithms_SoundexOptions o = datamunge_algorithms_SoundexOptions_default();
  o.max_bytes = 0;
  /* Cannot fail without capture. */
  (void)datamunge_algorithms_soundex_run(name, o, 0, &r);
  memcpy(out, r.code, 5);
}

const char* const* datamunge_algorithms_soundex_example_names(size_t* count) {
  static const char* const names[20] = {"Robert", "Rupert", "Rubin", "Smith", "Smyth", "Smythe", "Catherine",
                                        "Katherine", "Kathryn", "Johnson", "Johnston", "Gauss", "Gaus", "Sean",
                                        "Shawn", "Shaun", "Lee", "Leigh", "Ashcraft", "Ashcroft"};
  if (count) *count = 20;
  return names;
}
