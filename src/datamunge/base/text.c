/** @file text.c
 *  @brief Owned output strings, the growable text buffer, and locale-independent number
 *         formatting and parsing. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <errno.h>
#include <stdbool.h>
#include <limits.h>
#include <stdint.h>
#include <wchar.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "text_impl.h"

datamunge_status datamunge_text_dup(datamunge_text text, char** out) {
  *out = NULL;
  if (text.size == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "text too long");
  char* copy = (char*)datamunge_alloc(text.size + 1);
  if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate %zu bytes of text", text.size + 1);
  if (text.size) memcpy(copy, text.data, text.size);
  copy[text.size] = '\0';
  *out = copy;
  return DATAMUNGE_OK;
}

/* Ensures room for `extra` more bytes plus the terminator. */
static int reserve(datamunge_text_buffer* b, size_t extra) {
  if (b->failed) return 0;
  if (extra > SIZE_MAX - 1 - b->size) {
    b->failed = 1;
    return 0;
  }
  const size_t need = b->size + extra + 1;
  if (need <= b->capacity) return 1;
  size_t capacity = b->capacity ? b->capacity : 64;
  while (capacity < need) capacity = capacity > SIZE_MAX / 2 ? need : capacity * 2;
  char* grown = (char*)datamunge_realloc(b->data, capacity);
  if (!grown) {
    b->failed = 1;
    return 0;
  }
  b->data = grown;
  b->capacity = capacity;
  return 1;
}

void datamunge_text_append(datamunge_text_buffer* b, datamunge_text text) {
  if (!reserve(b, text.size)) return;
  if (text.size) memcpy(b->data + b->size, text.data, text.size);
  b->size += text.size;
  b->data[b->size] = '\0';
}

/* Defined with the locale-independent formatter below. */
static int c_vformat(datamunge_text_buffer* target, char* out, size_t size, size_t* length, const char* format,
                     va_list* args);

void datamunge_text_vappendf(datamunge_text_buffer* b, const char* format, va_list args) {
  va_list copy;
  size_t length = 0;
  if (b->failed) return;
  va_copy(copy, args);
  if (c_vformat(b, NULL, 0, &length, format, &copy) != 0) b->failed = 1;
  va_end(copy);
}

void datamunge_text_appendf(datamunge_text_buffer* b, const char* format, ...) {
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(b, format, args);
  va_end(args);
}

datamunge_status datamunge_text_take(datamunge_text_buffer* b, char** out) {
  *out = NULL;
  if (!b->failed && !b->data) reserve(b, 0);
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate text");
  }
  b->data[b->size] = '\0';
  *out = b->data;
  b->data = NULL;
  b->size = b->capacity = 0;
  return DATAMUNGE_OK;
}

void datamunge_text_buffer_free(datamunge_text_buffer* b) {
  datamunge_free(b->data);
  b->data = NULL;
  b->size = b->capacity = 0;
  b->failed = 0;
}

/* ------------------------------------------------- locale-independent numbers
 *
 * printf's floating conversions and strtod follow LC_NUMERIC (setlocale, or uselocale per
 * thread), so under de_DE "%g" writes "0,1" and strtod stops at '.'. The C++ API formatted
 * with streams in the classic locale, and data formats (CSV, JSON, TeX, ...) need '.'.
 *
 * Approach: format/parse with the C library in whatever locale is current, then translate the
 * radix character. This is plain C17, needs no platform code, keeps no global state and never
 * calls setlocale() or localeconv() (localeconv() may race), so it is thread-safe wherever
 * snprintf/strtod are. Per-thread C locales (POSIX newlocale/uselocale, Windows
 * _create_locale + _snprintf_l/_strtod_l, glibc has no snprintf_l) would need three code paths,
 * feature-test macros and one-time initialisation, and only one path would be tested per OS.
 *
 * - Formatting: the output of one floating conversion consists of ASCII letters, digits, '+',
 *   '-', ' ' and the radix (no grouping without the "'" flag, which is dropped). The radix is
 *   therefore the one run of other bytes (',' or a multi-byte UTF-8 separator); it becomes '.'.
 *   Widths are applied after the translation, so padding counts the final bytes. Whole format
 *   strings are walked one conversion at a time, so '%s' arguments are never touched.
 * - Parsing: the current radix is read by formatting 0.5 with "%.1f". If it is '.', strtod
 *   runs on the input directly (it never accepts ',' then). Otherwise the bytes that can belong
 *   to a strtod subject sequence (letters, digits, "+-._()", never ',') are copied with the
 *   first '.' spelled as the locale radix, strtod parses the copy and the end pointer is mapped
 *   back to the input.
 */

/* ---- formatting ---- */

/** @brief Output target of the formatter: a growable buffer, or a fixed array. */
typedef struct sink {
  datamunge_text_buffer* buffer; /**< Growable target, or NULL. */
  char* out;                     /**< Fixed target (when buffer is NULL). */
  size_t size;                   /**< Its size. */
  size_t length;                 /**< Bytes produced so far (may exceed the fixed size). */
  int failed;                    /**< Non-zero after an error. */
} sink;

static void sink_put(sink* s, const char* p, size_t n) {
  if (s->failed || n == 0) return;
  if (n > SIZE_MAX - s->length) {
    s->failed = 1;
    return;
  }
  if (s->buffer) {
    datamunge_text_append(s->buffer, datamunge_text_n(p, n));
    if (s->buffer->failed) s->failed = 1;
  } else if (s->size && s->length < s->size - 1) {
    const size_t room = s->size - 1 - s->length;
    memcpy(s->out + s->length, p, n < room ? n : room);
  }
  s->length += n;
}

static void sink_fill(sink* s, char c, size_t n) {
  char run[32];
  memset(run, c, sizeof run);
  while (n && !s->failed) {
    const size_t k = n < sizeof run ? n : sizeof run;
    sink_put(s, run, k);
    n -= k;
  }
}

enum { F_MINUS = 1, F_PLUS = 2, F_SPACE = 4, F_HASH = 8, F_ZERO = 16 };
enum { L_NONE, L_HH, L_H, L_L, L_LL, L_J, L_Z, L_T, L_BIG_L };

/** @brief Writes an unsigned decimal field without a terminator.
 *  @param out Writable destination.
 *  @param value Field width or precision.
 *  @return First unwritten byte. */
static char* decimal_field(char* out, unsigned value) {
  char digits[sizeof value * CHAR_BIT];
  size_t count = 0;
  do {
    digits[count++] = (char)('0' + value % 10);
    value /= 10;
  } while (value);
  while (count) *out++ = digits[--count];
  return out;
}

/** @brief Builds a printf conversion from the parsed flags, width and precision.
 *  @param spec Destination format buffer.
 *  @param flags Validated formatting flags.
 *  @param width,precision Decimal fields, negative when omitted.
 *  @param length Parsed length-modifier index.
 *  @param conversion Conversion character. */
static void build_spec(char* spec, int flags, int width, int precision, int length, char conversion) {
  static const char* const lengths[] = {"", "hh", "h", "l", "ll", "j", "z", "t", "L"};
  char* p = spec;
  *p++ = '%';
  if (flags & F_MINUS) *p++ = '-';
  if (flags & F_PLUS) *p++ = '+';
  if (flags & F_SPACE) *p++ = ' ';
  if (flags & F_HASH) *p++ = '#';
  if (flags & F_ZERO) *p++ = '0';
  if (width >= 0) p = decimal_field(p, (unsigned)width);
  if (precision >= 0) {
    *p++ = '.';
    p = decimal_field(p, (unsigned)precision);
  }
  strcpy(p, lengths[length]);
  p += strlen(p);
  *p++ = conversion;
  *p = '\0';
}

/** @brief Formats one argument into stack storage or an owned heap buffer.
 *  @param value Argument of the type expected by the parsed conversion.
 *  Leaves the formatted length in count, or -1 on failure. */
#define FORMAT_PIECE(value)                                                                \
  do {                                                                                     \
    count = snprintf(stack, sizeof stack, spec, value);                                     \
    if (count >= 0 && (size_t)count >= sizeof stack) {                                       \
      heap = (char*)datamunge_alloc((size_t)count + 1);                                      \
      if (!heap) {                                                                         \
        count = -1;                                                                        \
        break;                                                                             \
      }                                                                                    \
      piece = heap;                                                                        \
      snprintf(piece, (size_t)count + 1, spec, value);                                      \
    }                                                                                      \
  } while (0)

/** @brief Emits one floating conversion of @p piece (unpadded) with the classic radix and the
 *         requested width. */
static void put_floating(sink* s, char* piece, size_t n, int flags, int width, int finite, char conversion) {
  size_t pad;
  n = datamunge_classic_radix(piece, n);
  pad = width > 0 && (size_t)width > n ? (size_t)width - n : 0;
  if (flags & F_MINUS) {
    sink_put(s, piece, n);
    sink_fill(s, ' ', pad);
  } else if ((flags & F_ZERO) && finite) {
    size_t prefix = n && (piece[0] == '+' || piece[0] == '-' || piece[0] == ' ') ? 1 : 0;
    if ((conversion == 'a' || conversion == 'A') && n >= prefix + 2 && piece[prefix] == '0' &&
        (piece[prefix + 1] == 'x' || piece[prefix + 1] == 'X'))
      prefix += 2;
    sink_put(s, piece, prefix);
    sink_fill(s, '0', pad);
    sink_put(s, piece + prefix, n - prefix);
  } else {
    sink_fill(s, ' ', pad);
    sink_put(s, piece, n);
  }
}

/** @brief Reads a decimal field (width or precision) at *@p f; -1 if it exceeds INT_MAX. */
static int read_decimal(const char** f) {
  long long v = 0;
  while (**f >= '0' && **f <= '9') {
    if (v <= INT_MAX) v = v * 10 + (**f - '0');
    ++*f;
  }
  return v > INT_MAX ? -1 : (int)v;
}

/** @brief Stores the count of bytes written so far through a %n argument. */
static void store_count(sink* s, int length, va_list* args) {
  const size_t n = s->length;
  switch (length) {
    case L_HH: *va_arg(*args, signed char*) = (signed char)n; break;
    case L_H: *va_arg(*args, short*) = (short)n; break;
    case L_L: *va_arg(*args, long*) = (long)n; break;
    case L_LL: *va_arg(*args, long long*) = (long long)n; break;
    case L_J: *va_arg(*args, intmax_t*) = (intmax_t)n; break;
    case L_Z: *va_arg(*args, size_t*) = n; break;
    case L_T: *va_arg(*args, ptrdiff_t*) = (ptrdiff_t)n; break;
    default: *va_arg(*args, int*) = (int)n; break;
  }
}

/** @brief Formats one conversion (after the '%'), advancing *@p f. Returns 0 or -1. */
static int format_conversion(sink* s, const char** f, va_list* args) {
  char spec[64], stack[256];
  char* piece = stack;
  char* heap = NULL;
  int flags = 0, width = -1, precision = -1, length = L_NONE, count = 0;
  char conversion;
  for (;; ++*f) {
    const char c = **f;
    if (c == '-') flags |= F_MINUS;
    else if (c == '+') flags |= F_PLUS;
    else if (c == ' ') flags |= F_SPACE;
    else if (c == '#') flags |= F_HASH;
    else if (c == '0') flags |= F_ZERO;
    else if (c != '\'') break; /* grouping: none in the C locale */
  }
  if (**f == '*') {
    ++*f;
    width = va_arg(*args, int);
    if (width < 0) {
      if (width == INT_MIN) return -1;
      flags |= F_MINUS;
      width = -width;
    }
  } else if (**f >= '0' && **f <= '9') {
    width = read_decimal(f);
    if (width < 0) return -1;
  }
  if (**f == '.') {
    ++*f;
    if (**f == '*') {
      ++*f;
      precision = va_arg(*args, int);
      if (precision < 0) precision = -1; /* as if omitted */
    } else {
      precision = read_decimal(f);
      if (precision < 0) return -1;
    }
  }
  /* TinyCC's Windows inttypes.h spells PRI*64 as I64, rather than ll.
   * Normalize the Microsoft length modifiers before rebuilding a standard spec. */
  if (**f == 'I') {
    if (strncmp(*f, "I64", 3) == 0) { length = L_LL; *f += 3; }
    else if (strncmp(*f, "I32", 3) == 0) { length = L_NONE; *f += 3; }
    else { length = L_Z; *f += 1; }
  } else {
    switch (**f) {
      case 'h': length = (*f)[1] == 'h' ? L_HH : L_H; break;
      case 'l': length = (*f)[1] == 'l' ? L_LL : L_L; break;
      case 'j': length = L_J; break;
      case 'z': length = L_Z; break;
      case 't': length = L_T; break;
      case 'L': length = L_BIG_L; break;
      default: break;
    }
    if (length == L_HH || length == L_LL) *f += 2;
    else if (length != L_NONE) *f += 1;
  }
  conversion = **f;
  if (conversion == '\0') return -1;
  ++*f;
  switch (conversion) {
    case '%': sink_put(s, "%", 1); return 0;
    case 'n': store_count(s, length, args); return 0;
    case 'd': case 'i': case 'o': case 'u': case 'x': case 'X': {
      const int is_signed = conversion == 'd' || conversion == 'i';
      if (length == L_BIG_L) return -1;
      build_spec(spec, flags, width, precision, length, conversion);
      switch (length) {
        case L_L:
          if (is_signed) { const long v = va_arg(*args, long); FORMAT_PIECE(v); }
          else { const unsigned long v = va_arg(*args, unsigned long); FORMAT_PIECE(v); }
          break;
        case L_LL:
          if (is_signed) { const long long v = va_arg(*args, long long); FORMAT_PIECE(v); }
          else { const unsigned long long v = va_arg(*args, unsigned long long); FORMAT_PIECE(v); }
          break;
        case L_J:
          if (is_signed) { const intmax_t v = va_arg(*args, intmax_t); FORMAT_PIECE(v); }
          else { const uintmax_t v = va_arg(*args, uintmax_t); FORMAT_PIECE(v); }
          break;
        case L_Z: { const size_t v = va_arg(*args, size_t); FORMAT_PIECE(v); } break;
        case L_T: { const ptrdiff_t v = va_arg(*args, ptrdiff_t); FORMAT_PIECE(v); } break;
        default: /* none, hh, h: promoted to int */
          if (is_signed) { const int v = va_arg(*args, int); FORMAT_PIECE(v); }
          else { const unsigned v = va_arg(*args, unsigned); FORMAT_PIECE(v); }
          break;
      }
      break;
    }
    case 'c':
      build_spec(spec, flags, width, precision, length == L_L ? L_L : L_NONE, 'c');
      if (length == L_L) { const wint_t v = va_arg(*args, wint_t); FORMAT_PIECE(v); }
      else { const int v = va_arg(*args, int); FORMAT_PIECE(v); }
      break;
    case 's':
      if (length == L_L) {
        const wchar_t* v = va_arg(*args, const wchar_t*);
        build_spec(spec, flags, width, precision, L_L, 's');
        FORMAT_PIECE(v);
      } else {
        const char* v = va_arg(*args, const char*);
        if (v && width < 0 && precision < 0) { /* common case: copy directly */
          sink_put(s, v, strlen(v));
          return 0;
        }
        build_spec(spec, flags, width, precision, L_NONE, 's');
        FORMAT_PIECE(v);
      }
      break;
    case 'p': {
      const void* v = va_arg(*args, void*);
      build_spec(spec, flags, width, precision, L_NONE, 'p');
      FORMAT_PIECE(v);
      break;
    }
    case 'e': case 'E': case 'f': case 'F': case 'g': case 'G': case 'a': case 'A': {
      int finite;
      /* no width, '-' or '0' here: padding is applied after the radix translation */
      build_spec(spec, flags & ~(F_MINUS | F_ZERO), -1, precision, length == L_BIG_L ? L_BIG_L : L_NONE,
                 conversion);
      if (length == L_BIG_L) {
        const long double v = va_arg(*args, long double);
        finite = isfinite(v);
        FORMAT_PIECE(v);
      } else {
        const double v = va_arg(*args, double);
        finite = isfinite(v);
        FORMAT_PIECE(v);
      }
      if (count >= 0) put_floating(s, piece, (size_t)count, flags, width, finite, conversion);
      datamunge_free(heap);
      return count < 0 ? -1 : 0;
    }
    default: return -1;
  }
  if (count >= 0) sink_put(s, piece, (size_t)count);
  datamunge_free(heap);
  return count < 0 ? -1 : 0;
}

#undef FORMAT_PIECE

/** @brief Formats @p format into @p target (growable) or @p out (fixed, @p size bytes,
 *  NUL-terminated); the full length goes to *@p length. Returns 0, or -1 on error. */
static int c_vformat(datamunge_text_buffer* target, char* out, size_t size, size_t* length, const char* format,
                     va_list* args) {
  sink s;
  const char* f = format ? format : "";
  s.buffer = target;
  s.out = out;
  s.size = out ? size : 0;
  s.length = 0;
  s.failed = 0;
  while (*f && !s.failed) {
    const char* percent = strchr(f, '%');
    const size_t literal = percent ? (size_t)(percent - f) : strlen(f);
    sink_put(&s, f, literal);
    f += literal;
    if (!percent) break;
    ++f;
    if (format_conversion(&s, &f, args) != 0) s.failed = 1;
  }
  if (s.size) s.out[s.length < s.size - 1 ? s.length : s.size - 1] = '\0';
  *length = s.length;
  return s.failed ? -1 : 0;
}

int datamunge_text_vsnprintf(char* buffer, size_t size, const char* format, va_list args) {
  va_list copy;
  size_t length = 0;
  int failed;
  va_copy(copy, args);
  failed = c_vformat(NULL, buffer, buffer ? size : 0, &length, format, &copy);
  va_end(copy);
  if (failed || length > INT_MAX) return -1;
  return (int)length;
}

int datamunge_text_snprintf(char* buffer, size_t size, const char* format, ...) {
  va_list args;
  int n;
  va_start(args, format);
  n = datamunge_text_vsnprintf(buffer, size, format, args);
  va_end(args);
  return n;
}

/* ---- parsing ---- */

/** @brief The current LC_NUMERIC radix (NUL-terminated, at most 15 bytes); errno is kept. */
static size_t current_radix(char radix[16]) {
  char probe[32];
  const int saved = errno;
  const int n = snprintf(probe, sizeof probe, "%.1f", 0.5); /* "0<radix>5" */
  errno = saved;
  if (n < 3 || n - 2 >= 16) {
    strcpy(radix, ".");
    return 1;
  }
  memcpy(radix, probe + 1, (size_t)n - 2);
  radix[n - 2] = '\0';
  return (size_t)n - 2;
}

static int c_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }

/** @brief Whether @p c can occur in a floating-point subject sequence in the C locale. */
static int subject_byte(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '+' || c == '-' ||
         c == '.' || c == '_' || c == '(' || c == ')';
}

/** @brief Parse directly at the chosen precision, with '.' as the input radix. */
static double c_strto(const char* text, char** end, const char* radix, size_t radix_size, bool single) {
  char small[128];
  char* copy;
  char* stop = NULL;
  const char* p = text;
  const char* dot;
  size_t n = 0, before, extra, used;
  double value;
  if (radix_size == 1 && radix[0] == '.') return single ? strtof(text, end) : strtod(text, end);
  while (c_space(*p)) ++p;
  while (subject_byte(p[n])) ++n;
  dot = (const char*)memchr(p, '.', n);
  before = dot ? (size_t)(dot - p) : n;
  extra = dot ? radix_size - 1 : 0;
  copy = n + extra < sizeof small ? small : (char*)datamunge_alloc(n + extra + 1);
  if (!copy) {
    if (end) *end = (char*)(uintptr_t)text;
#ifdef ENOMEM
    errno = ENOMEM;
#endif
    return 0.0;
  }
  memcpy(copy, p, before);
  if (dot) {
    memcpy(copy + before, radix, radix_size);
    memcpy(copy + before + radix_size, dot + 1, n - before - 1);
  }
  copy[n + extra] = '\0';
  value = single ? strtof(copy, &stop) : strtod(copy, &stop);
  used = (size_t)(stop - copy);
  if (copy != small) datamunge_free(copy);
  if (end) {
    if (used == 0) *end = (char*)(uintptr_t)text;
    else *end = (char*)(uintptr_t)(p + (dot && used > before ? used - extra : used));
  }
  return value;
}

double datamunge_text_strtod(const char* text, char** end) {
  char radix[16];
  const size_t radix_size = current_radix(radix);
  return c_strto(text, end, radix, radix_size, false);
}

float datamunge_text_strtof(const char* text, char** end) {
  char radix[16];
  const size_t radix_size = current_radix(radix);
  return (float)c_strto(text, end, radix, radix_size, true);
}

/* ---- shortest round trip ---- */

static size_t copy_out(const char* text, char* buffer, size_t size) {
  const size_t n = strlen(text);
  if (size) {
    const size_t m = n < size - 1 ? n : size - 1;
    memcpy(buffer, text, m);
    buffer[m] = '\0';
  }
  return n;
}

/** @brief snprintf of one double conversion with the classic radix. */
static void format_classic(char* out, size_t size, const char* spec, int precision, double value) {
  const int n = snprintf(out, size, spec, precision, value);
  if (n > 0 && (size_t)n < size) datamunge_classic_radix(out, (size_t)n);
}

size_t datamunge_text_format_double(double value, char* buffer, size_t size) {
  if (isnan(value)) return copy_out("NaN", buffer, size);
  if (isinf(value)) return copy_out(value > 0 ? "Inf" : "-Inf", buffer, size);
  char sci[40], fixed[400], radix[16];
  const size_t radix_size = current_radix(radix);
  int precision = 1;
  for (; precision < 17; ++precision) { /* fewest significant digits that round-trip */
    format_classic(sci, sizeof sci, "%.*e", precision - 1, value);
    if (c_strto(sci, NULL, radix, radix_size, false) == value) break;
  }
  format_classic(sci, sizeof sci, "%.*e", precision - 1, value);
  const char* e = strchr(sci, 'e');
  const int exponent = e ? atoi(e + 1) : 0;
  /* fixed: enough decimals for those digits; large integers print exactly (as libstdc++ does) */
  const int decimals = precision - 1 - exponent > 0 ? precision - 1 - exponent : 0;
  format_classic(fixed, sizeof fixed, "%.*f", decimals, value);
  return copy_out(strlen(fixed) <= strlen(sci) ? fixed : sci, buffer, size);
}
