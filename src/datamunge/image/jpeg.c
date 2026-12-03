/** @file jpeg.c
 *  @brief JPEG decoder following ITU T.81 and, wherever the standard leaves freedom (IDCT
 *         arithmetic, upsampling, color conversion, error tolerance), libjpeg-turbo's behaviour so
 *         that the output is bit-identical to libjpeg-turbo / TensorFlow.
 *
 *  Errors inside the decoder unwind with longjmp to the public entry point, which releases every
 *  buffer the decoder state owns (the libjpeg error-manager pattern). */
#include <datamunge/image/jpeg.h>

#include <datamunge/base/alloc.h>

#include <errno.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

/* Zigzag position -> natural index, padded with 16 entries so a corrupt run lands on 63. */
static const int kNaturalOrder[64 + 16] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,
    6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
    39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63};

/* libjpeg's AAN scale factors (jddctmgr.c), scaled by 2^14, for the fast IDCT's quant tables. */
static const int kAanScales[64] = {
    16384, 22725, 21407, 19266, 16384, 12873, 8867,  4520,  22725, 31521, 29692, 26722, 22725, 17855, 12299, 6270,
    21407, 29692, 27969, 25172, 21407, 16819, 11585, 5906,  19266, 26722, 25172, 22654, 19266, 15137, 10426, 5315,
    16384, 22725, 21407, 19266, 16384, 12873, 8867,  4520,  12873, 17855, 16819, 15137, 12873, 10114, 6967,  3552,
    8867,  12299, 11585, 10426, 8867,  6967,  4799,  2446,  4520,  6270,  5906,  5315,  4520,  3552,  2446,  1247};

static uint8_t clamp255(int v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }

/* libjpeg's post-IDCT range limit: a 10-bit wrapped value centred on 128, then clamped. */
static const uint8_t jpeg_limit[1024] = {
#define L8(i) clamp_c(i), clamp_c(i + 1), clamp_c(i + 2), clamp_c(i + 3), clamp_c(i + 4), clamp_c(i + 5), clamp_c(i + 6), clamp_c(i + 7)
#define clamp_c(i) ((i) < 512 ? ((i) + 128 > 255 ? 255 : (i) + 128) : ((i) - 1024 + 128 < 0 ? 0 : (i) - 1024 + 128))
#define L64(i) L8(i), L8(i + 8), L8(i + 16), L8(i + 24), L8(i + 32), L8(i + 40), L8(i + 48), L8(i + 56)
    L64(0),   L64(64),  L64(128), L64(192), L64(256), L64(320), L64(384), L64(448),
    L64(512), L64(576), L64(640), L64(704), L64(768), L64(832), L64(896), L64(960)
#undef L64
#undef clamp_c
#undef L8
};

#define DEQ(row) ((long long)ip[(row) * 8] * qp[(row) * 8])
#define DESCALE(x, n) ((int)(((x) + (1LL << ((n) - 1))) >> (n)))
#define MUL(v, c) (((v) * (c)) >> 8)

/* Inverse DCTs (libjpeg jidctint.c "islow" and jidctfst.c "ifast", 8-bit samples). */
static void idct_islow(const int16_t* in, const int* quant, uint8_t* out, int stride) {
  const int kConstBits = 13, kPass1Bits = 2;
  const long long F0298 = 2446, F0390 = 3196, F0541 = 4433, F0765 = 6270, F0899 = 7373, F1175 = 9633,
                      F1501 = 12299, F1847 = 15137, F1961 = 16069, F2053 = 16819, F2562 = 20995, F3072 = 25172;
  int ws[64];
  for (int c = 0; c < 8; ++c) {
    const int16_t* ip = in + c;
    const int* qp = quant + c;
    long long z2 = DEQ(2), z3 = DEQ(6);
    long long z1 = (z2 + z3) * F0541;
    long long tmp2 = z1 + z3 * -F1847, tmp3 = z1 + z2 * F0765;
    z2 = DEQ(0);
    z3 = DEQ(4);
    long long tmp0 = (z2 + z3) * (1LL << kConstBits), tmp1 = (z2 - z3) * (1LL << kConstBits);
    const long long tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
    tmp0 = DEQ(7);
    tmp1 = DEQ(5);
    tmp2 = DEQ(3);
    tmp3 = DEQ(1);
    z1 = tmp0 + tmp3;
    z2 = tmp1 + tmp2;
    z3 = tmp0 + tmp2;
    long long z4 = tmp1 + tmp3;
    const long long z5 = (z3 + z4) * F1175;
    tmp0 *= F0298;
    tmp1 *= F2053;
    tmp2 *= F3072;
    tmp3 *= F1501;
    z1 *= -F0899;
    z2 *= -F2562;
    z3 *= -F1961;
    z4 *= -F0390;
    z3 += z5;
    z4 += z5;
    tmp0 += z1 + z3;
    tmp1 += z2 + z4;
    tmp2 += z2 + z3;
    tmp3 += z1 + z4;
    const int n = kConstBits - kPass1Bits;
    ws[c + 0] = DESCALE(tmp10 + tmp3, n);
    ws[c + 56] = DESCALE(tmp10 - tmp3, n);
    ws[c + 8] = DESCALE(tmp11 + tmp2, n);
    ws[c + 48] = DESCALE(tmp11 - tmp2, n);
    ws[c + 16] = DESCALE(tmp12 + tmp1, n);
    ws[c + 40] = DESCALE(tmp12 - tmp1, n);
    ws[c + 24] = DESCALE(tmp13 + tmp0, n);
    ws[c + 32] = DESCALE(tmp13 - tmp0, n);
  }
  const uint8_t* limit = jpeg_limit;
  for (int r = 0; r < 8; ++r) {
    const int* w = ws + r * 8;
    uint8_t* op = out + (ptrdiff_t)r * stride;
    long long z2 = w[2], z3 = w[6];
    long long z1 = (z2 + z3) * F0541;
    long long tmp2 = z1 + z3 * -F1847, tmp3 = z1 + z2 * F0765;
    long long tmp0 = ((long long)w[0] + w[4]) * (1LL << kConstBits);
    long long tmp1 = ((long long)w[0] - w[4]) * (1LL << kConstBits);
    const long long tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
    tmp0 = w[7];
    tmp1 = w[5];
    tmp2 = w[3];
    tmp3 = w[1];
    z1 = tmp0 + tmp3;
    z2 = tmp1 + tmp2;
    z3 = tmp0 + tmp2;
    long long z4 = tmp1 + tmp3;
    const long long z5 = (z3 + z4) * F1175;
    tmp0 *= F0298;
    tmp1 *= F2053;
    tmp2 *= F3072;
    tmp3 *= F1501;
    z1 *= -F0899;
    z2 *= -F2562;
    z3 *= -F1961;
    z4 *= -F0390;
    z3 += z5;
    z4 += z5;
    tmp0 += z1 + z3;
    tmp1 += z2 + z4;
    tmp2 += z2 + z3;
    tmp3 += z1 + z4;
    const int n = kConstBits + kPass1Bits + 3;
    op[0] = limit[DESCALE(tmp10 + tmp3, n) & 1023];
    op[7] = limit[DESCALE(tmp10 - tmp3, n) & 1023];
    op[1] = limit[DESCALE(tmp11 + tmp2, n) & 1023];
    op[6] = limit[DESCALE(tmp11 - tmp2, n) & 1023];
    op[2] = limit[DESCALE(tmp12 + tmp1, n) & 1023];
    op[5] = limit[DESCALE(tmp12 - tmp1, n) & 1023];
    op[3] = limit[DESCALE(tmp13 + tmp0, n) & 1023];
    op[4] = limit[DESCALE(tmp13 - tmp0, n) & 1023];
  }
}

static void idct_ifast(const int16_t* in, const int* quant, uint8_t* out, int stride) {
  // CONST_BITS 8; DESCALE is a plain (truncating) shift in jidctfst.c.
  const long long F1082 = 277, F1414 = 362, F1847 = 473, F2613 = 669;
  long long ws[64];
  for (int c = 0; c < 8; ++c) {
    const int16_t* ip = in + c;
    const int* qp = quant + c;
    long long tmp0 = DEQ(0), tmp1 = DEQ(2), tmp2 = DEQ(4), tmp3 = DEQ(6);
    long long tmp10 = tmp0 + tmp2, tmp11 = tmp0 - tmp2;
    long long tmp13 = tmp1 + tmp3, tmp12 = MUL(tmp1 - tmp3, F1414) - tmp13;
    tmp0 = tmp10 + tmp13;
    tmp3 = tmp10 - tmp13;
    tmp1 = tmp11 + tmp12;
    tmp2 = tmp11 - tmp12;
    long long tmp4 = DEQ(1), tmp5 = DEQ(3), tmp6 = DEQ(5), tmp7 = DEQ(7);
    const long long z13 = tmp6 + tmp5, z10 = tmp6 - tmp5, z11 = tmp4 + tmp7, z12 = tmp4 - tmp7;
    tmp7 = z11 + z13;
    tmp11 = MUL(z11 - z13, F1414);
    const long long z5 = MUL(z10 + z12, F1847);
    tmp10 = MUL(z12, F1082) - z5;
    tmp12 = MUL(z10, -F2613) + z5;
    tmp6 = tmp12 - tmp7;
    tmp5 = tmp11 - tmp6;
    tmp4 = tmp10 + tmp5;
    ws[c + 0] = tmp0 + tmp7;
    ws[c + 56] = tmp0 - tmp7;
    ws[c + 8] = tmp1 + tmp6;
    ws[c + 48] = tmp1 - tmp6;
    ws[c + 16] = tmp2 + tmp5;
    ws[c + 40] = tmp2 - tmp5;
    ws[c + 32] = tmp3 + tmp4;
    ws[c + 24] = tmp3 - tmp4;
  }
  const uint8_t* limit = jpeg_limit;
  for (int r = 0; r < 8; ++r) {
    const long long* w = ws + r * 8;
    uint8_t* op = out + (ptrdiff_t)r * stride;
    long long tmp10 = w[0] + w[4], tmp11 = w[0] - w[4];
    long long tmp13 = w[2] + w[6], tmp12 = MUL(w[2] - w[6], F1414) - tmp13;
    long long tmp0 = tmp10 + tmp13, tmp3 = tmp10 - tmp13, tmp1 = tmp11 + tmp12, tmp2 = tmp11 - tmp12;
    const long long z13 = w[5] + w[3], z10 = w[5] - w[3], z11 = w[1] + w[7], z12 = w[1] - w[7];
    long long tmp7 = z11 + z13;
    tmp11 = MUL(z11 - z13, F1414);
    const long long z5 = MUL(z10 + z12, F1847);
    tmp10 = MUL(z12, F1082) - z5;
    tmp12 = MUL(z10, -F2613) + z5;
    const long long tmp6 = tmp12 - tmp7, tmp5 = tmp11 - tmp6, tmp4 = tmp10 + tmp5;
    // IDESCALE(x, PASS1_BITS + 3) is a plain arithmetic shift by 5.
    op[0] = limit[((tmp0 + tmp7) >> 5) & 1023];
    op[7] = limit[((tmp0 - tmp7) >> 5) & 1023];
    op[1] = limit[((tmp1 + tmp6) >> 5) & 1023];
    op[6] = limit[((tmp1 - tmp6) >> 5) & 1023];
    op[2] = limit[((tmp2 + tmp5) >> 5) & 1023];
    op[5] = limit[((tmp2 - tmp5) >> 5) & 1023];
    op[4] = limit[((tmp3 + tmp4) >> 5) & 1023];
    op[3] = limit[((tmp3 - tmp4) >> 5) & 1023];
  }
}

#undef DEQ
#undef DESCALE
#undef MUL

/* ------------------------------------------------------------------ Huffman tables, bit reader */

typedef struct HuffTable {
  bool present;
  uint8_t values[256];
  int maxcode[18];   /* largest code of each length, -1 if none (maxcode[17] sentinel) */
  int valoffset[18]; /* values index = code + valoffset[length] */
  uint16_t fast[512]; /* 9-bit lookahead: (length << 8) | symbol, 0 when longer */
} HuffTable;

typedef struct Component {
  int id, h, v, tq;
  int bw, bh; /* allocated (MCU-padded) blocks per row / column */
  int dw, dh; /* downsampled size in samples */
  int dc_table, ac_table;
  int dc_pred;
  bool dc_seen;
  int16_t* coef; /* bw * bh blocks of 64 coefficients, natural order (NULL until allocated) */
} Component;

typedef struct BitReader {
  const uint8_t* d;
  size_t n, pos;
  uint64_t buf;
  int cnt, fake;
  bool marker;
} BitReader;

/** @brief Decoder state; every buffer it owns is released by jpeg_release(). */
typedef struct Decoder {
  jmp_buf jb;
  datamunge_status status;
  const uint8_t* d;
  size_t n, pos;
  datamunge_image_JpegInfo info;
  bool frame, exif_seen;
  int scans;
  Component comps[4];
  int ncomps;
  int hmax, vmax, mcux, mcuy;
  int quant[4][64];
  bool quant_present[4];
  HuffTable dc[4], ac[4];
  int ss, se, ah, al;
  int eobrun;
  uint8_t* planes[4]; /* rendering buffers */
  uint8_t* plane;
  int* row;
  int* colsum;
  uint8_t* out;
} Decoder;

static void jpeg_release(Decoder* dec) {
  for (int i = 0; i < 4; ++i) {
    datamunge_free(dec->comps[i].coef);
    dec->comps[i].coef = NULL;
    datamunge_free(dec->planes[i]);
    dec->planes[i] = NULL;
  }
  datamunge_free(dec->plane);
  datamunge_free(dec->row);
  datamunge_free(dec->colsum);
  datamunge_free(dec->out);
  dec->plane = NULL;
  dec->row = NULL;
  dec->colsum = NULL;
  dec->out = NULL;
}

#if defined(__GNUC__)
#define JPEG_NORETURN __attribute__((noreturn))
#else
#define JPEG_NORETURN
#endif

static JPEG_NORETURN void fail(Decoder* dec, const char* format, ...) {
  char message[256];
  va_list args;
  va_start(args, format);
  vsnprintf(message, sizeof message, format, args);
  va_end(args);
  dec->status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "decode_jpeg: %s", message);
  longjmp(dec->jb, 1);
}

static JPEG_NORETURN void fail_status(Decoder* dec, datamunge_status status, const char* message) {
  dec->status = datamunge_error(status, "%s", message);
  longjmp(dec->jb, 1);
}

static void* jpeg_calloc(Decoder* dec, size_t count, size_t size) {
  void* p = count && size && count <= SIZE_MAX / size ? datamunge_calloc(count, size) : NULL;
  if (!p) fail_status(dec, DATAMUNGE_NO_MEMORY, "decode_jpeg: out of memory");
  return p;
}

static void huff_build(Decoder* dec, HuffTable* t, const uint8_t counts[16], const uint8_t* vals, int total, bool dc) {
  memcpy(t->values, vals, (size_t)total);
  int code = 0, k = 0;
  memset(t->fast, 0, sizeof t->fast);
  for (int len = 1; len <= 16; ++len) {
    const int n = counts[len - 1];
    t->valoffset[len] = k - code;
    if (n > 0) {
      for (int i = 0; i < n; ++i, ++k, ++code) {
        if (code >= (1 << len)) fail(dec, "bad Huffman table");
        if (len <= 9) {
          const int shift = 9 - len;
          for (int j = 0; j < (1 << shift); ++j) t->fast[(code << shift) | j] = (uint16_t)((len << 8) | t->values[k]);
        }
      }
      t->maxcode[len] = code - 1;
    } else {
      t->maxcode[len] = -1;
    }
    code <<= 1;
  }
  t->maxcode[17] = 0x7FFFFFFF;
  if (dc)
    for (int i = 0; i < total; ++i)
      if (t->values[i] > 15) fail(dec, "bad DC Huffman table");
  t->present = true;
}

static void br_init(BitReader* br, const uint8_t* d, size_t n, size_t pos) {
  memset(br, 0, sizeof *br);
  br->d = d;
  br->n = n;
  br->pos = pos;
}

/* Drops buffered bits and any marker state (used at restart markers). */
static void br_reset(BitReader* br, size_t pos) {
  br->pos = pos;
  br->buf = 0;
  br->cnt = 0;
  br->fake = 0;
  br->marker = false;
}

static void br_fill(BitReader* br) {
  while (br->cnt <= 56) {
    unsigned byte = 0;
    if (br->marker) {
      byte = 0; /* libjpeg zero-fills after a marker */
    } else if (br->pos >= br->n) {
      br->fake += 8;
    } else {
      byte = br->d[br->pos];
      if (byte == 0xFF) {
        size_t p = br->pos + 1;
        while (p < br->n && br->d[p] == 0xFF) ++p;
        if (p >= br->n) {
          br->pos = br->n;
          br->fake += 8;
          byte = 0;
        } else if (br->d[p] == 0x00) {
          br->pos = p + 1; /* stuffed 0xFF */
        } else {
          br->pos = p - 1; /* leave the marker for the caller */
          br->marker = true;
          byte = 0;
        }
      } else {
        ++br->pos;
      }
    }
    br->buf = (br->buf << 8) | byte;
    br->cnt += 8;
    if (br->fake > 64) br->fake = 64;
  }
}

static int br_get_bits(BitReader* br, int n) {
  if (n == 0) return 0;
  if (br->cnt < n) br_fill(br);
  br->cnt -= n;
  return (int)((br->buf >> br->cnt) & ((1u << n) - 1));
}

static int br_get_bit(BitReader* br) { return br_get_bits(br, 1); }

static int br_decode(Decoder* dec, BitReader* br, const HuffTable* t) {
  if (br->cnt < 16) br_fill(br);
  const int look = (int)((br->buf >> (br->cnt - 9)) & 511);
  const int entry = t->fast[look];
  if (entry) {
    br->cnt -= entry >> 8;
    return entry & 255;
  }
  int len = 10;
  int code = (int)((br->buf >> (br->cnt - 10)) & 1023);
  while (code > t->maxcode[len]) {
    if (++len > 16) fail(dec, "corrupt data (bad Huffman code)");
    code = (int)((br->buf >> (br->cnt - len)) & ((1u << len) - 1));
  }
  br->cnt -= len;
  return t->values[(code + t->valoffset[len]) & 255];
}

/* Signed value of an s-bit magnitude category (HUFF_EXTEND). */
static int br_receive_extend(Decoder* dec, BitReader* br, int s) {
  if (s == 0) return 0;
  if (s > 16) fail(dec, "corrupt data (bad coefficient size)");
  const int v = br_get_bits(br, s);
  return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v;
}

static void br_check_truncation(Decoder* dec, const BitReader* br) {
  if (br->cnt < br->fake) fail(dec, "unexpected end of data (truncated file)");
}

/* ------------------------------------------------------------------ marker-level parsing */

static int next_marker(Decoder* dec) {
  for (;;) {
    while (dec->pos < dec->n && dec->d[dec->pos] != 0xFF) ++dec->pos;
    while (dec->pos < dec->n && dec->d[dec->pos] == 0xFF) ++dec->pos;
    if (dec->pos >= dec->n) return -1;
    const int m = dec->d[dec->pos++];
    if (m != 0x00) return m;
  }
}

/* Reads a segment length at pos, leaves pos at the payload and returns the payload end. */
static size_t segment(Decoder* dec) {
  if (dec->n - dec->pos < 2) fail(dec, "unexpected end of data (truncated segment)");
  const size_t len = ((size_t)dec->d[dec->pos] << 8) | dec->d[dec->pos + 1];
  if (len < 2) fail(dec, "bad segment length");
  if (len > dec->n - dec->pos) fail(dec, "unexpected end of data (truncated segment)");
  const size_t end = dec->pos + len;
  dec->pos += 2;
  return end;
}

static unsigned exif_u16(const uint8_t* t, bool le, size_t o) {
  return le ? (unsigned)(t[o] | (t[o + 1] << 8)) : (unsigned)((t[o] << 8) | t[o + 1]);
}
static size_t exif_u32(const uint8_t* t, bool le, size_t o) {
  return le ? ((size_t)exif_u16(t, le, o + 2) << 16) | exif_u16(t, le, o)
            : ((size_t)exif_u16(t, le, o) << 16) | exif_u16(t, le, o + 2);
}

static void read_exif_orientation(Decoder* dec, const uint8_t* t, size_t len) {
  if (len < 8) return;
  const bool le = t[0] == 'I' && t[1] == 'I';
  if (!le && !(t[0] == 'M' && t[1] == 'M')) return;
  if (exif_u16(t, le, 2) != 42) return;
  const size_t ifd = exif_u32(t, le, 4);
  if (ifd > len || len - ifd < 2) return;
  const unsigned count = exif_u16(t, le, ifd);
  for (unsigned i = 0; i < count; ++i) {
    const size_t e = ifd + 2 + 12 * (size_t)i;
    if (e + 12 > len) return;
    if (exif_u16(t, le, e) == 0x0112 && exif_u16(t, le, e + 2) == 3) {
      const unsigned v = exif_u16(t, le, e + 8);
      if (v >= 1 && v <= 8) dec->info.orientation = (int)v;
      return;
    }
  }
}

static void read_app(Decoder* dec, int m, size_t p, size_t end) {
  const size_t len = end - p;
  const uint8_t* s = dec->d + p;
  if (m == 0xE0 && len >= 14 && memcmp(s, "JFIF\0", 5) == 0) dec->info.jfif = true;
  if (m == 0xEE && len >= 12 && memcmp(s, "Adobe", 5) == 0) {
    dec->info.adobe = true;
    dec->info.adobe_transform = s[11];
  }
  if (m == 0xE1 && !dec->exif_seen && len >= 14 && memcmp(s, "Exif\0\0", 6) == 0) {
    dec->exif_seen = true;
    read_exif_orientation(dec, s + 6, len - 6);
  }
}

static void read_dqt(Decoder* dec) {
  const size_t end = segment(dec);
  while (dec->pos < end) {
    const int pq = dec->d[dec->pos] >> 4, tq = dec->d[dec->pos] & 15;
    ++dec->pos;
    if (tq > 3 || pq > 1) fail(dec, "bad DQT segment");
    const size_t need = pq ? 128 : 64;
    if (end - dec->pos < need) fail(dec, "bad DQT segment");
    for (int i = 0; i < 64; ++i) {
      const uint8_t* q = dec->d + dec->pos;
      const int v = pq ? (q[2 * i] << 8) | q[2 * i + 1] : q[i];
      dec->quant[tq][kNaturalOrder[i]] = v;
    }
    dec->quant_present[tq] = true;
    dec->pos += need;
  }
  dec->pos = end;
}

static void read_dht(Decoder* dec) {
  const size_t end = segment(dec);
  while (dec->pos < end) {
    if (end - dec->pos < 17) fail(dec, "bad DHT segment");
    const int tc = dec->d[dec->pos] >> 4, th = dec->d[dec->pos] & 15;
    if (tc > 1 || th > 3) fail(dec, "bad DHT segment");
    const uint8_t* counts = dec->d + dec->pos + 1;
    int total = 0;
    for (int i = 0; i < 16; ++i) total += counts[i];
    if (total > 256 || end - dec->pos - 17 < (size_t)total) fail(dec, "bad DHT segment");
    huff_build(dec, tc ? &dec->ac[th] : &dec->dc[th], counts, dec->d + dec->pos + 17, total, tc == 0);
    dec->pos += 17 + (size_t)total;
  }
  dec->pos = end;
}

static void read_frame(Decoder* dec, int m) {
  const size_t end = segment(dec);
  if (dec->frame) fail(dec, "multiple frames");
  if (end - dec->pos < 6) fail(dec, "bad SOF segment");
  const uint8_t* d = dec->d + dec->pos;
  const int precision = d[0];
  const int height = (d[1] << 8) | d[2];
  const int width = (d[3] << 8) | d[4];
  const int nc = d[5];
  if (precision != 8) fail(dec, "only 8-bit JPEGs are supported (precision %d)", precision);
  if (height == 0) fail(dec, "DNL-defined image height is not supported");
  if (width == 0) fail(dec, "bad image width");
  if (nc != 1 && nc != 3 && nc != 4) fail(dec, "unsupported component count %d", nc);
  if (end - dec->pos != 6 + 3 * (size_t)nc) fail(dec, "bad SOF segment length");
  dec->ncomps = nc;
  for (int i = 0; i < nc; ++i) {
    Component* c = &dec->comps[i];
    const uint8_t* p = d + 6 + 3 * i;
    c->id = p[0];
    c->h = p[1] >> 4;
    c->v = p[1] & 15;
    c->tq = p[2];
    if (c->h < 1 || c->h > 4 || c->v < 1 || c->v > 4 || c->tq > 3) fail(dec, "bad component parameters");
    for (int j = 0; j < i; ++j)
      if (dec->comps[j].id == c->id) fail(dec, "duplicate component id");
  }
  dec->pos = end;
  dec->frame = true;
  dec->info.width = width;
  dec->info.height = height;
  dec->info.components = nc;
  dec->info.progressive = m == 0xC2;
  for (int i = 0; i < nc; ++i) {
    const Component* c = &dec->comps[i];
    if (dec->hmax < c->h) dec->hmax = c->h;
    if (dec->vmax < c->v) dec->vmax = c->v;
    dec->info.h_sampling[i] = c->h;
    dec->info.v_sampling[i] = c->v;
  }
  dec->mcux = (width + 8 * dec->hmax - 1) / (8 * dec->hmax);
  dec->mcuy = (height + 8 * dec->vmax - 1) / (8 * dec->vmax);
  for (int i = 0; i < nc; ++i) {
    Component* c = &dec->comps[i];
    c->dw = (int)(((long long)width * c->h + dec->hmax - 1) / dec->hmax);
    c->dh = (int)(((long long)height * c->v + dec->vmax - 1) / dec->vmax);
    c->bw = dec->mcux * c->h;
    c->bh = dec->mcuy * c->v;
  }
}

static datamunge_image_JpegColorSpace color_space(const Decoder* dec) {
  if (dec->ncomps == 1) return DATAMUNGE_IMAGE_JPEGCOLORSPACE_GRAYSCALE;
  if (dec->ncomps == 3) {
    if (dec->info.jfif) return DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR;
    if (dec->info.adobe)
      return dec->info.adobe_transform == 0 ? DATAMUNGE_IMAGE_JPEGCOLORSPACE_RGB : DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR;
    if (dec->comps[0].id == 'R' && dec->comps[1].id == 'G' && dec->comps[2].id == 'B')
      return DATAMUNGE_IMAGE_JPEGCOLORSPACE_RGB;
    return DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR;
  }
  if (dec->info.adobe)
    return dec->info.adobe_transform == 0 ? DATAMUNGE_IMAGE_JPEGCOLORSPACE_CMYK : DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCCK;
  return DATAMUNGE_IMAGE_JPEGCOLORSPACE_CMYK;
}

/* ------------------------------------------------------------------ scan decoding */

static void ensure_allocated(Decoder* dec, Component* c) {
  if (c->coef) return;
  /* Every coded block costs at least one bit, so a component cannot have more blocks than 8x
   * the remaining bytes; this stops tiny corrupt headers from requesting gigabytes. */
  const long long coded = (long long)((c->dw + 7) / 8) * ((c->dh + 7) / 8);
  if (coded > 8LL * (long long)(dec->n - dec->pos) + 4096)
    fail(dec, "image dimensions exceed the available data (truncated or corrupt file)");
  c->coef = (int16_t*)jpeg_calloc(dec, (size_t)c->bw * (size_t)c->bh * 64, sizeof(int16_t));
}

/* Consumes the next RSTn marker (libjpeg tolerates other markers by zero-filling). */
static void restart(Decoder* dec, BitReader* br) {
  size_t p = br->pos;
  for (;;) {
    while (p < dec->n && dec->d[p] != 0xFF) ++p;
    size_t q = p;
    while (q < dec->n && dec->d[q] == 0xFF) ++q;
    if (q >= dec->n) fail(dec, "unexpected end of data (truncated file)");
    if (dec->d[q] == 0x00) {
      p = q + 1;
      continue;
    }
    br_reset(br, (dec->d[q] >= 0xD0 && dec->d[q] <= 0xD7) ? q + 1 : q - 1);
    return;
  }
}

static void add_dc(Decoder* dec, Component* c, int diff) {
  const long long next = (long long)c->dc_pred + diff;
  if (next > 2147483647LL || next < -2147483647LL) fail(dec, "corrupt data (DC coefficient overflow)");
  c->dc_pred = (int)next;
}

static void refine(BitReader* br, int16_t* coef, int p1, int m1) {
  if (br_get_bit(br) && (*coef & p1) == 0) *coef = (int16_t)(*coef >= 0 ? *coef + p1 : *coef + m1);
}

static void decode_block(Decoder* dec, BitReader* br, Component* c, int16_t* blk) {
  if (!dec->info.progressive) {
    add_dc(dec, c, br_receive_extend(dec, br, br_decode(dec, br, &dec->dc[c->dc_table])));
    blk[0] = (int16_t)c->dc_pred;
    const HuffTable* ac = &dec->ac[c->ac_table];
    for (int k = 1; k < 64; ++k) {
      const int rs = br_decode(dec, br, ac);
      const int r = rs >> 4, s2 = rs & 15;
      if (s2) {
        k += r;
        blk[kNaturalOrder[k]] = (int16_t)br_receive_extend(dec, br, s2);
      } else {
        if (r != 15) break;
        k += 15;
      }
    }
    return;
  }
  if (dec->ss == 0) {
    if (dec->ah == 0) { /* DC first */
      add_dc(dec, c, br_receive_extend(dec, br, br_decode(dec, br, &dec->dc[c->dc_table])));
      blk[0] = (int16_t)((unsigned)c->dc_pred << dec->al);
    } else if (br_get_bit(br)) { /* DC refine */
      blk[0] = (int16_t)(blk[0] | (1 << dec->al));
    }
    return;
  }
  const HuffTable* ac = &dec->ac[c->ac_table];
  if (dec->ah == 0) { /* AC first */
    if (dec->eobrun > 0) {
      --dec->eobrun;
      return;
    }
    for (int k = dec->ss; k <= dec->se; ++k) {
      const int rs = br_decode(dec, br, ac);
      const int r = rs >> 4, s = rs & 15;
      if (s) {
        k += r;
        blk[kNaturalOrder[k]] = (int16_t)((unsigned)br_receive_extend(dec, br, s) << dec->al);
      } else if (r == 15) {
        k += 15;
      } else {
        dec->eobrun = 1 << r;
        if (r) dec->eobrun += br_get_bits(br, r);
        --dec->eobrun;
        break;
      }
    }
    return;
  }
  /* AC refine (jdphuff.c decode_mcu_AC_refine). */
  const int p1 = 1 << dec->al, m1 = -1 * (1 << dec->al);
  int k = dec->ss;
  if (dec->eobrun == 0) {
    for (; k <= dec->se; ++k) {
      const int rs = br_decode(dec, br, ac);
      int r = rs >> 4, s = rs & 15;
      if (s) {
        s = br_get_bit(br) ? p1 : m1;
      } else if (r != 15) {
        dec->eobrun = 1 << r;
        if (r) dec->eobrun += br_get_bits(br, r);
        break;
      }
      do {
        int16_t* coef = &blk[kNaturalOrder[k]];
        if (*coef != 0) {
          refine(br, coef, p1, m1);
        } else {
          if (--r < 0) break;
        }
        ++k;
      } while (k <= dec->se);
      if (s) blk[kNaturalOrder[k]] = (int16_t)s;
    }
  }
  if (dec->eobrun > 0) {
    for (; k <= dec->se; ++k) {
      int16_t* coef = &blk[kNaturalOrder[k]];
      if (*coef != 0) refine(br, coef, p1, m1);
    }
    --dec->eobrun;
  }
}

static void read_scan(Decoder* dec) {
  const size_t end = segment(dec);
  if (end - dec->pos < 1) fail(dec, "bad SOS segment");
  const uint8_t* d = dec->d;
  const int ns = d[dec->pos];
  if (ns < 1 || ns > 4 || end - dec->pos != 4 + 2 * (size_t)ns) fail(dec, "bad SOS segment");
  int sc[4];
  int nsc = 0, blocks_per_mcu = 0;
  for (int i = 0; i < ns; ++i) {
    const int id = d[dec->pos + 1 + 2 * i], tables = d[dec->pos + 2 + 2 * i];
    int index = -1;
    for (int j = 0; j < dec->ncomps; ++j)
      if (dec->comps[j].id == id) index = j;
    bool dup = false;
    for (int j = 0; j < nsc; ++j)
      if (sc[j] == index) dup = true;
    if (index < 0 || dup) fail(dec, "bad component in SOS");
    Component* c = &dec->comps[index];
    c->dc_table = tables >> 4;
    c->ac_table = tables & 15;
    if (c->dc_table > 3 || c->ac_table > 3) fail(dec, "bad Huffman table index in SOS");
    blocks_per_mcu += c->h * c->v;
    sc[nsc++] = index;
  }
  const uint8_t* p = d + dec->pos + 1 + 2 * ns;
  dec->ss = p[0];
  dec->se = p[1];
  dec->ah = p[2] >> 4;
  dec->al = p[2] & 15;
  dec->pos = end;
  if (ns > 1 && blocks_per_mcu > 10) fail(dec, "too many blocks per MCU");
  if (dec->info.progressive) {
    if (dec->ss > dec->se || dec->se > 63 || dec->ah > 13 || dec->al > 13) fail(dec, "bad progressive scan parameters");
    if (dec->ss == 0 && dec->se != 0) fail(dec, "bad progressive scan parameters (DC scan with AC coefficients)");
    if (dec->ss > 0 && ns != 1) fail(dec, "bad progressive scan parameters (interleaved AC scan)");
  } else {
    dec->ss = 0;
    dec->se = 63;
    dec->ah = dec->al = 0;
  }
  const bool dc_scan = dec->ss == 0;
  for (int i = 0; i < nsc; ++i) {
    Component* c = &dec->comps[sc[i]];
    if (dc_scan && dec->ah == 0 && !dec->dc[c->dc_table].present) fail(dec, "missing DC Huffman table");
    if ((!dec->info.progressive || !dc_scan) && !dec->ac[c->ac_table].present) fail(dec, "missing AC Huffman table");
    if (!dc_scan && !c->dc_seen) fail(dec, "AC scan before the DC scan");
    if (!dec->quant_present[c->tq]) fail(dec, "missing quantization table");
    ensure_allocated(dec, c);
    if (dc_scan) c->dc_seen = true;
    c->dc_pred = 0;
  }
  dec->eobrun = 0;
  BitReader br;
  br_init(&br, dec->d, dec->n, dec->pos);

  /* MCU geometry: a single-component scan walks that component's own blocks. */
  const bool interleaved = ns > 1;
  const Component* c0 = &dec->comps[sc[0]];
  const int cols = interleaved ? dec->mcux : (c0->dw + 7) / 8;
  const int rows = interleaved ? dec->mcuy : (c0->dh + 7) / 8;
  const long long total = (long long)cols * rows;
  const int ri = dec->info.restart_interval;
  int to_go = ri;
  for (long long mcu = 0; mcu < total; ++mcu) {
    if (ri > 0) {
      if (to_go == 0) {
        restart(dec, &br);
        for (int i = 0; i < nsc; ++i) dec->comps[sc[i]].dc_pred = 0;
        dec->eobrun = 0;
        to_go = ri;
      }
      --to_go;
    }
    const int my = (int)(mcu / cols), mx = (int)(mcu % cols);
    if (!interleaved) {
      Component* c = &dec->comps[sc[0]];
      decode_block(dec, &br, c, c->coef + ((size_t)my * c->bw + mx) * 64);
    } else {
      for (int i = 0; i < nsc; ++i) {
        Component* c = &dec->comps[sc[i]];
        for (int v = 0; v < c->v; ++v)
          for (int h = 0; h < c->h; ++h) {
            const size_t by = (size_t)my * c->v + v, bx = (size_t)mx * c->h + h;
            decode_block(dec, &br, c, c->coef + (by * c->bw + bx) * 64);
          }
      }
    }
    br_check_truncation(dec, &br);
  }
  dec->pos = br.pos;
  ++dec->scans;
}

/* Walks the marker stream; stops at the first SOS when header_only. */
static void run(Decoder* dec, bool header_only) {
  const uint8_t* d = dec->d;
  if (dec->n < 3 || d[0] != 0xFF || d[1] != 0xD8) fail(dec, "not a JPEG file (missing SOI marker)");
  dec->pos = 2;
  for (;;) {
    const int m = next_marker(dec);
    /* A missing EOI means a truncated file (TensorFlow rejects it too, even after the last scan). */
    if (m < 0) fail(dec, "unexpected end of data (truncated file)");
    if (m == 0xD9) {
      if (!dec->frame) fail(dec, "no frame before EOI");
      if (header_only) return;
      break;
    }
    if (m >= 0xD0 && m <= 0xD7) continue; /* stray RST (libjpeg: warning) */
    if (m == 0x01) continue;              /* TEM */
    switch (m) {
      case 0xC0:
      case 0xC1:
      case 0xC2: read_frame(dec, m); break;
      case 0xC4: read_dht(dec); break;
      case 0xCC: fail(dec, "arithmetic-coded JPEG is not supported");
      case 0xDB: read_dqt(dec); break;
      case 0xDD: {
        const size_t end = segment(dec);
        if (end - dec->pos < 2) fail(dec, "bad DRI segment");
        dec->info.restart_interval = (d[dec->pos] << 8) | d[dec->pos + 1];
        dec->pos = end;
        break;
      }
      case 0xDA:
        if (!dec->frame) fail(dec, "SOS before SOF");
        if (header_only) return;
        read_scan(dec);
        break;
      case 0xE0:
      case 0xE1:
      case 0xEE: {
        const size_t end = segment(dec);
        read_app(dec, m, dec->pos, end);
        dec->pos = end;
        break;
      }
      case 0xDC: fail(dec, "DNL marker (height defined after the first scan) is not supported");
      default:
        if (m >= 0xC3 && m <= 0xCF) fail(dec, "unsupported JPEG process (lossless, hierarchical or arithmetic)");
        dec->pos = segment(dec); /* APPn, COM and other segments with a length */
    }
  }
  if (dec->scans == 0) fail(dec, "no image data");
}

/* ------------------------------------------------------------------ reconstruction */

/* libjpeg color conversion tables (jdcolor.c, SCALEBITS 16). */
typedef struct ColorTables {
  int cr_r[256], cb_b[256];
  long long cr_g[256], cb_g[256];
} ColorTables;

static long long fix16(double x) { return (long long)(x * (1LL << 16) + 0.5); }

static void color_tables(ColorTables* t) {
  const long long half = 1LL << 15;
  for (int i = 0; i < 256; ++i) {
    const long long x = i - 128;
    t->cr_r[i] = (int)((fix16(1.40200) * x + half) >> 16);
    t->cb_b[i] = (int)((fix16(1.77200) * x + half) >> 16);
    t->cr_g[i] = -fix16(0.71414) * x;
    t->cb_g[i] = -fix16(0.34414) * x + half;
  }
}

/* IDCT of one component, then upsampling to the full image size (into dec->planes[index]). */
static void component_plane(Decoder* dec, int index, const datamunge_image_JpegDecodeOptions* options) {
  Component* c = &dec->comps[index];
  if (dec->hmax % c->h != 0 || dec->vmax % c->v != 0)
    fail(dec, "non-integral chroma sampling ratios are not supported");
  if (!c->coef) c->coef = (int16_t*)jpeg_calloc(dec, (size_t)c->bw * (size_t)c->bh * 64, sizeof(int16_t));
  const int cols = (c->dw + 7) / 8, rows = (c->dh + 7) / 8;
  const int stride = cols * 8;
  dec->plane = (uint8_t*)jpeg_calloc(dec, (size_t)stride * (size_t)rows * 8, 1);
  uint8_t* plane = dec->plane;
  const int* q = dec->quant[c->tq];
  int scaled[64];
  const bool fast = options->dct_method == DATAMUNGE_IMAGE_JPEGDCTMETHOD_INTEGER_FAST;
  if (fast)
    for (int i = 0; i < 64; ++i) scaled[i] = (int16_t)(((long long)q[i] * kAanScales[i] + (1 << 11)) >> 12);
  for (int by = 0; by < rows; ++by)
    for (int bx = 0; bx < cols; ++bx) {
      const int16_t* blk = c->coef + ((size_t)by * c->bw + bx) * 64;
      uint8_t* out = plane + (size_t)by * 8 * stride + (size_t)bx * 8;
      if (fast) idct_ifast(blk, scaled, out, stride);
      else idct_islow(blk, q, out, stride);
    }

  const int w = dec->info.width, h = dec->info.height;
  const int hx = dec->hmax / c->h, vy = dec->vmax / c->v;
  dec->planes[index] = (uint8_t*)jpeg_calloc(dec, (size_t)w * (size_t)h, 1);
  uint8_t* full = dec->planes[index];
#define IN(y, x) ((int)plane[(size_t)(y) * stride + (size_t)(x)])
  const bool fancy = options->fancy_upsampling;
  const int dw = c->dw, dh = c->dh;
  dec->row = (int*)jpeg_calloc(dec, (size_t)(2 * dw + 2), sizeof(int));
  int* row = dec->row;
  if (hx == 1 && vy == 1) {
    for (int y = 0; y < h; ++y) memcpy(full + (size_t)y * w, plane + (size_t)y * stride, (size_t)w);
  } else if (hx == 2 && vy == 1 && fancy && dw > 2) { /* h2v1_fancy_upsample */
    for (int y = 0; y < h; ++y) {
      uint8_t* o = full + (size_t)y * w;
      for (int x = 0; x < dw; ++x) {
        const int cur = IN(y, x) * 3;
        const int left = IN(y, x > 0 ? x - 1 : 0), right = IN(y, x < dw - 1 ? x + 1 : dw - 1);
        row[2 * x] = (cur + left + 1) >> 2;
        row[2 * x + 1] = (cur + right + 2) >> 2;
      }
      for (int x = 0; x < w; ++x) o[x] = (uint8_t)row[x];
    }
  } else if (hx == 1 && vy == 2 && fancy) { /* h1v2_fancy_upsample */
    for (int y = 0; y < h; ++y) {
      const int iy = y / 2;
      const int ny = (y % 2 == 0) ? (iy - 1 > 0 ? iy - 1 : 0) : (iy + 1 < dh - 1 ? iy + 1 : dh - 1);
      const int bias = (y % 2 == 0) ? 1 : 2;
      uint8_t* o = full + (size_t)y * w;
      for (int x = 0; x < w; ++x) o[x] = (uint8_t)((IN(iy, x) * 3 + IN(ny, x) + bias) >> 2);
    }
  } else if (hx == 2 && vy == 2 && fancy && dw > 2) { /* h2v2_fancy_upsample */
    dec->colsum = (int*)jpeg_calloc(dec, (size_t)dw, sizeof(int));
    int* colsum = dec->colsum;
    for (int y = 0; y < h; ++y) {
      const int iy = y / 2;
      const int ny = (y % 2 == 0) ? (iy - 1 > 0 ? iy - 1 : 0) : (iy + 1 < dh - 1 ? iy + 1 : dh - 1);
      for (int x = 0; x < dw; ++x) colsum[x] = IN(iy, x) * 3 + IN(ny, x);
      for (int x = 0; x < dw; ++x) {
        const int cur = colsum[x] * 3;
        const int left = colsum[x > 0 ? x - 1 : 0];
        const int right = colsum[x < dw - 1 ? x + 1 : dw - 1];
        row[2 * x] = (cur + left + 8) >> 4;
        row[2 * x + 1] = (cur + right + 7) >> 4;
      }
      uint8_t* o = full + (size_t)y * w;
      for (int x = 0; x < w; ++x) o[x] = (uint8_t)row[x];
    }
    datamunge_free(dec->colsum);
    dec->colsum = NULL;
  } else { /* box replication (h2v1/h2v2 plain, int_upsample) */
    for (int y = 0; y < h; ++y) {
      uint8_t* o = full + (size_t)y * w;
      for (int x = 0; x < w; ++x) o[x] = (uint8_t)IN(y / vy, x / hx);
    }
  }
#undef IN
  datamunge_free(dec->row);
  dec->row = NULL;
  datamunge_free(dec->plane);
  dec->plane = NULL;
}

static void render(Decoder* dec, const datamunge_image_JpegDecodeOptions* options, int* channels_out) {
  const datamunge_image_JpegColorSpace cs = color_space(dec);
  int channels = options->channels;
  if (channels != 0 && channels != 1 && channels != 3)
    fail_status(dec, DATAMUNGE_INVALID_ARGUMENT, "decode_jpeg: channels must be 0, 1 or 3");
  if (channels == 0) channels = cs == DATAMUNGE_IMAGE_JPEGCOLORSPACE_GRAYSCALE ? 1 : 3;
  if (channels == 1 && (cs == DATAMUNGE_IMAGE_JPEGCOLORSPACE_CMYK || cs == DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCCK))
    fail(dec, "grayscale output from CMYK/YCCK is not supported");
  /* libjpeg only processes the luma component when converting YCbCr/gray to grayscale. */
  const bool luma_only =
      channels == 1 && (cs == DATAMUNGE_IMAGE_JPEGCOLORSPACE_GRAYSCALE || cs == DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR);
  const int used = luma_only ? 1 : dec->ncomps;
  for (int c = 0; c < used; ++c) component_plane(dec, c, options);

  const int w = dec->info.width, h = dec->info.height;
  const size_t npix = (size_t)w * (size_t)h;
  dec->out = (uint8_t*)jpeg_calloc(dec, npix, (size_t)channels);
  uint8_t* out = dec->out;
  uint8_t* const* planes = dec->planes;
  *channels_out = channels;
  if (channels == 1) {
    if (luma_only) {
      memcpy(out, planes[0], npix);
    } else { /* RGB -> gray, libjpeg rgb_gray_convert */
      for (size_t i = 0; i < npix; ++i)
        out[i] = (uint8_t)((planes[0][i] * 19595LL + planes[1][i] * 38470LL + planes[2][i] * 7471LL + 32768) >> 16);
    }
    return;
  }
  ColorTables t;
  color_tables(&t);
  switch (cs) {
    case DATAMUNGE_IMAGE_JPEGCOLORSPACE_GRAYSCALE:
      for (size_t i = 0; i < npix; ++i) out[3 * i] = out[3 * i + 1] = out[3 * i + 2] = planes[0][i];
      break;
    case DATAMUNGE_IMAGE_JPEGCOLORSPACE_RGB:
      for (size_t i = 0; i < npix; ++i)
        for (int c = 0; c < 3; ++c) out[3 * i + (size_t)c] = planes[c][i];
      break;
    case DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR:
      for (size_t i = 0; i < npix; ++i) {
        const int y = planes[0][i], cb = planes[1][i], cr = planes[2][i];
        out[3 * i] = clamp255(y + t.cr_r[cr]);
        out[3 * i + 1] = clamp255(y + (int)((t.cb_g[cb] + t.cr_g[cr]) >> 16));
        out[3 * i + 2] = clamp255(y + t.cb_b[cb]);
      }
      break;
    case DATAMUNGE_IMAGE_JPEGCOLORSPACE_CMYK:
    case DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCCK:
      for (size_t i = 0; i < npix; ++i) {
        int c = planes[0][i], m = planes[1][i], ye = planes[2][i];
        const int k = planes[3][i];
        if (cs == DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCCK) { /* libjpeg ycck_cmyk_convert */
          const int y = c, cb = m, cr = ye;
          c = clamp255(255 - (y + t.cr_r[cr]));
          m = clamp255(255 - (y + (int)((t.cb_g[cb] + t.cr_g[cr]) >> 16)));
          ye = clamp255(255 - (y + t.cb_b[cb]));
        }
        /* TensorFlow's CMYK -> RGB (Adobe files store inverted CMYK). */
        if (dec->info.adobe) {
          out[3 * i] = (uint8_t)(k * c / 255);
          out[3 * i + 1] = (uint8_t)(k * m / 255);
          out[3 * i + 2] = (uint8_t)(k * ye / 255);
        } else {
          out[3 * i] = (uint8_t)((255 - k) * (255 - c) / 255);
          out[3 * i + 1] = (uint8_t)((255 - k) * (255 - m) / 255);
          out[3 * i + 2] = (uint8_t)((255 - k) * (255 - ye) / 255);
        }
      }
      break;
  }
}

/* ------------------------------------------------------------------ public API */

static Decoder* jpeg_new(const uint8_t* data, size_t size) {
  Decoder* dec = (Decoder*)datamunge_calloc(1, sizeof(Decoder));
  if (!dec) return NULL;
  dec->d = data;
  dec->n = size;
  dec->info.color_space = DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR;
  dec->info.adobe_transform = -1;
  dec->info.orientation = 1;
  dec->hmax = dec->vmax = 1;
  dec->se = 63;
  return dec;
}

static void jpeg_info_of(const Decoder* dec, datamunge_image_JpegInfo* out) {
  *out = dec->info;
  out->color_space = color_space(dec);
}

bool datamunge_image_is_jpeg(const uint8_t* data, size_t size) {
  return size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
}

datamunge_status datamunge_image_jpeg_info(const uint8_t* data, size_t size, datamunge_image_JpegInfo* out) {
  Decoder* dec = jpeg_new(data, size);
  if (!dec) return datamunge_error(DATAMUNGE_NO_MEMORY, "decode_jpeg: out of memory");
  datamunge_status s = DATAMUNGE_OK;
  if (setjmp(dec->jb) == 0) {
    run(dec, true);
    jpeg_info_of(dec, out);
  } else {
    s = dec->status;
  }
  jpeg_release(dec);
  datamunge_free(dec);
  return s;
}

datamunge_status datamunge_image_decode_jpeg(const uint8_t* data, size_t size,
                                             const datamunge_image_JpegDecodeOptions* options,
                                             datamunge_image_JpegInfo* info, uint8_t** pixels, int* width, int* height,
                                             int* channels) {
  *pixels = NULL;
  *width = *height = *channels = 0;
  datamunge_image_JpegDecodeOptions defaults;
  defaults.channels = 0;
  defaults.dct_method = DATAMUNGE_IMAGE_JPEGDCTMETHOD_INTEGER_FAST;
  defaults.fancy_upsampling = true;
  if (!options) options = &defaults;
  Decoder* dec = jpeg_new(data, size);
  if (!dec) return datamunge_error(DATAMUNGE_NO_MEMORY, "decode_jpeg: out of memory");
  datamunge_status s = DATAMUNGE_OK;
  int ch = 0;
  if (setjmp(dec->jb) == 0) {
    run(dec, false);
    if (info) jpeg_info_of(dec, info);
    render(dec, options, &ch);
    *pixels = dec->out;
    dec->out = NULL;
    *width = dec->info.width;
    *height = dec->info.height;
    *channels = ch;
  } else {
    s = dec->status;
  }
  jpeg_release(dec);
  datamunge_free(dec);
  return s;
}

datamunge_status datamunge_image_jpeg_read_file(const char* path, const char* who, uint8_t** bytes, size_t* size) {
  *bytes = NULL;
  *size = 0;
  FILE* f = fopen(path, "rb");
  if (!f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: cannot open %s", who, path);
  size_t cap = 0, n = 0;
  uint8_t* buf = NULL;
  for (;;) {
    if (n == cap) {
      const size_t next = cap ? cap * 2 : 65536;
      uint8_t* p = next > cap ? (uint8_t*)datamunge_realloc(buf, next) : NULL;
      if (!p) {
        datamunge_free(buf);
        fclose(f);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who);
      }
      buf = p;
      cap = next;
    }
    const size_t got = fread(buf + n, 1, cap - n, f);
    n += got;
    if (got == 0) break;
  }
  if (ferror(f)) {
    const int error = errno;
    datamunge_free(buf);
    fclose(f);
    errno = error;
    return datamunge_error(DATAMUNGE_IO_ERROR, "%s: error reading %s: %s", who, path, strerror(error));
  }
  fclose(f);
  *bytes = buf;
  *size = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_apply_exif_orientation(const uint8_t* src, int w, int h, int ch, int orientation,
                                                        uint8_t* dst) {
  if (orientation < 1 || orientation > 8)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "apply_exif_orientation: orientation must be 1..8");
  const bool swap = orientation >= 5;
  const int ow = swap ? h : w, oh = swap ? w : h;
  for (int y = 0; y < oh; ++y)
    for (int x = 0; x < ow; ++x) {
      int sx = x, sy = y; /* source pixel for output (x, y) */
      switch (orientation) {
        case 2: sx = w - 1 - x; break;
        case 3: sx = w - 1 - x; sy = h - 1 - y; break;
        case 4: sy = h - 1 - y; break;
        case 5: sx = y; sy = x; break;
        case 6: sx = y; sy = h - 1 - x; break;
        case 7: sx = w - 1 - y; sy = h - 1 - x; break;
        case 8: sx = w - 1 - y; sy = x; break;
        default: break;
      }
      memcpy(dst + ((size_t)y * ow + x) * ch, src + ((size_t)sy * w + sx) * ch, (size_t)ch);
    }
  return DATAMUNGE_OK;
}
