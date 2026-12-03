/** @file text.c
 *  @brief Private: text layout in the embedded Computer Modern font (see text.h).
 */
#include "text.h"

#include "../cmu_serif_font_data.h"

uint32_t datamunge_plot_detail_utf8_next(const char* text, size_t n, size_t* i) {
  const size_t at = *i;
  const unsigned lead = (unsigned char)text[at];
  const int extra = lead < 0x80 ? 0
                    : (lead >> 5) == 0x6  ? 1
                    : (lead >> 4) == 0xE  ? 2
                    : (lead >> 3) == 0x1E ? 3
                                          : -1;
  if (extra < 0 || at + (size_t)extra >= n) {
    *i = at + 1;
    return 0xFFFDu;
  }
  uint32_t cp = extra == 0 ? lead : (lead & (0x3Fu >> extra));
  for (int k = 1; k <= extra; ++k) {
    const unsigned next = (unsigned char)text[at + (size_t)k];
    if ((next & 0xC0u) != 0x80u) {
      *i = at + 1;
      return 0xFFFDu;
    }
    cp = (cp << 6) | (next & 0x3Fu);
  }
  *i = at + (size_t)extra + 1;
  return cp;
}

/* First glyph whose code point is not below cp (the table is sorted and its keys are unique). */
static size_t lower_glyph(uint32_t cp) {
  size_t lo = 0, len = DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT;
  while (len > 0) {
    const size_t half = len / 2;
    if (datamunge_plot_cmu_serif_glyphs[lo + half].codepoint < cp) {
      lo += half + 1;
      len -= half + 1;
    } else {
      len = half;
    }
  }
  return lo;
}

size_t datamunge_plot_detail_glyph_index(uint32_t cp) {
  const size_t at = lower_glyph(cp);
  if (at != DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT && datamunge_plot_cmu_serif_glyphs[at].codepoint == cp) return at;
  return cp == (uint32_t)'?' ? 0 : datamunge_plot_detail_glyph_index((uint32_t)'?');
}

int datamunge_plot_detail_kerning(size_t left, size_t right) {
  size_t lo = 0, len = DATAMUNGE_PLOT_CMU_SERIF_KERN_COUNT;
  while (len > 0) {
    const size_t half = len / 2;
    const datamunge_plot_CmuSerifKern* k = &datamunge_plot_cmu_serif_kerning[lo + half];
    const int below = k->left < left || (k->left == left && k->right < right);
    if (below) {
      lo += half + 1;
      len -= half + 1;
    } else {
      len = half;
    }
  }
  if (lo != DATAMUNGE_PLOT_CMU_SERIF_KERN_COUNT && datamunge_plot_cmu_serif_kerning[lo].left == left &&
      datamunge_plot_cmu_serif_kerning[lo].right == right)
    return datamunge_plot_cmu_serif_kerning[lo].value;
  return 0;
}

size_t datamunge_plot_detail_layout_glyphs(const char* text, size_t n, size_t* indices, double* offsets,
                                           double* advance) {
  double pen = 0.0;
  size_t count = 0;
  for (size_t i = 0; i < n;) {
    const size_t index = datamunge_plot_detail_glyph_index(datamunge_plot_detail_utf8_next(text, n, &i));
    if (count != 0) pen += datamunge_plot_detail_kerning(indices[count - 1], index);
    indices[count] = index;
    offsets[count] = pen;
    ++count;
    pen += datamunge_plot_cmu_serif_glyphs[index].advance;
  }
  *advance = pen;
  return count;
}

double datamunge_plot_detail_text_advance(const char* text, size_t n) {
  /* Same sums in the same order as datamunge_plot_detail_layout_glyphs(), without the arrays. */
  double pen = 0.0;
  size_t previous = 0;
  int first = 1;
  for (size_t i = 0; i < n;) {
    const size_t index = datamunge_plot_detail_glyph_index(datamunge_plot_detail_utf8_next(text, n, &i));
    if (!first) pen += datamunge_plot_detail_kerning(previous, index);
    first = 0;
    previous = index;
    pen += datamunge_plot_cmu_serif_glyphs[index].advance;
  }
  return pen;
}

double datamunge_plot_detail_text_width(const char* text, size_t n, double px) {
  return datamunge_plot_detail_text_advance(text, n) * px / DATAMUNGE_PLOT_CMU_SERIF_UNITS_PER_EM;
}
