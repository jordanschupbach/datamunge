/** @file text_test.c
 *  @brief Checks the private embedded font and UTF-8 layout used by SVG, raster and tables.
 */
#include "../../../src/datamunge/plot/cmu_serif_font_data.h"
#include "../../../src/datamunge/plot/detail/text.h"
#include "../check.h"

#include <stdbool.h>

static void check_font(void) {
  size_t operations = 0, points = 0;
  uint32_t previous = 0;
  const size_t arity[] = {1,1,2,3,0};
  for (size_t i = 0; i < DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT; ++i) {
    const datamunge_plot_CmuSerifGlyph glyph = datamunge_plot_cmu_serif_glyphs[i];
    CHECK(glyph.codepoint > previous);
    CHECK(datamunge_plot_detail_glyph_index(glyph.codepoint) == i);
    CHECK(glyph.op_begin == operations && glyph.point_begin == points);
    CHECK(glyph.op_begin <= DATAMUNGE_PLOT_CMU_SERIF_OP_COUNT);
    if (glyph.op_begin > DATAMUNGE_PLOT_CMU_SERIF_OP_COUNT) return;
    CHECK(glyph.op_count <= DATAMUNGE_PLOT_CMU_SERIF_OP_COUNT - glyph.op_begin);
    if (glyph.op_count > DATAMUNGE_PLOT_CMU_SERIF_OP_COUNT - glyph.op_begin) return;

    bool open = false;
    for (size_t op = glyph.op_begin; op < glyph.op_begin + glyph.op_count; ++op) {
      const unsigned command = datamunge_plot_cmu_serif_ops[op];
      CHECK(command < sizeof(arity) / sizeof(arity[0]));
      if (command >= sizeof(arity) / sizeof(arity[0])) return;
      CHECK(command == DATAMUNGE_PLOT_CMU_SERIF_MOVE ? !open : open);
      open = command != DATAMUNGE_PLOT_CMU_SERIF_CLOSE;
      points += arity[command];
    }
    CHECK(!open);
    operations += glyph.op_count;
    previous = glyph.codepoint;
  }
  CHECK(operations == DATAMUNGE_PLOT_CMU_SERIF_OP_COUNT);
  CHECK(points * 2 == DATAMUNGE_PLOT_CMU_SERIF_POINT_VALUES);

  size_t next_pair = 0;
  for (size_t left = 0; left < DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT; ++left) {
    for (size_t right = 0; right < DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT; ++right) {
      int expected = 0;
      if (next_pair < DATAMUNGE_PLOT_CMU_SERIF_KERN_COUNT) {
        const datamunge_plot_CmuSerifKern pair = datamunge_plot_cmu_serif_kerning[next_pair];
        if (pair.left == left && pair.right == right) {
          expected = pair.value;
          ++next_pair;
        }
      }
      CHECK(datamunge_plot_detail_kerning(left,right) == expected);
    }
  }
  CHECK(next_pair == DATAMUNGE_PLOT_CMU_SERIF_KERN_COUNT);
}

static void check_text(void) {
  const char mixed[] = "AV\xc3\xbc\xe2\x89\xa4\xf0\x9f\x90\xac\0Z";
  const uint32_t scalars[] = {'A','V',0xfcu,0x2264u,0x1f42cu,0,'Z'};
  const size_t boundaries[] = {1,2,4,7,11,12,13};
  size_t cursor = 0;
  for (size_t i = 0; i < sizeof(scalars) / sizeof(scalars[0]); ++i) {
    CHECK(datamunge_plot_detail_utf8_next(mixed,sizeof(mixed)-1,&cursor) == scalars[i]);
    CHECK(cursor == boundaries[i]);
  }

  const char malformed[] = "\xe2" "A\xa0\xf0\x9f";
  const uint32_t recovered[] = {0xfffdu,'A',0xfffdu,0xfffdu,0xfffdu};
  cursor = 0;
  for (size_t i = 0; i < sizeof(recovered) / sizeof(recovered[0]); ++i) {
    CHECK(datamunge_plot_detail_utf8_next(malformed,sizeof(malformed)-1,&cursor) == recovered[i]);
    CHECK(cursor == i + 1);
  }

  const size_t fallback = datamunge_plot_detail_glyph_index('?');
  CHECK(datamunge_plot_detail_glyph_index(0xfffdu) == fallback);
  CHECK(datamunge_plot_detail_glyph_index(0x1f42cu) == fallback);
  size_t glyphs[sizeof(mixed)];
  double offsets[sizeof(mixed)], advance = -1;
  const size_t count = datamunge_plot_detail_layout_glyphs(mixed,sizeof(mixed)-1,glyphs,offsets,&advance);
  CHECK(count == sizeof(scalars) / sizeof(scalars[0]));
  if (count != sizeof(scalars) / sizeof(scalars[0])) return;
  double expected_advance = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t glyph = datamunge_plot_detail_glyph_index(scalars[i]);
    CHECK(glyphs[i] == glyph);
    if (i) expected_advance += datamunge_plot_detail_kerning(glyphs[i-1],glyph);
    CHECK(offsets[i] == expected_advance);
    expected_advance += datamunge_plot_cmu_serif_glyphs[glyph].advance;
  }
  CHECK(advance == expected_advance);
  CHECK(datamunge_plot_detail_text_width(mixed,sizeof(mixed)-1,DATAMUNGE_PLOT_CMU_SERIF_UNITS_PER_EM) == advance);
  CHECK(datamunge_plot_detail_text_advance(mixed,sizeof(mixed)-1) == advance);
  CHECK(datamunge_plot_detail_text_advance(NULL,0) == 0);
}

int main(void) {
  check_font();
  check_text();
  return check_finish();
}
