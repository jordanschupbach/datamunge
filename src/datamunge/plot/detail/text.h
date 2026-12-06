/** @file text.h
 *  @brief Private: text layout in the embedded Computer Modern font (UTF-8 decoding, glyph
 *         lookup, pair kerning, glyph positions and widths).
 *
 *  Used by table_figure.c, heatmap.c, and the native SVG and raster renderers.
 *  Diagram has its own script-aware layout without kerning and shares the font tables.
 *  This private header is included with a path relative to src/datamunge/plot/.
 */
#ifndef DATAMUNGE_PLOT_DETAIL_TEXT_H
#define DATAMUNGE_PLOT_DETAIL_TEXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Decodes the UTF-8 sequence at @p text[*i] and advances *i past it.
 *  An invalid leading tag or a missing or invalid continuation byte gives U+FFFD and advances
 *  one byte. Encodings with valid byte tags are decoded without further scalar validation.
 *  @param text UTF-8 bytes.
 *  @param n Their number (*i < n).
 *  @param i In: position of the sequence; out: position after it.
 *  @return The code point. */
uint32_t datamunge_plot_detail_utf8_next(const char* text, size_t n, size_t* i);

/** @brief Index of @p cp in the embedded glyph table, or of '?' when the font lacks it. */
size_t datamunge_plot_detail_glyph_index(uint32_t cp);

/** @brief Pair kerning between two glyph indices, in font units (0 when unkerned). */
int datamunge_plot_detail_kerning(size_t left, size_t right);

/** @brief Lays out @p text: glyph indices and each glyph's pen x offset in font units.
 *  @param text UTF-8 bytes.
 *  @param n Their number.
 *  @param indices Receives one glyph index per code point (room for @p n entries).
 *  @param offsets Receives each glyph's pen offset (room for @p n entries).
 *  @param advance Receives the total advance in font units.
 *  @return The number of glyphs (at most @p n). */
size_t datamunge_plot_detail_layout_glyphs(const char* text, size_t n, size_t* indices, double* offsets,
                                           double* advance);

/** @brief Total advance of @p text in font units (kerning included). */
double datamunge_plot_detail_text_advance(const char* text, size_t n);

/** @brief Width in pixels of @p text at @p px pixels per em: advance * px / units_per_em. */
double datamunge_plot_detail_text_width(const char* text, size_t n, double px);

#ifdef __cplusplus
}
#endif

#endif /* DATAMUNGE_PLOT_DETAIL_TEXT_H */
