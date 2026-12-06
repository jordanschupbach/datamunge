/** @file confusion_plot.c
 *  @brief Compact, annotated SVG confusion matrices and checked file output. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/confusion_plot.h>
#include <inttypes.h>
#include <math.h>

#include "../base/text_impl.h"
#include "binary_impl.h"

/** @brief Append known NUL-terminated markup to a native text builder. */
static void append(datamunge_text_buffer* out, const char* text) {
  datamunge_text_append(out, datamunge_text_of(text));
}

/** @brief Append a sequence of literal or preformatted fragments. */
static void append_parts(datamunge_text_buffer* out, const char* const* parts, size_t count) {
  for (size_t i = 0; i < count; ++i)
    append(out, parts[i]);
}

/** @brief Join known XML fragments with their preformatted values in order. */
#define APPEND_PARTS(out, ...)      \
  append_parts(                     \
      out,                          \
      (const char*[]){__VA_ARGS__}, \
      sizeof((const char*[]){__VA_ARGS__}) / sizeof(const char*))

/** @brief Format an unsigned integer from the end of a 24-byte buffer. */
static const char* decimal(uint64_t value, char buffer[24]) {
  char* cursor = buffer + 23;
  *cursor      = '\0';
  do {
    *--cursor = (char)('0' + value % 10);
    value /= 10;
  } while (value);
  return cursor;
}

/** @brief Append escaped XML text, preserving UTF-8 and replacing unsupported control bytes. */
static void escaped(datamunge_text_buffer* out, datamunge_text text) {
  size_t start = 0;
  for (size_t i = 0; i < text.size; ++i) {
    const unsigned char byte        = (unsigned char)text.data[i];
    const char*         replacement = NULL;
    switch (byte) {
      case '&':
        replacement = "&amp;";
        break;
      case '<':
        replacement = "&lt;";
        break;
      case '>':
        replacement = "&gt;";
        break;
      case '"':
        replacement = "&quot;";
        break;
      case '\'':
        replacement = "&apos;";
        break;
      default:
        if (byte < 32 && byte != 9 && byte != 10 && byte != 13)
          replacement = "?";
        break;
    }
    if (replacement) {
      datamunge_text_append(out, datamunge_text_n(text.data + start, i - start));
      append(out, replacement);
      start = i + 1;
    }
  }
  if (text.size > start)
    datamunge_text_append(out, datamunge_text_n(text.data + start, text.size - start));
}

/** @brief Measure text with two monospace columns per non-ASCII code point. */
static size_t text_cells(datamunge_text text) {
  size_t columns = 0;
  for (size_t i = 0; i < text.size; ++i) {
    const unsigned char c = (unsigned char)text.data[i];
    if ((c & 0xc0) != 0x80)
      columns += c < 128 ? 1u : 2u;
  }
  return columns;
}

/** @brief Convert an explicitly validated ASCII hex digit into a nibble. */
static int hex_digit(unsigned char c) {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

/** @brief Parse a six-digit RGB color without relying on the current locale. */
static bool rgb(datamunge_text color, int out[3]) {
  if (!color.data || color.size != 7 || color.data[0] != '#')
    return false;
  for (size_t channel = 0; channel < 3; ++channel) {
    const int high = hex_digit((unsigned char)color.data[1 + 2 * channel]);
    const int low  = hex_digit((unsigned char)color.data[2 + 2 * channel]);
    if (high < 0 || low < 0)
      return false;
    out[channel] = high * 16 + low;
  }
  return true;
}

datamunge_nn_ConfusionMatrixPlotOptions datamunge_nn_confusion_plot_defaults(void) {
  return (datamunge_nn_ConfusionMatrixPlotOptions){.title = datamunge_text_of("Confusion matrix"),
                                                   .normalization = DATAMUNGE_NN_CONFUSION_NONE,
                                                   .cell_size     = 48.0,
                                                   .font_size     = 12.0,
                                                   .show_values   = true,
                                                   .low_color     = datamunge_text_of("#F1F5F9"),
                                                   .high_color    = datamunge_text_of("#2563EB")};
}

/** @brief A reusable escaped label in the shared label buffer. */
typedef struct Label {
  size_t offset, length;
  char   index[24], x[24], center_x[24];
} Label;

/** @brief Escape each label once, preserving its original display width. */
static size_t write_labels(
    const datamunge_nn_ConfusionMatrixPlotOptions* options,
    size_t                                         n,
    Label*                                         labels,
    datamunge_text_buffer*                         text) {
  size_t longest = 1;
  for (size_t i = 0; i < n && !text->failed; ++i) {
    labels[i].offset = text->size;
    char        digits[24];
    const char* index = decimal(i, digits);
    memcpy(labels[i].index, index, (size_t)(digits + sizeof digits - index));
    size_t width;
    if (options->label_count) {
      const datamunge_text raw = options->labels[i];
      escaped(text, raw);
      width = text_cells(raw);
    } else {
      append(text, labels[i].index);
      width = text->size - labels[i].offset;
    }
    labels[i].length = text->size - labels[i].offset;
    if (width > longest)
      longest = width;
  }
  return longest;
}

/** @brief Append a pre-escaped label. */
static void
append_label(datamunge_text_buffer* out, const datamunge_text_buffer* labels, Label label) {
  if (label.length)
    datamunge_text_append(out, datamunge_text_n(labels->data + label.offset, label.length));
}

/** @brief Serialize one wrapped visual title line. */
static void title_line(datamunge_text_buffer* out, datamunge_text text, double y, double font) {
  char position[24], size[24];
  APPEND_PARTS(
      out,
      "<text x=\"14\" y=\"",
      datamunge_text_format_g6(position, y),
      "\" font-size=\"",
      datamunge_text_format_g6(size, font),
      "\" font-weight=\"bold\">");
  escaped(out, text);
  append(out, "</text>\n");
}

/** @brief Wrap the title at spaces and hyphens, retaining explicit newlines. */
static size_t wrap_title(
    datamunge_text         title,
    size_t                 limit,
    double                 font,
    double                 line_height,
    datamunge_text_buffer* out) {
  size_t start = 0, split = SIZE_MAX, columns = 0, lines = 0;
  double y = 20.0;
  for (size_t i = 0; i < title.size && !out->failed; ++i) {
    const unsigned char c = (unsigned char)title.data[i];
    if ((c & 0xc0) == 0x80)
      continue;
    const size_t cells = c < 128 ? 1u : 2u;
    if (columns + cells > limit || c == '\n') {
      if (c != '\n' && c != ' ' && split != SIZE_MAX && split > start) {
        const size_t end = split + (title.data[split] == '-');
        title_line(out, datamunge_text_n(title.data + start, end - start), y, font);
        start   = split + 1;
        columns = text_cells(datamunge_text_n(title.data + start, i - start));
      } else {
        title_line(out, datamunge_text_n(title.data + start, i - start), y, font);
        start   = i;
        columns = 0;
      }
      split = SIZE_MAX;
      ++lines;
      y += line_height;
    }
    if (c == '\n' || (c == ' ' && i == start)) {
      start = i + 1;
      continue;
    }
    if (c == ' ' || c == '-')
      split = i;
    columns += cells;
  }
  if (title.size > start && !out->failed) {
    title_line(out, datamunge_text_n(title.data + start, title.size - start), y, font);
    ++lines;
  }
  return lines;
}

/** @brief Canvas geometry and selected color endpoints. */
typedef struct Canvas {
  double left, top, side, width, height, bottom;
  double cell_size, font_size;
  int    low[3], high[3];
} Canvas;

/** @brief Count-derived color scale and optional normalization support. */
typedef struct Scale {
  uint64_t     max_count;
  long double  total;
  long double* columns;
} Scale;

/** @brief Prepare only the denominator required by the selected normalization. */
static Scale
compute_scale(datamunge_nn_ConfusionMatrixView matrix, int normalization, long double* columns) {
  Scale scale = {.max_count = 1, .columns = columns};
  if (normalization == DATAMUNGE_NN_CONFUSION_TRUE)
    return scale;
  if (normalization == DATAMUNGE_NN_CONFUSION_PREDICTED) {
    for (size_t c = 0; c < matrix.classes; ++c)
      columns[c] = 0.0L;
  }
  for (size_t r = 0; r < matrix.classes; ++r) {
    const uint64_t* row = matrix.row(matrix.context, r);
    for (size_t c = 0; c < matrix.classes; ++c) {
      if (normalization == DATAMUNGE_NN_CONFUSION_NONE) {
        if (row[c] > scale.max_count)
          scale.max_count = row[c];
      } else if (normalization == DATAMUNGE_NN_CONFUSION_PREDICTED) {
        scale.columns[c] += row[c];
      } else {
        scale.total += row[c];
      }
    }
  }
  return scale;
}

/** @brief Resolve the row-shared part of the denominator in the source summation order. */
static long double
row_denominator(const uint64_t* row, size_t count, int normalization, long double total) {
  if (normalization == DATAMUNGE_NN_CONFUSION_ALL)
    return total;
  if (normalization != DATAMUNGE_NN_CONFUSION_TRUE)
    return 1.0L;
  long double sum = 0.0L;
  for (size_t c = 0; c < count; ++c)
    sum += row[c];
  return sum;
}

/** @brief Annotation widths and formatted font sizes shared by all cells. */
typedef struct Annotations {
  double sizes[24];
  char   font[24][24];
} Annotations;

/** @brief Top and lazily formatted annotation positions for a single row. */
typedef struct RowGeometry {
  double y;
  char   top[24], annotation_y[24][24];
} RowGeometry;

/** @brief Format column positions once and reuse them for every row. */
static void cell_fields(Label* labels, size_t n, const Canvas* canvas, char size[24]) {
  datamunge_text_format_g6(size, canvas->cell_size);
  for (size_t i = 0; i < n; ++i) {
    Label*       label = &labels[i];
    const double x     = canvas->left + i * canvas->cell_size;
    datamunge_text_format_g6(label->x, x);
    datamunge_text_format_g6(label->center_x, x + canvas->cell_size / 2);
  }
}

/** @brief Emit a color-coded cell, exact-count tooltip, and optional annotation. */
static void render_cell(
    datamunge_text_buffer*       out,
    const Canvas*                canvas,
    const datamunge_text_buffer* label_text,
    const Label*                 row,
    const Label*                 col,
    RowGeometry*                 geometry,
    Annotations*                 annotations,
    const char*                  size,
    uint64_t                     count,
    long double                  value,
    long double                  maximum,
    bool                         normalized,
    bool                         show) {
  const double fraction = (double)(value / maximum);
  int          color[3];
  for (size_t k = 0; k < 3; ++k)
    color[k] = (int)lround(canvas->low[k] + fraction * (canvas->high[k] - canvas->low[k]));

  char        count_buffer[24], value_text[24], colors[3][24];
  const char* count_text    = decimal(count, count_buffer);
  const int   count_length  = (int)(count_buffer + 23 - count_text);
  const char* printed_value = value_text;
  if (!normalized && count < 1000000)
    printed_value = count_text;
  else if (value == 0.0L)
    printed_value = "0";
  else if (value == 1.0L)
    printed_value = "1";
  else
    datamunge_text_snprintf(value_text, sizeof value_text, "%Lg", value);
  APPEND_PARTS(
      out,
      "<g data-true=\"",
      row->index,
      "\" data-predicted=\"",
      col->index,
      "\" data-count=\"",
      count_text,
      "\" data-value=\"",
      printed_value,
      "\"><title>");
  append_label(out, label_text, *row);
  append(out, " \xe2\x86\x92 ");
  append_label(out, label_text, *col);
  APPEND_PARTS(
      out,
      ": ",
      count_text,
      "</title>\n<rect x=\"",
      col->x,
      "\" y=\"",
      geometry->top,
      "\" width=\"",
      size,
      "\" height=\"",
      size,
      "\" fill=\"rgb(",
      decimal((uint64_t)color[0], colors[0]),
      ",",
      decimal((uint64_t)color[1], colors[1]),
      ",",
      decimal((uint64_t)color[2], colors[2]),
      ")\" stroke=\"white\"/>\n");
  if (show && !out->failed) {
    char      percentage[24];
    const int length =
        normalized ? datamunge_text_snprintf(percentage, sizeof percentage, "%.1Lf%%", 100 * value)
                   : count_length;
    if (length < 1 || length >= 24) {
      out->failed = 1;
      return;
    }
    if (!annotations->font[length][0]) {
      const double font = fmin(canvas->font_size, (canvas->cell_size - 8) / (length * .65));
      annotations->sizes[length] = font;
      datamunge_text_format_g6(annotations->font[length], font);
    }
    if (!geometry->annotation_y[length][0])
      datamunge_text_format_g6(
          geometry->annotation_y[length],
          geometry->y + canvas->cell_size / 2 + annotations->sizes[length] * .3);
    const char* fill =
        color[0] * .299 + color[1] * .587 + color[2] * .114 < 145 ? "white" : "#172033";
    APPEND_PARTS(
        out,
        "<text x=\"",
        col->center_x,
        "\" y=\"",
        geometry->annotation_y[length],
        "\" font-size=\"",
        annotations->font[length],
        "\" text-anchor=\"middle\" fill=\"",
        fill,
        "\">",
        normalized ? percentage : count_text,
        "</text>\n");
  }
  append(out, "</g>\n");
}

/** @brief Emit the header, axis names, rows and legend using the prepared geometry. */
static void render(
    datamunge_text_buffer*                         out,
    datamunge_nn_ConfusionMatrixView               matrix,
    const datamunge_nn_ConfusionMatrixPlotOptions* options,
    const Canvas*                                  cv,
    const char*                                    normalization,
    const Scale*                                   scale,
    const datamunge_text_buffer*                   title,
    const datamunge_text_buffer*                   label_text,
    Label*                                         labels) {
  char width[24], height[24], font[24], axes[4][24];
  datamunge_text_format_g6(width, cv->width);
  datamunge_text_format_g6(height, cv->height);
  APPEND_PARTS(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"",
      width,
      "\" height=\"",
      height,
      "\" viewBox=\"0 0 ",
      width,
      " ",
      height,
      "\" role=\"img\" aria-labelledby=\"cm-title cm-description\">\n<title id=\"cm-title\">");
  escaped(out, options->title);
  APPEND_PARTS(
      out,
      "</title><desc id=\"cm-description\">True classes are rows from top to bottom; predicted "
      "classes are columns from left to right. ",
      normalization,
      "; zero support produces zero. Cell tooltips retain exact counts.</desc>\n"
      "<rect width=\"100%\" height=\"100%\" fill=\"white\"/><g id=\"cm-content\" "
      "font-family=\"monospace\" fill=\"#172033\" font-size=\"",
      datamunge_text_format_g6(font, cv->font_size),
      "\">\n");
  datamunge_text_append(out, datamunge_text_n(title->data, title->size));
  APPEND_PARTS(
      out,
      "<text x=\"",
      datamunge_text_format_g6(axes[0], cv->left + cv->side / 2),
      "\" y=\"",
      datamunge_text_format_g6(axes[1], cv->top - 14),
      "\" text-anchor=\"middle\">Predicted class</text>\n<text transform=\"translate(",
      datamunge_text_format_g6(axes[2], fmax(14.0, cv->font_size)),
      " ",
      datamunge_text_format_g6(axes[3], cv->top + cv->side / 2),
      ") rotate(-90)\" text-anchor=\"middle\">True class</text>\n");

  char left_label[24], bottom_label[24];
  datamunge_text_format_g6(left_label, cv->left - 8);
  datamunge_text_format_g6(bottom_label, cv->top + cv->side + 12);
  char cell_size[24];
  cell_fields(labels, matrix.classes, cv, cell_size);
  Annotations       annotations = {0};
  const bool        normalized  = options->normalization != DATAMUNGE_NN_CONFUSION_NONE;
  const long double maximum     = normalized ? 1.0L : (long double)scale->max_count;
  for (size_t r = 0; r < matrix.classes && !out->failed; ++r) {
    const double cy = cv->top + (r + .5) * cv->cell_size;
    const double cx = cv->left + (r + .5) * cv->cell_size;
    char         x[24], y[24];
    APPEND_PARTS(
        out,
        "<text x=\"",
        left_label,
        "\" y=\"",
        datamunge_text_format_g6(y, cy + cv->font_size * .3),
        "\" text-anchor=\"end\">");
    append_label(out, label_text, labels[r]);
    APPEND_PARTS(
        out,
        "</text>\n<text transform=\"translate(",
        datamunge_text_format_g6(x, cx),
        " ",
        bottom_label,
        ") rotate(-60)\" text-anchor=\"end\">");
    append_label(out, label_text, labels[r]);
    append(out, "</text>\n");
    RowGeometry geometry = {.y = cv->top + r * cv->cell_size};
    datamunge_text_format_g6(geometry.top, geometry.y);
    const uint64_t*   row = matrix.row(matrix.context, r);
    const long double shared =
        row_denominator(row, matrix.classes, options->normalization, scale->total);
    for (size_t c = 0; c < matrix.classes && !out->failed; ++c) {
      const long double denom = scale->columns ? scale->columns[c] : shared;
      const long double value = denom ? row[c] / denom : 0.0L;
      render_cell(
          out,
          cv,
          label_text,
          &labels[r],
          &labels[c],
          &geometry,
          &annotations,
          cell_size,
          row[c],
          value,
          maximum,
          normalized,
          options->show_values);
    }
  }
  const double y = cv->top + cv->side + cv->bottom;
  char         left[24], top[24], side[24], end[24], text_y[24], count[24];
  datamunge_text_format_g6(left, cv->left);
  datamunge_text_format_g6(text_y, y + 25);
  append(out, "<defs><linearGradient id=\"cm-scale\"><stop stop-color=\"");
  datamunge_text_append(out, options->low_color);
  append(out, "\"/><stop offset=\"1\" stop-color=\"");
  datamunge_text_append(out, options->high_color);
  APPEND_PARTS(
      out,
      "\"/></linearGradient></defs>\n<rect x=\"",
      left,
      "\" y=\"",
      datamunge_text_format_g6(top, y),
      "\" width=\"",
      datamunge_text_format_g6(side, cv->side),
      "\" height=\"10\" fill=\"url(#cm-scale)\"/>\n<text x=\"",
      left,
      "\" y=\"",
      text_y,
      "\">0</text><text x=\"",
      datamunge_text_format_g6(end, cv->left + cv->side),
      "\" y=\"",
      text_y,
      "\" text-anchor=\"end\">",
      normalized ? "100%" : decimal(scale->max_count, count));
  append(out, "</text>\n</g></svg>\n");
}

datamunge_status datamunge_nn_ConfusionMatrix_to_svg(
    datamunge_nn_ConfusionMatrixView               matrix,
    const datamunge_nn_ConfusionMatrixPlotOptions* options,
    char**                                         out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix SVG: missing output");
  *out                                                   = NULL;
  const datamunge_nn_ConfusionMatrixPlotOptions defaults = datamunge_nn_confusion_plot_defaults();
  if (!options)
    options = &defaults;
  const size_t n = matrix.classes;
  if ((n && !matrix.row) || (options->title.size && !options->title.data) ||
      !(options->cell_size >= 24 && options->cell_size <= 160) ||
      !(options->font_size >= 6 && options->font_size <= 24) ||
      (options->label_count && (options->label_count != n || !options->labels)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix SVG: invalid size or class labels");
  if (options->title.size > SIZE_MAX / 2 || (n && n > SIZE_MAX / n / 64))
    return datamunge_error(DATAMUNGE_OVERFLOW, "ConfusionMatrix SVG: document extent overflow");
  Canvas canvas = {.cell_size = options->cell_size, .font_size = options->font_size};
  if (!rgb(options->low_color, canvas.low) || !rgb(options->high_color, canvas.high))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix SVG: colors must be #RRGGBB");
  const char* const normalizations[] = {
      "counts", "true-row proportions", "predicted-column proportions", "total proportions"};
  if (options->normalization < 0 || options->normalization > DATAMUNGE_NN_CONFUSION_ALL)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix SVG: unknown normalization");
  for (size_t i = 0; i < options->label_count; ++i) {
    if (options->labels[i].size && !options->labels[i].data)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix SVG: invalid size or class labels");
    if (options->labels[i].size > SIZE_MAX / 2)
      return datamunge_error(DATAMUNGE_OVERFLOW, "ConfusionMatrix SVG: label extent overflow");
  }

  Label  local_labels[64];
  Label* labels = n <= 64 ? local_labels : datamunge_alloc(n * sizeof *labels);
  if (!labels)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ConfusionMatrix SVG: label allocation");
  long double  local_columns[64];
  long double* columns = NULL;
  if (options->normalization == DATAMUNGE_NN_CONFUSION_PREDICTED) {
    columns = n <= 64 ? local_columns : datamunge_alloc(n * sizeof *columns);
    if (!columns) {
      if (labels != local_labels)
        datamunge_free(labels);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "ConfusionMatrix SVG: column allocation");
    }
  }

  datamunge_text_buffer label_text = {0}, title = {0}, svg = {0};
  const size_t          longest     = write_labels(options, n, labels, &label_text);
  const double          label_width = (double)longest * canvas.font_size * .65;
  canvas.side                       = (double)n * canvas.cell_size;
  const double axis_padding      = fmax(0.0, (15.0 * canvas.font_size * .65 - canvas.side) / 2.0);
  canvas.left                    = fmax(label_width + 42.0, axis_padding + 18.0);
  canvas.width                   = fmax(180.0, canvas.left + canvas.side + axis_padding + 18.0);
  const double title_font        = canvas.width < 280.0 ? 12.0 : 16.0;
  const double title_line_height = title_font + 6.0;
  const double title_wrap        = fmax(4.0, (canvas.width - 28) / (title_font * .65));
  const size_t limit             = title_wrap >= (double)SIZE_MAX ? SIZE_MAX : (size_t)title_wrap;
  const size_t lines = wrap_title(options->title, limit, title_font, title_line_height, &title);
  canvas.top         = title_line_height * (double)lines + 48 +
               fmax(0.0, (10.0 * canvas.font_size * .65 - canvas.side) / 2.0);
  canvas.bottom = label_width * .87 + 36;
  canvas.height = canvas.top + canvas.side + canvas.bottom + 48;
  if (label_text.failed || title.failed) {
    svg.failed = 1;
  } else {
    const Scale scale = compute_scale(matrix, options->normalization, columns);
    render(
        &svg,
        matrix,
        options,
        &canvas,
        normalizations[options->normalization],
        &scale,
        &title,
        &label_text,
        labels);
  }
  datamunge_text_buffer_free(&label_text);
  datamunge_text_buffer_free(&title);
  if (labels != local_labels)
    datamunge_free(labels);
  if (columns != local_columns)
    datamunge_free(columns);
  return datamunge_text_take(&svg, out);
}

datamunge_status datamunge_nn_ConfusionMatrix_save_svg(
    datamunge_nn_ConfusionMatrixView               matrix,
    const datamunge_nn_ConfusionMatrixPlotOptions* options,
    const datamunge_nn_PathChar*                   path) {
  char* svg;
  DATAMUNGE_TRY(datamunge_nn_ConfusionMatrix_to_svg(matrix, options, &svg));
  const datamunge_nn_BinaryWriteStatus status =
      datamunge_nn_binary_write_status(path, (const uint8_t*)svg, strlen(svg));
  datamunge_free(svg);
  if (status == DATAMUNGE_NN_BINARY_WRITTEN)
    return DATAMUNGE_OK;
  if (status == DATAMUNGE_NN_BINARY_WRITE_INVALID)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix::save_svg: missing path");
  if (status == DATAMUNGE_NN_BINARY_WRITE_CLOSE)
    return datamunge_error(DATAMUNGE_IO_ERROR, "ConfusionMatrix::save_svg: cannot finish");
  return datamunge_error(DATAMUNGE_IO_ERROR, "ConfusionMatrix::save_svg: cannot write");
}
