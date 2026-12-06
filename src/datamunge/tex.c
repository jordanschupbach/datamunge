/** @file tex.c
 *  @brief Composition of raw TeX fragments and escaping for amsmath text.
 */
#include <datamunge/tex.h>

size_t datamunge_tex_find(datamunge_text fragment, datamunge_text needle, size_t pos) {
  if (pos > fragment.size || needle.size > fragment.size - pos) return SIZE_MAX;
  if (needle.size == 0) return pos;

  const size_t last = fragment.size - needle.size;
  while (pos <= last) {
    const char* candidate = memchr(fragment.data + pos, (unsigned char)needle.data[0], last - pos + 1);
    if (!candidate) break;
    pos = (size_t)(candidate - fragment.data);
    if (memcmp(candidate, needle.data, needle.size) == 0) return pos;
    ++pos;
  }
  return SIZE_MAX;
}

int datamunge_tex_equal(datamunge_text left, datamunge_text right) {
  return left.size == right.size && (left.size == 0 || memcmp(left.data, right.data, left.size) == 0);
}

/** @brief Transfers a terminated fragment and reports its byte length on success. */
static datamunge_status take(datamunge_text_buffer* buffer, char** out, size_t* size) {
  const size_t length = buffer->size;
  DATAMUNGE_TRY(datamunge_text_take(buffer, out));
  if (size) *size = length;
  return DATAMUNGE_OK;
}

/** @brief Appends borrowed views in their given order and transfers the composed fragment. */
static datamunge_status join(const datamunge_text* parts, size_t count, char** out, size_t* size) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing TeX output pointer");
  datamunge_text_buffer buffer = {0};
  for (size_t i = 0; i < count; ++i) datamunge_text_append(&buffer, parts[i]);
  return take(&buffer, out, size);
}

datamunge_status datamunge_tex_underset(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("\\underset{"), label, datamunge_text_of("}{"),
      fragment, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_overset(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("\\overset{"), label, datamunge_text_of("}{"),
      fragment, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_underbrace(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("\\underbrace{"), fragment, datamunge_text_of("}_{"),
      label, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_overbrace(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("\\overbrace{"), fragment, datamunge_text_of("}^{"),
      label, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_subscript(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("{"), fragment, datamunge_text_of("}_{"), label, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_superscript(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("{"), fragment, datamunge_text_of("}^{"), label, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_frac(
    datamunge_text fragment, datamunge_text denominator,
    char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("\\frac{"), fragment, datamunge_text_of("}{"),
      denominator, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_sqrt(
    datamunge_text fragment, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("\\sqrt{"), fragment, datamunge_text_of("}")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_delimit(
    datamunge_text fragment, datamunge_text left, datamunge_text right,
    char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("\\left"), left, datamunge_text_of(" "),
      fragment, datamunge_text_of(" \\right"), right};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_display(
    datamunge_text fragment, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("$$\n"), fragment, datamunge_text_of("\n$$")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_inline_math(
    datamunge_text fragment, char** out, size_t* size) {
  const datamunge_text parts[] = {
      datamunge_text_of("$"), fragment, datamunge_text_of("$")};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_concat(
    datamunge_text left, datamunge_text right, char** out, size_t* size) {
  const datamunge_text parts[] = {left, right};
  return join(parts, sizeof(parts) / sizeof(*parts), out, size);
}

datamunge_status datamunge_tex_text(datamunge_text literal, char** out, size_t* size) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing TeX output pointer");
  datamunge_text_buffer buffer = {0};
  datamunge_text_append(&buffer, datamunge_text_of("\\text{"));
  size_t start = 0;
  for (size_t i = 0; i < literal.size && !buffer.failed; ++i) {
    const char byte = literal.data[i];
    const char escaped[] = {'\\', byte};
    datamunge_text replacement;
    switch (byte) {
      case '\\':
        replacement = datamunge_text_of("\\textbackslash{}");
        break;
      case '{':
      case '}':
      case '$':
      case '&':
      case '#':
      case '%':
      case '_':
        replacement = datamunge_text_n(escaped, sizeof(escaped));
        break;
      case '^':
        replacement = datamunge_text_of("\\textasciicircum{}");
        break;
      case '~':
        replacement = datamunge_text_of("\\textasciitilde{}");
        break;
      case '\r':
      case '\n':
      case '\t':
        replacement = datamunge_text_of(" ");
        break;
      default:
        continue;
    }
    datamunge_text_append(&buffer, datamunge_text_n(literal.data + start, i - start));
    datamunge_text_append(&buffer, replacement);
    start = i + 1;
  }
  if (start < literal.size)
    datamunge_text_append(&buffer, datamunge_text_n(literal.data + start, literal.size - start));
  datamunge_text_append(&buffer, datamunge_text_of("}"));
  return take(&buffer, out, size);
}
