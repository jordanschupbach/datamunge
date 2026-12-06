/** @file tex.h
 *  @brief Byte-preserving composition and literal-text escaping for TeX fragments.
 *
 *  Inputs are borrowed datamunge_text views and may contain embedded NUL bytes.
 *  A null data pointer represents an empty view when its length is zero.
 *  The functions produce independent fragments without interpreting the input.
 *  Annotations and text commands require amsmath. The C++ value type is in
 *  datamunge/tex.hpp.
 *
 *  @par Example
 *  @code
 *  char* fraction;
 *  size_t size;
 *  datamunge_status result =
 *      datamunge_tex_frac(datamunge_text_of("x"), datamunge_text_of("2"), &fraction, &size);
 *  // On success, fraction is "\\frac{x}{2}"; release it with datamunge_free().
 *  @endcode
 *  @par References
 *  - American Mathematical Society, User's Guide for the amsmath Package:
 *    https://www.latex-project.org/help/documentation/amsldoc.pdf
 */
#ifndef DATAMUNGE_TEX_H
#define DATAMUNGE_TEX_H

#include <datamunge/base/text.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Finds a raw byte substring within a fragment.
 *  @param fragment Fragment to search.
 *  @param needle Bytes to find. An empty needle matches at @p pos if it is in range.
 *  @param pos Starting byte offset.
 *  @return The first matching byte offset, or SIZE_MAX if absent.
 */
DATAMUNGE_C_API size_t datamunge_tex_find(datamunge_text fragment, datamunge_text needle, size_t pos);

/** @brief Compares two raw fragments for byte equality.
 *  @param left First fragment.
 *  @param right Second fragment.
 *  @return Nonzero if the bytes are equal, zero otherwise.
 */
DATAMUNGE_C_API int datamunge_tex_equal(datamunge_text left, datamunge_text right);

/** @brief Places a raw math label below the fragment.
 *  @param fragment Raw TeX fragment.
 *  @param label Raw label placed below the fragment.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_underset(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size);

/** @brief Places a raw math label above the fragment.
 *  @param fragment Raw TeX fragment.
 *  @param label Raw label placed above the fragment.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_overset(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size);

/** @brief Places a labeled brace below the fragment.
 *  @param fragment Raw TeX fragment.
 *  @param label Raw label placed below the brace.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_underbrace(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size);

/** @brief Places a labeled brace above the fragment.
 *  @param fragment Raw TeX fragment.
 *  @param label Raw label placed above the brace.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_overbrace(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size);

/** @brief Attaches a subscript to the grouped fragment.
 *  @param fragment Raw TeX fragment.
 *  @param label Raw subscript.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_subscript(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size);

/** @brief Attaches a superscript to the grouped fragment.
 *  @param fragment Raw TeX fragment.
 *  @param label Raw superscript.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_superscript(
    datamunge_text fragment, datamunge_text label, char** out, size_t* size);

/** @brief Groups a numerator and denominator into a fraction.
 *  @param fragment Raw numerator.
 *  @param denominator Raw denominator.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_frac(
    datamunge_text fragment, datamunge_text denominator,
    char** out, size_t* size);

/** @brief Encloses the fragment in a square root.
 *  @param fragment Raw radicand.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_sqrt(
    datamunge_text fragment, char** out, size_t* size);

/** @brief Encloses a fragment in automatically sized TeX delimiters.
 *  Delimiters are inserted verbatim. A space separates each delimiter from the fragment.
 *  @param fragment Raw TeX fragment.
 *  @param left Raw left delimiter, for example "(" or ".".
 *  @param right Raw right delimiter, for example ")" or ".".
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_delimit(
    datamunge_text fragment, datamunge_text left, datamunge_text right,
    char** out, size_t* size);

/** @brief Wraps a fragment in double-dollar delimiters on separate lines.
 *  Apply once at the document boundary. Existing delimiters are preserved.
 *  @param fragment Raw TeX fragment.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_display(
    datamunge_text fragment, char** out, size_t* size);

/** @brief Wraps a fragment in single-dollar delimiters.
 *  Apply once at the document boundary. Existing delimiters are preserved.
 *  @param fragment Raw TeX fragment.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_inline_math(
    datamunge_text fragment, char** out, size_t* size);

/** @brief Concatenates raw fragments without grouping or whitespace.
 *  @param left First raw TeX fragment.
 *  @param right Second raw TeX fragment.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_concat(
    datamunge_text left, datamunge_text right, char** out, size_t* size);

/** @brief Escapes literal prose for use inside an amsmath text command.
 *  Escapes backslash, braces, dollar, ampersand, hash, percent, underscore, caret
 *  and tilde. CR, LF and tab each become one space. Other bytes are preserved.
 *  @param literal Literal prose, including any embedded NUL bytes.
 *  @param out Receives a NUL-terminated fragment. Release it with datamunge_free().
 *  @param size Receives the length in bytes on success, or NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output pointer,
 *          or DATAMUNGE_NO_MEMORY if the fragment cannot be allocated.
 */
DATAMUNGE_C_API datamunge_status datamunge_tex_text(
    datamunge_text literal, char** out, size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_TEX_H */
