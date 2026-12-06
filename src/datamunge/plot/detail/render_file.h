/** @file render_file.h
 *  @brief Private file writer for serialized results outside the native plot formats.
 */
#ifndef DATAMUNGE_PLOT_RENDER_FILE_H
#define DATAMUNGE_PLOT_RENDER_FILE_H

#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief Writes borrowed bytes in binary mode, with diagnostics attributed to caller.
 *  The caller name must be a NUL-terminated method name. Returns DATAMUNGE_IO_ERROR
 *  when opening, writing or closing fails.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_write_file(datamunge_text path, datamunge_text bytes,
    const char* caller);

DATAMUNGE_C_END
#endif
