/** @file status.c
 *  @brief Status names and the thread-local last-error message. */
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>

#include "platform/thread.h"

enum { MESSAGE_CAPACITY = 4096 };

static DATAMUNGE_THREAD_LOCAL char last_message[MESSAGE_CAPACITY];

const char* datamunge_status_name(datamunge_status status) {
  switch (status) {
    case DATAMUNGE_OK: return "ok";
    case DATAMUNGE_INVALID_ARGUMENT: return "invalid_argument";
    case DATAMUNGE_LENGTH_ERROR: return "length_error";
    case DATAMUNGE_OUT_OF_RANGE: return "out_of_range";
    case DATAMUNGE_OVERFLOW: return "overflow";
    case DATAMUNGE_RUNTIME_ERROR: return "runtime_error";
    case DATAMUNGE_LOGIC_ERROR: return "logic_error";
    case DATAMUNGE_NO_MEMORY: return "no_memory";
    case DATAMUNGE_IO_ERROR: return "io_error";
    case DATAMUNGE_UNSUPPORTED: return "unsupported";
    case DATAMUNGE_DOMAIN_ERROR: return "domain_error";
    case DATAMUNGE_UNDERFLOW_ERROR: return "underflow_error";
  }
  return "unknown";
}

const char* datamunge_last_error(void) { return last_message; }

void datamunge_clear_error(void) { last_message[0] = '\0'; }

datamunge_status datamunge_verror(datamunge_status status, const char* format, va_list args) {
  if (status == DATAMUNGE_OK) return status;
  if (!format) format = "";
  /* numbers as in the C locale, whatever LC_NUMERIC says */
  if (datamunge_text_vsnprintf(last_message, sizeof last_message, format, args) < 0) last_message[0] = '\0';
  return status;
}

datamunge_status datamunge_error(datamunge_status status, const char* format, ...) {
  va_list args;
  va_start(args, format);
  datamunge_verror(status, format, args);
  va_end(args);
  return status;
}
