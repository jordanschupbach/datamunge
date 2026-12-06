/** @file midi.c
 *  @brief Encodes and writes a format-0 Standard MIDI track.
 */
#include <datamunge/midi.h>

#include "base/platform/file.h"

/** @brief Appends a MIDI variable-length delta and returns the next byte. */
static unsigned char* append_delta(unsigned char* out, uint32_t ticks) {
  unsigned char bytes[4];
  size_t first = sizeof(bytes) - 1;
  bytes[first] = (unsigned char)(ticks & 127);
  while ((ticks >>= 7) != 0)
    bytes[--first] = (unsigned char)((ticks & 127) | 128);
  const size_t count = sizeof(bytes) - first;
  memcpy(out, bytes + first, count);
  return out + count;
}

/** @brief Counts the bytes of a track chunk or writes them when a stream is supplied. */
static datamunge_status append_bytes(FILE* file, const unsigned char* bytes, size_t count,
                                     uint32_t* length) {
  if (count > UINT32_MAX - *length)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MIDI track is too large");
  *length += (uint32_t)count;
  if (file && fwrite(bytes, 1, count, file) != count)
    return datamunge_error(DATAMUNGE_IO_ERROR, "could not write MIDI file");
  return DATAMUNGE_OK;
}

/** @brief Validates and measures a track, optionally emitting its bytes to a stream. */
static datamunge_status encode_track(FILE* file, const datamunge_MidiEvent* events,
                                     size_t count, uint32_t* length, size_t* notes) {
  /* Set the tempo and acoustic grand piano program at time zero. */
  const unsigned char initial[] = {0, 0xff, 0x51, 3, 0x07, 0xa1, 0x20, 0, 0xc0, 0};
  const uint32_t max_delta = 0x0fffffff;
  uint32_t silence = 0;
  *length = 0;
  *notes = 0;
  DATAMUNGE_TRY(append_bytes(file, initial, sizeof(initial), length));
  for (size_t i = 0; i < count; ++i) {
    const int pitch = events[i].pitch;
    const uint32_t ticks = events[i].ticks;
    if (pitch < -1 || pitch > 127 || ticks == 0 || ticks > max_delta)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid MIDI pitch or duration");
    if (pitch == -1) {
      if (ticks > max_delta - silence)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MIDI rest exceeds maximum delta");
      silence += ticks;
      continue;
    }

    unsigned char bytes[14];
    unsigned char* next = append_delta(bytes, silence);
    *next++ = 0x90;
    *next++ = (unsigned char)pitch;
    *next++ = 90;
    next = append_delta(next, ticks);
    *next++ = 0x80;
    *next++ = (unsigned char)pitch;
    *next++ = 0;
    DATAMUNGE_TRY(append_bytes(file, bytes, (size_t)(next - bytes), length));
    silence = 0;
    ++*notes;
  }

  unsigned char ending[7];
  unsigned char* next = append_delta(ending, silence);
  *next++ = 0xff;
  *next++ = 0x2f;
  *next++ = 0;
  return append_bytes(file, ending, (size_t)(next - ending), length);
}

datamunge_status datamunge_write_midi(datamunge_text path, const datamunge_MidiEvent* events,
                                      size_t count, size_t* notes) {
  if (!notes || (!events && count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid MIDI event array or result pointer");

  uint32_t length;
  size_t written;
  DATAMUNGE_TRY(encode_track(NULL, events, count, &length, &written));

  FILE* file;
  const datamunge_status opened = datamunge_file_open_write(path, &file);
  if (opened != DATAMUNGE_OK)
    return datamunge_error(opened == DATAMUNGE_NO_MEMORY ? opened : DATAMUNGE_IO_ERROR,
                           "could not write MIDI file");

  const unsigned char header[] = {
      'M', 'T', 'h', 'd', 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0, 'M', 'T', 'r', 'k',
      (unsigned char)(length >> 24), (unsigned char)(length >> 16),
      (unsigned char)(length >> 8), (unsigned char)length};
  datamunge_status status;
  if (fwrite(header, 1, sizeof(header), file) == sizeof(header))
    status = encode_track(file, events, count, &length, &written);
  else
    status = datamunge_error(DATAMUNGE_IO_ERROR, "could not write MIDI file");

  if (fclose(file) != 0 && status == DATAMUNGE_OK)
    status = datamunge_error(DATAMUNGE_IO_ERROR, "could not write MIDI file");
  if (status == DATAMUNGE_OK) *notes = written;
  return status;
}
