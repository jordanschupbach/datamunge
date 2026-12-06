/** @file midi_test.c
 *  @brief Checks MIDI track encoding, validation and file errors.
 */
#include "check.h"

#include <datamunge/midi.h>

static void check_file(const char* path, const unsigned char* expected, size_t size) {
  FILE* file = fopen(path, "rb");
  CHECK(file != NULL);
  if (!file) return;

  unsigned char bytes[64];
  const size_t actual = fread(bytes, 1, sizeof(bytes), file);
  CHECK(actual == size);
  if (actual == size) CHECK(memcmp(bytes, expected, size) == 0);
  CHECK(fclose(file) == 0);
}

int main(void) {
  const char* name = "datamunge-midi-test.mid";
  const datamunge_text path = datamunge_text_of(name);
  const unsigned char empty[] = {
      'M', 'T', 'h', 'd', 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0,
      'M', 'T', 'r', 'k', 0, 0, 0, 14,
      0, 0xff, 0x51, 3, 0x07, 0xa1, 0x20, 0, 0xc0, 0, 0, 0xff, 0x2f, 0};
  const unsigned char expected[] = {
      'M', 'T', 'h', 'd', 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0,
      'M', 'T', 'r', 'k', 0, 0, 0, 39,
      0, 0xff, 0x51, 3, 0x07, 0xa1, 0x20, 0, 0xc0, 0,
      0x81, 0, 0x90, 60, 90, 0x7f, 0x80, 60, 0,
      0x81, 0x80, 0, 0x90, 127, 90, 0xff, 0xff, 0xff, 0x7f, 0x80, 127, 0,
      0xff, 0xff, 0xff, 0x7f, 0xff, 0x2f, 0};
  const datamunge_MidiEvent events[] = {
      {-1, 1}, {-1, 127}, {60, 127}, {-1, 0x4000}, {127, 0x0fffffff}, {-1, 0x0fffffff}};

  size_t notes = 123;
  CHECK_OK(datamunge_write_midi(path, NULL, 0, &notes));
  CHECK(notes == 0);
  check_file(name, empty, sizeof(empty));
  CHECK_OK(datamunge_write_midi(path, events, sizeof(events) / sizeof(*events), &notes));
  CHECK(notes == 2);
  check_file(name, expected, sizeof(expected));

  const datamunge_MidiEvent excessive_rest[] = {{-1, 0x0fffffff}, {-1, 1}};
  CHECK_STATUS(datamunge_write_midi(path, excessive_rest, 2, &notes), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MIDI rest exceeds maximum delta");
  const datamunge_MidiEvent invalid[] = {{-2, 1}, {128, 1}, {1, 0}, {1, 0x10000000}};
  for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
    CHECK_STATUS(datamunge_write_midi(path, &invalid[i], 1, &notes), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "invalid MIDI pitch or duration");
  }
  CHECK_STATUS(datamunge_write_midi(path, NULL, 1, &notes), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_write_midi(path, NULL, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_write_midi(datamunge_text_of("."), NULL, 0, &notes), DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "could not write MIDI file");
#ifdef __linux__
  FILE* full = fopen("/dev/full", "rb");
  if (full) {
    fclose(full);
    CHECK_STATUS(datamunge_write_midi(datamunge_text_of("/dev/full"), NULL, 0, &notes),
                 DATAMUNGE_IO_ERROR);
    CHECK_STR(datamunge_last_error(), "could not write MIDI file");
  }
#endif
  CHECK(notes == 2);
  check_file(name, expected, sizeof(expected));
  CHECK(remove(name) == 0);
  return check_finish();
}
