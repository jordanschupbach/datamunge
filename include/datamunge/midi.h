/** @file midi.h
 *  @brief Writes sequential notes and rests to a Standard MIDI File.
 */
#ifndef DATAMUNGE_MIDI_H
#define DATAMUNGE_MIDI_H

#include <datamunge/base/text.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A note or rest occupying one interval in a monophonic sequence.
 *  @see datamunge_write_midi()
 */
typedef struct datamunge_MidiEvent {
  int pitch;      /**< MIDI pitch from 0 to 127, or -1 for a rest. */
  uint32_t ticks; /**< Positive duration in ticks at 480 ticks per quarter note. */
} datamunge_MidiEvent;

/** @brief Writes one format-0 Standard MIDI track.
 *
 *  Uses channel 1, program 0, velocity 90, 480 ticks per quarter and 120 BPM.
 *  Leading, intervening and trailing silence are preserved. An empty sequence
 *  writes a valid track with an immediate end. The track is validated before
 *  the destination is opened.
 *  @param path Borrowed UTF-8 pathname. Existing contents are overwritten.
 *  @param events Borrowed events in playback order, or NULL if @p count is zero.
 *  @param count Number of events.
 *  @param notes Receives the number of note-on events on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid arguments or
 *          deltas above 0x0fffffff, DATAMUNGE_LENGTH_ERROR if the track exceeds
 *          the 32-bit chunk length, DATAMUNGE_IO_ERROR on open, write or close
 *          failure, or DATAMUNGE_NO_MEMORY if path conversion cannot allocate.
 *  @par Example
 *  @code
 *  const datamunge_MidiEvent events[] = {{60, 480}, {-1, 240}, {64, 480}};
 *  size_t notes;
 *  datamunge_status result =
 *      datamunge_write_midi(datamunge_text_of("phrase.mid"), events, 3, &notes);
 *  @endcode
 *  @par References
 *  - MIDI Association, Standard MIDI Files, https://midi.org/standard-midi-files
 *  @see datamunge_MidiEvent
 *  @see C++: midi.hpp
 */
DATAMUNGE_C_API datamunge_status datamunge_write_midi(
    datamunge_text path, const datamunge_MidiEvent* events, size_t count, size_t* notes);

DATAMUNGE_C_END

#endif
