/// @file
/// @brief Write monophonic notes and rests to a Standard MIDI File.

#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/midi.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <vector>

namespace datamunge {

/// @brief A timed monophonic note or rest for write_midi().
///
/// Events occupy consecutive time intervals.
/// @par Example
/// @code
/// const dm::MidiEvent middle_c{60, 480};
/// @endcode
/// @par References
/// - MIDI Association, Standard MIDI Files, https://midi.org/standard-midi-files
/// @see write_midi()
struct MidiEvent {
  int pitch; ///< MIDI pitch in [0, 127], or -1 for a rest.
  std::uint32_t ticks; ///< Positive duration in ticks at 480 ticks per quarter note.
};

/// @brief Write sequential notes and rests as one format-0 Standard MIDI track.
///
/// Uses channel 1, program 0, velocity 90, 480 ticks per quarter and 120 BPM.
/// Preserves leading, intervening and trailing silence. An empty sequence
/// writes a valid track with an immediate end. Opens the file after validation.
/// @param path Destination file. Existing contents are overwritten.
/// @param events Sequential note and rest events in playback order.
/// @return Number of note-on events written.
/// @throws std::invalid_argument For invalid pitches, zero durations or a delta above 0x0fffffff.
/// @throws std::length_error If the encoded track exceeds the 32-bit chunk length.
/// @throws std::runtime_error If the file cannot be opened, written or closed.
/// @par Example
/// @code
/// const std::array notes{dm::MidiEvent{60, 480}, dm::MidiEvent{-1, 240}, dm::MidiEvent{64, 480}};
/// const auto count = dm::write_midi("phrase.mid", notes); // 2
/// @endcode
/// @par References
/// - MIDI Association, Standard MIDI Files, https://midi.org/standard-midi-files
/// @see MidiEvent
inline std::size_t write_midi(const std::filesystem::path &path,
                              std::span<const MidiEvent> events) {
  std::vector<datamunge_MidiEvent> c_events;
  c_events.reserve(events.size());
  for (const auto &[pitch, ticks] : events)
    c_events.push_back({pitch, ticks});

#ifdef _WIN32
  const auto utf8 = path.u8string();
  const auto c_path = datamunge_text_of(reinterpret_cast<const char *>(utf8.c_str()));
#else
  const auto c_path = datamunge_text_of(path.c_str());
#endif
  std::size_t notes = 0;
  base::check(datamunge_write_midi(c_path, c_events.data(), c_events.size(), &notes));
  return notes;
}

} // namespace datamunge
