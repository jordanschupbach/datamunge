/** @file nagle.h
 *  @brief Nagle's small-packet coalescing over a sender event stream, with per-event states
 *         and packet emission causes.
 *
 *  Emission reasons: 0 full segment, 1 idle partial (nothing unacknowledged), 2 partial released
 *  by an ACK, 3 immediate write with coalescing disabled.
 *
 *  C++: datamunge/algorithms/nagle.hpp wraps this API (nagle_simulate, no_nagle_simulate,
 *  nagle_analyze, nagle_trace, nagle_demo_events, nagle_header_bytes).
 *
 *  Reference: Nagle (1984), Congestion control in IP/TCP internetworks, RFC 896.
 */
#ifndef DATAMUNGE_ALGORITHMS_NAGLE_H
#define DATAMUNGE_ALGORITHMS_NAGLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Application write event. */
#define DATAMUNGE_ALGORITHMS_NAGLE_WRITE 0
/** @brief Peer acknowledgment event. */
#define DATAMUNGE_ALGORITHMS_NAGLE_ACK 1

/** @brief One sender event. */
typedef struct datamunge_algorithms_NagleEvent {
  int type;  /**< DATAMUNGE_ALGORITHMS_NAGLE_WRITE or _ACK. */
  int bytes; /**< Nonnegative byte count. */
} datamunge_algorithms_NagleEvent;

/** @brief Packets and final accounting. Release with datamunge_algorithms_NagleAnalysis_free(). */
typedef struct datamunge_algorithms_NagleAnalysis {
  int* packets;           /**< Emitted payload sizes. */
  size_t packet_count;    /**< Number of packets. */
  uint64_t written;       /**< Application bytes. */
  uint64_t sent;          /**< Emitted bytes. */
  uint64_t buffered;      /**< Final unsent bytes. */
  uint64_t unacked;       /**< Final unacknowledged bytes. */
  uint64_t acknowledged;  /**< Accepted ACK bytes. */
  size_t full_packets;    /**< Payloads equal to mss. */
  size_t partial_packets; /**< Payloads below mss. */
} datamunge_algorithms_NagleAnalysis;

/** @brief One packet emission. */
typedef struct datamunge_algorithms_NagleEmission {
  size_t event;    /**< Triggering event index. */
  int bytes;       /**< Payload bytes. */
  unsigned reason; /**< Emission route 0..3. */
} datamunge_algorithms_NagleEmission;

/** @brief Sender state around one event. */
typedef struct datamunge_algorithms_NagleStep {
  uint64_t buffer_before;  /**< Unsent bytes before. */
  uint64_t unacked_before; /**< Outstanding bytes before. */
  uint64_t buffer_after;   /**< Unsent bytes after. */
  uint64_t unacked_after;  /**< Outstanding bytes after. */
  uint64_t ack_applied;    /**< Acknowledged amount (zero on writes). */
  size_t first_packet;     /**< First packet index of this event. */
  size_t packet_count;     /**< Packets emitted by this event. */
} datamunge_algorithms_NagleStep;

/** @brief Complete history. Release with datamunge_algorithms_NagleTrace_free(). */
typedef struct datamunge_algorithms_NagleTrace {
  datamunge_algorithms_NagleStep* steps;         /**< One state per event. */
  size_t step_count;                             /**< Number of events. */
  datamunge_algorithms_NagleEmission* emissions; /**< One per packet (result.packet_count). */
  datamunge_algorithms_NagleAnalysis result;     /**< Final accounting. */
  size_t captured_entries;                       /**< 2 + 2 events + 2 packets. */
} datamunge_algorithms_NagleTrace;

/** @brief Simulates the sender.
 *  @param events Events.  @param n Count.  @param mss Positive segment size.
 *  @param enabled Coalesce (true) or send immediately (false).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Nagle: positive MSS required", "Nagle: invalid event");
 *          DATAMUNGE_OVERFLOW ("Nagle: byte count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nagle_analyze(const datamunge_algorithms_NagleEvent* events,
                                                                    size_t n, int mss, bool enabled,
                                                                    datamunge_algorithms_NagleAnalysis* out);

/** @brief Releases an analysis and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_NagleAnalysis_free(datamunge_algorithms_NagleAnalysis* analysis);

/** @brief Simulates with complete history.
 *  @param events Events.  @param n Count.  @param mss Segment size.  @param enabled Coalescing.
 *  @param max_entries Capture cap; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_nagle_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Nagle: capture geometry
 *          overflow", "Nagle: capture quota exceeded", "Nagle: packet capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nagle_trace(const datamunge_algorithms_NagleEvent* events,
                                                                  size_t n, int mss, bool enabled, size_t max_entries,
                                                                  datamunge_algorithms_NagleTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NagleTrace_free(datamunge_algorithms_NagleTrace* trace);

/** @brief The demonstration stream: six 100-byte writes around one 100-byte ACK, plus two
 *  draining ACKs (300, 200) when @p drain is set.
 *  @param drain Whether to append the draining ACKs.
 *  @param events Buffer of at least 9 events.
 *  @return The number of events written (7 or 9). */
DATAMUNGE_C_API size_t datamunge_algorithms_nagle_demo_events(bool drain, datamunge_algorithms_NagleEvent* events);

/** @brief packet_count * bytes_per_packet.
 *  @param packet_count Packets.  @param bytes_per_packet Header bytes.  @param out Receives the product.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("nagle_header_bytes: product overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nagle_header_bytes(size_t packet_count, uint64_t bytes_per_packet,
                                                                         uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NAGLE_H */
