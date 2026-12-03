/// @file crc32.cpp
/// @brief C++ API over the C CRC-32 traces and corruption scans (datamunge/algorithms/crc32.h).
#include <datamunge/algorithms/crc32.h>
#include <datamunge/algorithms/crc32.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
Crc32Trace crc32_trace(std::string_view data,std::size_t max_bytes) {
  datamunge_algorithms_Crc32Trace t{};
  base::check(datamunge_algorithms_crc32_trace(base::text(data),max_bytes,&t));
  struct Owner {datamunge_algorithms_Crc32Trace* p;~Owner(){datamunge_algorithms_Crc32Trace_free(p);}} owner{&t};
  Crc32Trace result;result.checksum=t.checksum;result.raw=t.raw;
  result.steps.reserve(t.step_count);
  for(std::size_t i=0;i<t.step_count;++i) {
    const auto& e=t.steps[i];
    result.steps.push_back({e.index,e.byte,e.raw_before,e.lookup_index,e.table_value,e.raw_after});
  }
  return result;
}
std::string crc32_flip_bits(std::string_view data,const std::vector<std::size_t>& bits) {
  std::string result(data.size(),'\0');
  base::check(datamunge_algorithms_crc32_flip_bits(base::text(data),bits.data(),bits.size(),result.data()));
  return result;
}
Crc32FlipScan crc32_flip_scan(std::string_view data,std::size_t max_bytes_processed) {
  datamunge_algorithms_Crc32FlipScan s{};
  base::check(datamunge_algorithms_crc32_flip_scan(base::text(data),max_bytes_processed,&s));
  struct Owner {datamunge_algorithms_Crc32FlipScan* p;~Owner(){datamunge_algorithms_Crc32FlipScan_free(p);}} owner{&s};
  Crc32FlipScan result;
  result.checksum=s.checksum;result.detected=s.detected;result.has_flips=s.has_flips;
  result.minimum_changed_bits=s.minimum_changed_bits;result.maximum_changed_bits=s.maximum_changed_bits;
  result.mean_changed_bits=s.mean_changed_bits;
  result.flips.reserve(s.flip_count);
  for(std::size_t i=0;i<s.flip_count;++i) result.flips.push_back({s.flips[i].bit,s.flips[i].checksum,s.flips[i].syndrome,s.flips[i].changed_bits});
  return result;
}
} // namespace datamunge::algorithms
