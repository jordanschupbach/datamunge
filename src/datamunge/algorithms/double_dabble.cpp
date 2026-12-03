/// @file double_dabble.cpp
/// @brief C++ API over the C double dabble kernels (datamunge/algorithms/double_dabble.h).
#include <datamunge/algorithms/double_dabble.h>
#include <datamunge/algorithms/double_dabble.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts C work counts.
/// @param w The C counts.
/// @return The C++ counts.
DoubleDabbleWork convert(const datamunge_algorithms_DoubleDabbleWork& w) {
  return {w.bits_processed,w.digit_checks,w.add3_corrections,w.nibble_shifts,w.decimal_carries};
}
} // namespace
std::size_t double_dabble_capacity(int num_bits) {
  std::size_t out=0;base::check(datamunge_algorithms_double_dabble_capacity(num_bits,&out));return out;
}
std::vector<int> double_dabble(std::uint64_t value,int num_bits) {
  int digits[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS];std::size_t n=0;
  base::check(datamunge_algorithms_double_dabble(value,num_bits,digits,&n));
  return std::vector<int>(digits,digits+n);
}
std::string double_dabble_string(std::uint64_t value,int num_bits) {
  char text[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS+1];std::size_t n=0;
  base::check(datamunge_algorithms_double_dabble_string(value,num_bits,text,&n));
  return std::string(text,n);
}
DoubleDabbleTrace double_dabble_trace(std::uint64_t value,int num_bits) {
  datamunge_algorithms_DoubleDabbleTrace c{};
  base::check(datamunge_algorithms_double_dabble_trace(value,num_bits,&c));
  struct Owner {datamunge_algorithms_DoubleDabbleTrace* p;~Owner(){datamunge_algorithms_DoubleDabbleTrace_free(p);}} owner{&c};
  DoubleDabbleTrace t;t.value=c.value;t.num_bits=c.num_bits;t.retained_value=c.retained_value;t.capacity=c.capacity;
  t.digits.assign(c.digits,c.digits+c.digit_count);t.steps.reserve(c.step_count);
  const std::size_t n=c.capacity;
  for(std::size_t i=0;i<c.step_count;++i) {
    const auto& s=c.steps[i];DoubleDabbleStep d;
    d.bit_index=s.bit_index;d.input_bit=s.input_bit;d.prefix=s.prefix;d.corrections=s.corrections;
    d.before.assign(s.before,s.before+n);d.corrected.assign(s.corrected,s.corrected+n);d.after.assign(s.after,s.after+n);
    d.carry_out.assign(s.carry_out,s.carry_out+n);
    t.steps.push_back(std::move(d));
  }
  t.work=convert(c.work);
  return t;
}
DoubleDabbleWork double_dabble_work(std::uint64_t value,int num_bits) {
  datamunge_algorithms_DoubleDabbleWork w{};base::check(datamunge_algorithms_double_dabble_work(value,num_bits,&w));return convert(w);
}
std::uint64_t bcd_to_uint64(const std::vector<int>& digits) {
  std::uint64_t out=0;base::check(datamunge_algorithms_bcd_to_uint64(digits.data(),digits.size(),&out));return out;
}
} // namespace datamunge::algorithms
