/// @file elias_gamma.cpp
/// @brief C++ API over the C Elias gamma kernels (datamunge/algorithms/elias_gamma.h).
#include <datamunge/algorithms/elias_gamma.h>
#include <datamunge/algorithms/elias_gamma.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts work counts.
/// @param w The C counts.
/// @return The C++ counts.
GammaWork convert(const datamunge_algorithms_GammaWork& w){return {w.values,w.zero_prefix_bits,w.payload_bits,w.bit_visits};}
/// @brief Converts and releases a C trace.
/// @param t The C trace.
/// @return The C++ trace.
GammaTrace convert(datamunge_algorithms_GammaTrace& t){
    struct Owner{datamunge_algorithms_GammaTrace* p;~Owner(){datamunge_algorithms_GammaTrace_free(p);}} owner{&t};
    GammaTrace out;out.encoding=t.encoding;
    if(t.values)out.values.assign(t.values,t.values+t.value_count);
    if(t.bits)out.bits.assign(t.bits,t.bit_count);
    out.words.reserve(t.word_count);
    for(std::size_t i=0;i<t.word_count;++i)out.words.push_back({t.words[i].value,t.words[i].begin,t.words[i].payload_begin,t.words[i].end});
    out.work=convert(t.work);out.captured_entries=t.captured_entries;
    return out;
}
} // namespace
std::size_t elias_gamma_code_length(std::uint64_t n){
    std::size_t out=0;base::check(datamunge_algorithms_elias_gamma_code_length(n,&out));return out;
}
GammaSizeSummary elias_gamma_size_summary(const std::vector<std::uint64_t>& values){
    datamunge_algorithms_GammaSizeSummary s{};base::check(datamunge_algorithms_elias_gamma_size_summary(values.data(),values.size(),&s));
    return {s.values,s.maximum,s.gamma_bits,s.fixed_width,s.fixed_bits};
}
GammaEncoded elias_gamma_encode_work(const std::vector<std::uint64_t>& values){
    char* bits=nullptr;std::size_t size=0;datamunge_algorithms_GammaWork w{};
    base::check(datamunge_algorithms_elias_gamma_encode(values.data(),values.size(),&bits,&size,&w));
    struct Owner{char* p;~Owner(){datamunge_free(p);}} owner{bits};
    return {std::string(bits,size),convert(w)};
}
GammaDecoded elias_gamma_decode_work(const std::string& bits){
    std::uint64_t* values=nullptr;std::size_t count=0;datamunge_algorithms_GammaWork w{};
    base::check(datamunge_algorithms_elias_gamma_decode(base::text(bits),&values,&count,&w));
    struct Owner{std::uint64_t* p;~Owner(){datamunge_free(p);}} owner{values};
    GammaDecoded out;if(values)out.values.assign(values,values+count);out.work=convert(w);return out;
}
GammaTrace elias_gamma_encode_trace(const std::vector<std::uint64_t>& values,std::size_t max_entries){
    datamunge_algorithms_GammaTrace t{};
    base::check(datamunge_algorithms_elias_gamma_encode_trace(values.data(),values.size(),max_entries,&t));
    return convert(t);
}
GammaTrace elias_gamma_decode_trace(const std::string& bits,std::size_t max_entries){
    datamunge_algorithms_GammaTrace t{};
    base::check(datamunge_algorithms_elias_gamma_decode_trace(base::text(bits),max_entries,&t));
    return convert(t);
}
} // namespace datamunge::algorithms
