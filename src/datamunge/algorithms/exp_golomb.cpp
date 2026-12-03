/// @file exp_golomb.cpp
/// @brief C++ API over the C Exp-Golomb kernels (datamunge/algorithms/exp_golomb.h).
#include <datamunge/algorithms/exp_golomb.h>
#include <datamunge/algorithms/exp_golomb.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts work counts.
/// @param w The C counts.
/// @return The C++ counts.
ExpGolombWork convert(const datamunge_algorithms_ExpGolombWork& w){return {w.values,w.zero_prefix_bits,w.quotient_bits,w.suffix_bits,w.bit_visits};}
/// @brief One byte per bit.
/// @param bits Packed bits.
/// @return Byte bits.
std::vector<unsigned char> bytes(const std::vector<bool>& bits){return std::vector<unsigned char>(bits.begin(),bits.end());}
/// @brief Packs byte bits.
/// @param p Bytes.
/// @param n Count.
/// @return Packed bits.
std::vector<bool> packed(const unsigned char* p,std::size_t n){std::vector<bool> out;out.reserve(n);for(std::size_t i=0;i<n;++i)out.push_back(p[i]!=0);return out;}
/// @brief Library-owned buffer releaser.
struct Freed{void* p; ///< Buffer.
    ~Freed(){datamunge_free(p);}};
/// @brief Converts and releases a C trace.
/// @param t The C trace.
/// @return The C++ trace.
ExpGolombTrace convert(datamunge_algorithms_ExpGolombTrace& t){
    struct Owner{datamunge_algorithms_ExpGolombTrace* p;~Owner(){datamunge_algorithms_ExpGolombTrace_free(p);}} owner{&t};
    ExpGolombTrace out;out.order=t.order;out.bits=packed(t.bits,t.bit_count);
    if(t.values)out.values.assign(t.values,t.values+t.value_count);
    out.words.reserve(t.word_count);
    for(std::size_t i=0;i<t.word_count;++i){const auto& w=t.words[i];out.words.push_back({w.value,w.begin,w.payload_begin,w.suffix_begin,w.end});}
    out.work=convert(t.work);out.consumed_bits=t.consumed_bits;out.captured_entries=t.captured_entries;
    return out;
}
} // namespace
std::size_t exp_golomb_code_length(std::uint64_t n,int k){
    std::size_t out=0;base::check(datamunge_algorithms_exp_golomb_code_length(n,k,&out));return out;
}
ExpGolombSize exp_golomb_size(const std::vector<std::uint64_t>& values,int k){
    datamunge_algorithms_ExpGolombSize s{};base::check(datamunge_algorithms_exp_golomb_size(values.data(),values.size(),k,&s));
    ExpGolombSize out;out.values=s.values;out.bits=s.bits;out.maximum=s.maximum;out.fixed_width=s.fixed_width;out.fixed_bits=s.fixed_bits;out.order=s.order;
    return out;
}
std::string exp_golomb_bit_string(const std::vector<bool>& bits){
    const auto b=bytes(bits);char* text=nullptr;
    base::check(datamunge_algorithms_exp_golomb_bit_string(b.data(),b.size(),&text));
    Freed owner{text};return std::string(text,b.size());
}
ExpGolombWork exp_golomb_append_work(std::uint64_t n,std::vector<bool>& out,int k){
    unsigned char word[DATAMUNGE_ALGORITHMS_EXP_GOLOMB_MAX_WORD_BITS];std::size_t length=0;datamunge_algorithms_ExpGolombWork w{};
    base::check(datamunge_algorithms_exp_golomb_append(n,k,out.size(),word,&length,&w));
    out.reserve(out.size()+length);for(std::size_t i=0;i<length;++i)out.push_back(word[i]!=0);
    return convert(w);
}
ExpGolombEncoded exp_golomb_encode_work(const std::vector<std::uint64_t>& values,int k){
    unsigned char* bits=nullptr;std::size_t size=0;datamunge_algorithms_ExpGolombWork w{};
    base::check(datamunge_algorithms_exp_golomb_encode(values.data(),values.size(),k,&bits,&size,&w));
    Freed owner{bits};return {packed(bits,size),convert(w)};
}
ExpGolombDecoded exp_golomb_decode_work(const std::vector<bool>& bits,int count,int k){
    const auto b=bytes(bits);std::uint64_t* values=nullptr;std::size_t n=0,consumed=0;datamunge_algorithms_ExpGolombWork w{};
    base::check(datamunge_algorithms_exp_golomb_decode(b.data(),b.size(),count,k,&values,&n,&consumed,&w));
    Freed owner{values};ExpGolombDecoded out;if(values)out.values.assign(values,values+n);out.consumed_bits=consumed;out.work=convert(w);return out;
}
ExpGolombTrace exp_golomb_encode_trace(const std::vector<std::uint64_t>& values,int k,std::size_t max_entries){
    datamunge_algorithms_ExpGolombTrace t{};
    base::check(datamunge_algorithms_exp_golomb_encode_trace(values.data(),values.size(),k,max_entries,&t));
    return convert(t);
}
ExpGolombTrace exp_golomb_decode_trace(const std::vector<bool>& bits,int count,int k,std::size_t max_entries){
    const auto b=bytes(bits);datamunge_algorithms_ExpGolombTrace t{};
    base::check(datamunge_algorithms_exp_golomb_decode_trace(b.data(),b.size(),count,k,max_entries,&t));
    return convert(t);
}
} // namespace datamunge::algorithms
