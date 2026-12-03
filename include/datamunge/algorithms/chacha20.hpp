#pragma once
/// @file chacha20.hpp
/// @brief RFC 8439 byte-oriented ChaCha20 with actual ARX/block/XOR traces and counter checks.
#include <datamunge/algorithms/chacha20.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace datamunge::algorithms {
/// @brief Owned four-word input, four actual compound ARX stages and final quarter round.
/// Each stage follows an add/xor/rotate group, with rotation amounts 16,12,8,7.
/// Arithmetic is modulo 2^32. No replay or shared state; this record may contain
/// key-derived material. It performs no memory erasure or security certification.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_quarter_trace({0x11111111,0x01020304,0x9b8d6f43,0x01234567});
/// std::print("{:08x}\n",t.output[0]); // ea2a92f4
/// @endcode
/// @see chacha20_quarter_trace()
struct ChaChaQuarterTrace {
  std::array<std::uint32_t,4> input{}; ///< Original a,b,c,d words.
  std::array<std::array<std::uint32_t,4>,4> stages{}; ///< Actual states after each compound ARX group.
  std::array<std::uint32_t,4> output{}; ///< Final actual a,b,c,d, equal to stages.back().
};
/// @brief One actual quarter-round application inside a full block.
/// before/after use the indices order; round zero is the first column round.
/// Owned values and indices remain independent of the live working state.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_block_trace({},0,{});
/// std::print("{}\n",t.quarter_rounds[0].indices); // [0, 4, 8, 12]
/// @endcode
/// @see ChaChaBlockTrace
struct ChaChaQuarterStep {
  std::size_t round=0; ///< Zero-based round in [0,19].
  std::array<std::size_t,4> indices{}; ///< Actual selected row-major state-word indices.
  std::array<std::uint32_t,4> before{}; ///< Actual selected words before the quarter round.
  std::array<std::uint32_t,4> after{}; ///< Actual selected words after the quarter round.
};
/// @brief Owned actual state setup, 80 quarter rounds, 20 round states and serialization.
/// Trace factories populate the record in the same kernel used by ordinary blocks;
/// no round is replayed. initial contains the key, and later fields contain key-derived
/// state/keystream. Use public test material for exposed diagnostics; records do not
/// erase their memory. Default construction alone does not execute a block.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_block_trace({},0,{});
/// std::print("{} {:02x}\n",t.quarter_rounds.size(),t.output[0]); // 80 76
/// @endcode
/// @see chacha20_block_trace(), chacha20_block()
struct ChaChaBlockTrace {
  std::array<std::uint32_t,16> initial{}; ///< Actual constants/key/counter/nonce setup, little-endian words.
  std::vector<ChaChaQuarterStep> quarter_rounds; ///< Actual 80 quarter-round selections and values.
  std::array<std::array<std::uint32_t,16>,20> round_states{}; ///< Actual state after each round, before feed-forward.
  std::array<std::uint32_t,16> feed_forward{}; ///< Actual final mixed state plus initial, modulo 2^32.
  std::array<std::uint8_t,64> output{}; ///< Actual little-endian serialized keystream block.
};
/// @brief One actual block used by one-shot XOR, retaining the full keystream.
/// bytes may be less than 64 for the final block; unused tail bytes are retained
/// here but discarded by the one-shot stream position. No source-data reference is held.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_encrypt_trace({},1,{},std::string(65,'x'));
/// std::print("{} {}\n",t.blocks[1].offset,t.blocks[1].bytes); // 64 1
/// @endcode
/// @see ChaChaEncryptTrace
struct ChaChaXorBlock {
  std::uint32_t counter=0; ///< Actual counter passed to the block function, never wrapped.
  std::size_t offset=0; ///< First message byte processed by this block.
  std::size_t bytes=0; ///< Actual number of message bytes XORed, in [1,64].
  std::array<std::uint8_t,64> keystream{}; ///< Full actual block, including any unused tail.
};
/// @brief Owned one-shot output and actual block/counter/offset/keystream records.
/// Contains sensitive keystream and output material; no erasure/authentication is
/// performed. Source input/key/nonce are borrowed only during the call. O(n+64*b)
/// storage for n bytes and b=ceil(n/64) blocks; empty input has no block records.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_encrypt_trace({},0,{},std::string(65,'x'));
/// std::print("{} {}\n",t.output.size(),t.blocks.size()); // 65 2
/// @endcode
/// @see chacha20_encrypt_trace(), chacha20_encrypt()
struct ChaChaEncryptTrace {
  std::string output; ///< Owned binary XOR output, same length as input.
  std::vector<ChaChaXorBlock> blocks; ///< Actual block uses in increasing message-offset order.
};
/// @brief Number of bytes available before a 32-bit counter would repeat.
/// Includes the starting counter and UINT32_MAX. Raw counter zero permits 2^32
/// blocks, or 2^38 bytes. This is a per-call range limit, not nonce management or
/// a check for reuse across separate calls. Constant work/storage, no mutation.
/// @param counter Initial 32-bit block counter.
/// @return Exact uint64 byte capacity, at least 64 and at most 2^38.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::chacha20_capacity_bytes(0xffffffffU)); // 64
/// @endcode
/// @par References
/// - RFC 8439, Sections 2.3 and 2.4. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see chacha20_blocks_required(), chacha20_encrypt()
inline constexpr std::uint64_t chacha20_capacity_bytes(std::uint32_t counter) noexcept {
  return ((std::uint64_t{1}<<32)-counter)*64;
}
/// @brief Validate a complete byte range and return its required block count without allocation.
/// Checks before any counter addition or message copy. Empty input needs zero blocks
/// even at the final counter. Ceiling division avoids overflowing bytes+63.
/// @param counter Initial 32-bit block counter.
/// @param bytes Complete message length in bytes, any uint64 value.
/// @return Exact ceil(bytes/64) when the counter range is sufficient.
/// @throws std::length_error Message would require a counter beyond UINT32_MAX.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::chacha20_blocks_required(0xfffffffeU,128)); // 2
/// @endcode
/// @par References
/// - RFC 8439, Sections 2.3 and 2.4. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see chacha20_capacity_bytes(), chacha20_encrypt()
inline std::uint64_t chacha20_blocks_required(std::uint32_t counter,std::uint64_t bytes) {
  std::uint64_t blocks=0;base::check(datamunge_algorithms_chacha20_blocks_required(counter,bytes,&blocks));return blocks;
}
/// @brief Private helpers over the C API.
namespace detail {
/// @brief Rotate a 32-bit word left by a signed count reduced modulo 32.
/// @param x Unsigned 32-bit input.
/// @param c Rotation count, including zero, negative and multiples of 32.
/// @return Rotated word without an invalid shift width.
inline std::uint32_t chacha_rotl(std::uint32_t x,int c) {return datamunge_algorithms_chacha20_rotl(x,c);}
/// @brief Copy a C keystream block.
/// @param bytes Sixty-four bytes.
/// @return Owned copy.
inline std::array<std::uint8_t,64> chacha_bytes64(const std::uint8_t* bytes) {
  std::array<std::uint8_t,64> out{};std::copy(bytes,bytes+64,out.begin());return out;
}
/// @brief Copy four C words.
/// @param words Four words.
/// @return Owned copy.
inline std::array<std::uint32_t,4> chacha_words4(const std::uint32_t* words) {return {words[0],words[1],words[2],words[3]};}
} // namespace detail
/// @brief Apply the RFC 8439 quarter round to four owned unsigned words.
/// Four add/xor/rotate groups use rotations 16,12,8,7 and addition modulo 2^32.
/// All inputs are valid. Constant work/storage, no allocation or shared state;
/// returned words own their values and input is unchanged.
/// @param words Borrowed a,b,c,d words in that order.
/// @return Owned actual quarter-round output.
/// @par Example
/// @code
/// const auto q=dm::algorithms::chacha20_quarter_round({0x11111111,0x01020304,0x9b8d6f43,0x01234567});
/// std::print("{:08x}\n",q[3]); // 5881c4bb
/// @endcode
/// @par References
/// - RFC 8439, Sections 2.1 and 2.1.1. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see chacha20_quarter_trace()
inline std::array<std::uint32_t,4> chacha20_quarter_round(const std::array<std::uint32_t,4>& words) {
  std::array<std::uint32_t,4> out{};datamunge_algorithms_chacha20_quarter_round(words.data(),out.data());return out;
}
/// @brief Execute one quarter round and retain each actual compound ARX stage.
/// Same numeric kernel as ordinary quarter rounds, without replay. Owns input,
/// four intermediate states and output; no allocation/shared state or erasure.
/// @param words Borrowed a,b,c,d words, all values permitted.
/// @return Owned actual quarter-round trace; may contain key-derived material.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_quarter_trace({0x11111111,0x01020304,0x9b8d6f43,0x01234567});
/// std::print("{:08x}\n",t.output[1]); // cb1cf8ce
/// @endcode
/// @par References
/// - RFC 8439, Section 2.1.1. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see ChaChaQuarterTrace, chacha20_quarter_round()
inline ChaChaQuarterTrace chacha20_quarter_trace(const std::array<std::uint32_t,4>& words) {
  datamunge_algorithms_ChaChaQuarterTrace t;datamunge_algorithms_chacha20_quarter_trace(words.data(),&t);
  ChaChaQuarterTrace trace;trace.input=detail::chacha_words4(t.input);trace.output=detail::chacha_words4(t.output);
  for(std::size_t i=0;i<4;++i)trace.stages[i]=detail::chacha_words4(t.stages[i]);
  return trace;
}
/// @brief Produce one RFC 8439 64-byte ChaCha20 block with the original signature.
/// Byte-oriented 256-bit key and 96-bit nonce, both loaded little-endian; one exact
/// 32-bit counter. Executes 20 rounds/80 quarter rounds, adds the original state and
/// serializes little-endian. Stateless deterministic output; inputs unchanged, owned
/// result, constant work/storage and no trace allocation. No authentication, nonce
/// reuse tracking, memory erasure or audited constant-time guarantee is supplied.
/// @param key Borrowed 32-byte key.
/// @param counter Exact 32-bit block counter, including UINT32_MAX; no increment here.
/// @param nonce Borrowed 12-byte nonce; callers manage uniqueness with the key.
/// @return Owned 64-byte keystream block.
/// @par Example
/// @code
/// const auto b=dm::algorithms::chacha20_block({},0,{});
/// std::print("{:02x}{:02x}{:02x}{:02x}\n",b[0],b[1],b[2],b[3]); // 76b8e0ad
/// @endcode
/// @par References
/// - RFC 8439, Sections 2.3 and 2.3.2. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see chacha20_block_trace(), chacha20_encrypt()
inline std::array<std::uint8_t,64> chacha20_block(const std::array<std::uint8_t,32>& key,
    std::uint32_t counter,const std::array<std::uint8_t,12>& nonce) {
  std::array<std::uint8_t,64> out{};datamunge_algorithms_chacha20_block(key.data(),counter,nonce.data(),out.data());return out;
}
/// @brief Execute a complete block once and retain actual states, selections and serialization.
/// Same kernel as chacha20_block(); no permutation is replayed. Fixed state snapshots
/// plus 80 quarter-round records use O(1) storage per block. initial exposes the key;
/// all state/keystream records own their data and have no automatic erasure.
/// @param key Borrowed 32-byte key, normally public test material for exposed traces.
/// @param counter Exact 32-bit block counter.
/// @param nonce Borrowed 12-byte nonce, unchanged.
/// @return Owned actual block trace; default-constructing a record alone executes nothing.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_block_trace({},0,{});
/// std::print("{} {:08x}\n",t.quarter_rounds.size(),t.initial[0]); // 80 61707865
/// @endcode
/// @par References
/// - RFC 8439, Sections 2.2 and 2.3. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see ChaChaBlockTrace, chacha20_block()
inline ChaChaBlockTrace chacha20_block_trace(const std::array<std::uint8_t,32>& key,std::uint32_t counter,
    const std::array<std::uint8_t,12>& nonce) {
  const auto t=std::make_unique<datamunge_algorithms_ChaChaBlockTrace>();
  datamunge_algorithms_chacha20_block_trace(key.data(),counter,nonce.data(),t.get());
  ChaChaBlockTrace trace;
  std::copy(t->initial,t->initial+16,trace.initial.begin());
  trace.quarter_rounds.reserve(80);
  for(const auto& q:t->quarter_rounds) {
    ChaChaQuarterStep step;step.round=q.round;
    for(std::size_t j=0;j<4;++j) {step.indices[j]=q.indices[j];step.before[j]=q.before[j];step.after[j]=q.after[j];}
    trace.quarter_rounds.push_back(step);
  }
  for(std::size_t r=0;r<20;++r)std::copy(t->round_states[r],t->round_states[r]+16,trace.round_states[r].begin());
  std::copy(t->feed_forward,t->feed_forward+16,trace.feed_forward.begin());
  trace.output=detail::chacha_bytes64(t->output);
  return trace;
}
/// @brief One-shot RFC 8439 XOR encryption/decryption, rejecting complete-call counter wrap.
/// Original signature and valid-range bytes are preserved. Each call starts at byte
/// zero of counter; an unused final-block tail is discarded. Arbitrary chunk splits
/// therefore do not automatically preserve stream position. Binary strings retain
/// embedded NUL/high-bit bytes. Empty returns empty without a block. Checks the whole
/// range before copying/processing; no partial result on failure and inputs unchanged.
/// O(n) work/output storage, O(1) block scratch; ordinary calls allocate no trace records.
/// This raw cipher supplies no authentication, nonce tracking, erasure or audited
/// constant-time guarantee. The same operation decrypts by XOR cancellation.
/// @param key Borrowed 32-byte key.
/// @param counter Starting 32-bit block counter.
/// @param nonce Borrowed 12-byte nonce; callers manage key/nonce/range reuse.
/// @param data Borrowed binary plaintext or ciphertext, unchanged.
/// @return Owned binary output, exactly data.size() bytes.
/// @throws std::length_error Required counter range extends beyond UINT32_MAX.
/// @par Example
/// @code
/// const auto encrypted=dm::algorithms::chacha20_encrypt({},1,{},"hello");
/// std::print("{}\n",dm::algorithms::chacha20_encrypt({},1,{},encrypted)); // hello
/// @endcode
/// @par References
/// - RFC 8439, Section 2.4. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see chacha20_encrypt_trace(), chacha20_blocks_required()
inline std::string chacha20_encrypt(const std::array<std::uint8_t,32>& key,std::uint32_t counter,
    const std::array<std::uint8_t,12>& nonce,const std::string& data) {
  std::string out(data.size(),'\0');
  base::check(datamunge_algorithms_chacha20_encrypt(key.data(),counter,nonce.data(),base::text(data),out.data()));
  return out;
}
/// @brief Execute checked one-shot XOR once and retain actual block-use records.
/// Same kernel and binary output as chacha20_encrypt(), without replay. A positive
/// max_blocks cap rejects the whole call before allocation/block work. Records own
/// full keystreams, including unused tails, and output; do not erase themselves.
/// O(n) work and O(n+64*ceil(n/64)) owned trace storage, no shared mutable state.
/// @param key Borrowed 32-byte key; use public test material in exposed diagnostics.
/// @param counter Starting block counter, complete range checked before copying input.
/// @param nonce Borrowed 12-byte nonce, unchanged.
/// @param data Borrowed binary input, unchanged; empty creates no block records.
/// @param max_blocks Whole-call block cap; zero (default) means unlimited.
/// @return Owned output and actual counter/offset/used-byte/keystream records.
/// @throws std::length_error Counter range or positive block cap would be exceeded.
/// @par Example
/// @code
/// const auto t=dm::algorithms::chacha20_encrypt_trace({},1,{},std::string(65,'x'),2);
/// std::print("{} {}\n",t.blocks[0].counter,t.blocks[1].counter); // 1 2
/// @endcode
/// @par References
/// - RFC 8439, Section 2.4. https://www.rfc-editor.org/rfc/rfc8439.html
/// @see ChaChaEncryptTrace, chacha20_encrypt()
inline ChaChaEncryptTrace chacha20_encrypt_trace(const std::array<std::uint8_t,32>& key,std::uint32_t counter,
    const std::array<std::uint8_t,12>& nonce,const std::string& data,std::size_t max_blocks=0) {
  struct Owner {
    datamunge_algorithms_ChaChaEncryptTrace t{};
    ~Owner() {datamunge_algorithms_ChaChaEncryptTrace_free(&t);}
  } owner;
  base::check(datamunge_algorithms_chacha20_encrypt_trace(key.data(),counter,nonce.data(),base::text(data),max_blocks,&owner.t));
  ChaChaEncryptTrace trace;trace.output.assign(owner.t.output,owner.t.output_size);
  trace.blocks.reserve(owner.t.block_count);
  for(std::size_t i=0;i<owner.t.block_count;++i) {
    const auto& b=owner.t.blocks[i];
    trace.blocks.push_back({b.counter,b.offset,b.bytes,detail::chacha_bytes64(b.keystream)});
  }
  return trace;
}
} // namespace datamunge::algorithms
