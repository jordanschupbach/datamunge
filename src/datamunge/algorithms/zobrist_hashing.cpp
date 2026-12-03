/// @file zobrist_hashing.cpp
/// @brief C++ wrappers over the C Zobrist API (datamunge/algorithms/zobrist_hashing.h);
///        DataFrame assembly stays here.
#include <datamunge/algorithms/zobrist_hashing.h>
#include <datamunge/algorithms/zobrist_hashing.hpp>
#include <datamunge/base/bridge.hpp>

#include <string>

namespace datamunge::algorithms {
namespace {
/// @brief Borrowed C view of a nested-vector key table (row pointers and sizes owned here).
struct TableView {
  std::vector<const std::uint64_t*>   rows;  ///< Row pointers.
  std::vector<std::size_t>            sizes; ///< Row sizes.
  datamunge_algorithms_ZobristTable   view{}; ///< The C view.
  /// @brief Views @p t.
  explicit TableView(const ZobristTable& t) {
    rows.reserve(t.keys.size());
    sizes.reserve(t.keys.size());
    for (const auto& row : t.keys) {
      rows.push_back(row.data());
      sizes.push_back(row.size());
    }
    view = {t.num_cells, t.num_pieces, rows.data(), sizes.data(), rows.size()};
  }
};
/// @brief Hexadecimal rendering through the C formatter.
std::string hash_hex(std::uint64_t value) {
  char buf[DATAMUNGE_ALGORITHMS_ZOBRIST_HEX_SIZE];
  datamunge_algorithms_zobrist_hash_hex(value, buf);
  return buf;
}
} // namespace

std::vector<std::vector<int>> zobrist_boards(const dstruct::DataFrame& frame, std::size_t num_pieces) {
  const auto        names = frame.columns();
  const std::size_t nrows = frame.nrows();
  std::vector<const double*>        cols;
  std::vector<const std::uint8_t*>  valid;
  std::size_t                       k = 0; // numeric prefix; get_column() rejects the next one
  for (; k < names.size(); ++k) {
    if (frame.column_type(names[k]) != dstruct::DataFrame::ColumnType::Numeric) break;
    const auto& column = frame.get_column(names[k]);
    cols.push_back(column.values().data());
    valid.push_back(column.validity().data());
  }
  std::vector<int> flat(nrows * k);
  base::check(datamunge_algorithms_zobrist_boards(cols.data(), valid.data(), k, nrows, num_pieces, flat.data()));
  if (k < names.size()) (void)frame.get_column(names[k]); // throws the column-type error
  std::vector<std::vector<int>> boards(nrows, std::vector<int>(names.size()));
  for (std::size_t r = 0; r < nrows; ++r)
    for (std::size_t c = 0; c < k; ++c) boards[r][c] = flat[r * k + c];
  return boards;
}

dstruct::DataFrame zobrist_transition(const ZobristTable& t, const std::vector<int>& before,
                                      const std::vector<int>& after) {
  const TableView                   tv(t);
  datamunge_algorithms_ZobristStep* raw   = nullptr;
  std::size_t                       count = 0;
  base::check(datamunge_algorithms_zobrist_transition(&tv.view, before.data(), before.size(), after.data(),
                                                      after.size(), &raw, &count));
  const base::CBuffer<datamunge_algorithms_ZobristStep> steps(raw);
  std::vector<double>      cells, old_values, new_values, flips, verified;
  std::vector<std::string> hashes, full_hashes;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& s = raw[i];
    cells.push_back(static_cast<double>(s.cell));
    old_values.push_back(s.old_piece); new_values.push_back(s.new_piece);
    flips.push_back(s.flipped_bits); verified.push_back(s.verified);
    hashes.push_back(hash_hex(s.incremental)); full_hashes.push_back(hash_hex(s.full));
  }
  dstruct::DataFrame out;
  out.add_column("cell", cells); out.add_column("old_piece", old_values);
  out.add_column("new_piece", new_values); out.add_column("flipped_bits", flips);
  out.add_column("verified", verified); out.add_column("incremental", hashes);
  out.add_column("full", full_hashes);
  return out;
}

dstruct::DataFrame zobrist_collision_profile(const std::vector<std::vector<int>>& boards,
                                             std::size_t num_pieces, const std::vector<int>& widths,
                                             std::size_t repetitions, std::uint64_t seed) {
  std::vector<const int*>  ptrs;
  std::vector<std::size_t> sizes;
  ptrs.reserve(boards.size());
  sizes.reserve(boards.size());
  for (const auto& b : boards) {
    ptrs.push_back(b.data());
    sizes.push_back(b.size());
  }
  const std::size_t   nw = widths.size();
  std::vector<double> buf(DATAMUNGE_ALGORITHMS_ZOBRIST_PROFILE_COLUMNS * nw);
  base::check(datamunge_algorithms_zobrist_collision_profile(ptrs.data(), sizes.data(), boards.size(), num_pieces,
                                                             widths.data(), nw, repetitions, seed, buf.data()));
  const auto column = [&](std::size_t k) {
    return std::vector<double>(buf.begin() + static_cast<std::ptrdiff_t>(k * nw),
                               buf.begin() + static_cast<std::ptrdiff_t>((k + 1) * nw));
  };
  dstruct::DataFrame out;
  out.add_column("bits", column(0)); out.add_column("mean_pairs", column(1));
  out.add_column("min_pairs", column(2)); out.add_column("max_pairs", column(3));
  out.add_column("expected_pairs", column(4));
  return out;
}
} // namespace datamunge::algorithms
