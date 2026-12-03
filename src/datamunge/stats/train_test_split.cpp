/// @file train_test_split.cpp
/// @brief C++ API over the C implementation (datamunge/stats/train_test_split.h).

#include <datamunge/stats/train_test_split.h>
#include <datamunge/stats/train_test_split.hpp>

#include <datamunge/base/bridge.hpp>

#include <vector>

namespace datamunge::stats {

std::pair<dstruct::DataFrame, dstruct::DataFrame> train_test_split(const dstruct::DataFrame& data,
                                                                   double test_fraction, std::uint64_t seed,
                                                                   const std::string& stratify) {
  using size_type = dstruct::DataFrame::size_type;
  const size_type nrows = data.nrows();
  datamunge_dstruct_ColumnView view{};
  const datamunge_dstruct_ColumnView* strata = nullptr;
  std::vector<datamunge_text> texts;
  if (!stratify.empty() && data.has_column(stratify)) {
    strata = &view;
    if (data.column_type(stratify) == dstruct::DataFrame::ColumnType::String) {
      const auto& column = data.get_column<std::string>(stratify);
      texts.reserve(nrows);
      for (size_type r = 0; r < nrows; ++r) texts.push_back({column.values()[r].data(), column.values()[r].size()});
      view.is_string = 1;
      view.size = nrows;
      view.strings = texts.data();
      view.valid = column.validity().data();
    }
  }
  std::vector<size_type> train(nrows), test(nrows);
  std::size_t ntrain = 0, ntest = 0;
  base::check(datamunge_stats_train_test_split(nrows, test_fraction, seed, stratify.data(), stratify.size(), strata,
                                               train.data(), &ntrain, test.data(), &ntest));
  train.resize(ntrain);
  test.resize(ntest);
  return {data.take_rows(train), data.take_rows(test)};
}

} // namespace datamunge::stats
