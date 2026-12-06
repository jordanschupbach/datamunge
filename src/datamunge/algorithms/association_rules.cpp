/// @file association_rules.cpp
/// @brief C++ adapters for native Apriori mining, association rules, and transaction encoding.
#include <datamunge/algorithms/association_rules.h>

#include <datamunge/algorithms/association_rules.hpp>
#include <datamunge/base/bridge.hpp>
#include <format>
#include <memory>

namespace datamunge::algorithms {
namespace {

using Rows       = std::vector<std::vector<std::size_t>>;
using ColumnType = dstruct::DataFrame::ColumnType;

/// @brief Borrow a C++ item sequence for a native call.
datamunge_cvec_sz items(const std::vector<std::size_t>& sequence) {
  return datamunge_cvec_sz_of(sequence.data(), sequence.size());
}

/// @brief Copy a contiguous native item sequence into its C++ owner.
std::vector<std::size_t> copy(datamunge_cvec_sz view) {
  if (!view.size)
    return {};
  return {view.data, view.data + view.size};
}

/// @brief Keep the caller-owned itemset sequences alive while building their borrowed views.
std::vector<datamunge_algorithms_ItemsetSupport> supports(
    const std::vector<FrequentItemset>& frequent) {
  std::vector<datamunge_algorithms_ItemsetSupport> views;
  views.reserve(frequent.size());
  for (const auto& set : frequent)
    views.push_back({items(set.items), set.support});
  return views;
}

/// @brief Adapt transaction rows and populate the owning native Apriori result.
void apriori(
    const Rows&                         transactions,
    std::size_t                         threshold,
    datamunge_algorithms_AprioriResult& result) {
  std::vector<datamunge_cvec_sz> rows;
  rows.reserve(transactions.size());
  for (const auto& row : transactions)
    rows.push_back(items(row));
  base::check(datamunge_algorithms_apriori({rows.data(), rows.size()}, threshold, &result));
}

/// @brief Borrow a vector of length-delimited C++ strings.
std::vector<datamunge_text> texts(const std::vector<std::string>& strings) {
  std::vector<datamunge_text> views;
  views.reserve(strings.size());
  for (const auto& str : strings)
    views.push_back(datamunge_text_n(str.data(), str.size()));
  return views;
}

/// @brief DataFrame access and temporary string storage for the native cell callback.
struct Cells {
  const dstruct::DataFrame&       data;
  const std::vector<std::string>& columns;
  std::vector<ColumnType>         types;
  std::string                     scratch;
};

/// @brief Read a nullable cell with the existing C++ numeric text formatting.
datamunge_status read_cell(
    void*           context,
    std::size_t     row,
    std::size_t     column,
    datamunge_text* out,
    bool*           present) noexcept {
  return base::guard([&] {
    auto&       cells = *static_cast<Cells*>(context);
    const auto& name  = cells.columns[column];
    *present          = !cells.data.is_null(name, row);
    if (!*present)
      return;
    cells.scratch = cells.types[column] == ColumnType::String
                        ? cells.data.string_at(name, row)
                        : std::format("{}", cells.data.double_at(name, row));
    *out          = datamunge_text_n(cells.scratch.data(), cells.scratch.size());
  });
}

} // namespace

std::vector<FrequentItemset> apriori_frequent_itemsets(
    const Rows& transactions,
    std::size_t min_support_count) {
  datamunge_algorithms_AprioriResult native{};
  apriori(transactions, min_support_count, native);
  const base::Handle<datamunge_algorithms_AprioriResult, datamunge_algorithms_AprioriResult_free>
                               owner(&native);
  std::vector<FrequentItemset> out;
  out.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i) {
    const auto& set = native.itemsets[i];
    out.push_back({copy(datamunge_cvec_sz_of(set.items, set.count)), set.support});
  }
  return out;
}

std::vector<AprioriLevel> apriori_levels(const Rows& transactions, std::size_t min_support_count) {
  datamunge_algorithms_AprioriResult native{};
  apriori(transactions, min_support_count, native);
  const base::Handle<datamunge_algorithms_AprioriResult, datamunge_algorithms_AprioriResult_free>
                            owner(&native);
  std::vector<AprioriLevel> out;
  out.reserve(native.level_count);
  for (std::size_t i = 0; i < native.level_count; ++i) {
    const auto& level = native.levels[i];
    out.push_back({level.k, level.joined, level.candidates, level.frequent});
  }
  return out;
}

std::vector<AssociationRule> association_rules(
    const std::vector<FrequentItemset>& frequent,
    std::size_t                         num_transactions,
    double                              min_confidence) {
  const auto                    views = supports(frequent);
  datamunge_algorithms_RuleList native{};
  base::check(datamunge_algorithms_association_rules(
      views.data(), views.size(), num_transactions, min_confidence, &native));
  const base::Handle<datamunge_algorithms_RuleList, datamunge_algorithms_RuleList_free> owner(
      &native);
  std::vector<AssociationRule> out;
  out.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i) {
    const auto& rule = native.rules[i];
    out.push_back(
        {copy(rule.antecedent), copy(rule.consequent), rule.support, rule.confidence, rule.lift});
  }
  return out;
}

std::vector<double> rule_improvements(
    const std::vector<AssociationRule>& rules,
    const std::vector<FrequentItemset>& frequent,
    std::size_t                         num_transactions) {
  std::vector<datamunge_algorithms_AssociationRule> native;
  native.reserve(rules.size());
  for (const auto& rule : rules)
    native.push_back(
        {items(rule.antecedent), items(rule.consequent), rule.support, rule.confidence, rule.lift});
  const auto          views = supports(frequent);
  std::vector<double> out(rules.size());
  base::check(datamunge_algorithms_rule_improvements(
      native.data(), native.size(), views.data(), views.size(), num_transactions, out.data()));
  return out;
}

TransactionData encode_transactions(
    const dstruct::DataFrame&       data,
    const std::vector<std::string>& columns) {
  Cells cells{data, columns, {}, {}};
  cells.types.reserve(columns.size());
  for (const auto& column : columns)
    cells.types.push_back(data.column_type(column));
  const auto                           names = texts(columns);
  datamunge_algorithms_TransactionData native{};
  base::check(datamunge_algorithms_encode_transactions(
      data.nrows(), names.data(), names.size(), read_cell, &cells, &native));
  const base::
      Handle<datamunge_algorithms_TransactionData, datamunge_algorithms_TransactionData_free>
                  owner(&native);
  TransactionData out;
  out.transactions.reserve(native.row_count);
  for (std::size_t i = 0; i < native.row_count; ++i)
    out.transactions.push_back(copy(native.rows[i]));
  out.labels.reserve(native.label_count);
  for (std::size_t i = 0; i < native.label_count; ++i)
    out.labels.emplace_back(native.labels[i].data, native.labels[i].size);
  return out;
}

std::string itemset_label(
    const std::vector<std::size_t>& sequence,
    const std::vector<std::string>& labels) {
  std::vector<datamunge_text> views;
  std::vector<std::size_t>    indexes;
  views.reserve(sequence.size());
  indexes.reserve(sequence.size());
  for (const auto id : sequence) {
    const auto& label = labels.at(id);
    indexes.push_back(views.size());
    views.push_back(datamunge_text_n(label.data(), label.size()));
  }
  datamunge_text native{};
  base::check(
      datamunge_algorithms_itemset_label(items(indexes), views.data(), views.size(), &native));
  const std::unique_ptr<void, decltype(&datamunge_free)> owner(
      const_cast<char*>(native.data), datamunge_free);
  return {native.data, native.size};
}

} // namespace datamunge::algorithms
