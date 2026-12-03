/// @file
/// @brief C++ API over the C implementation (datamunge/optim/genetic_programming.h).

#include <datamunge/optim/genetic_programming.hpp>

#include <cstddef>
#include <type_traits>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/genetic_programming.h>

namespace datamunge::optim {
/// @brief Layout bridge and callback trampoline.
namespace {

static_assert(std::is_same_v<std::underlying_type_t<ProgramOperation>, int>);
static_assert(std::is_standard_layout_v<ProgramInstruction>);
static_assert(sizeof(ProgramInstruction) == sizeof(datamunge_optim_ProgramInstruction));
static_assert(offsetof(ProgramInstruction, operation) == offsetof(datamunge_optim_ProgramInstruction, operation));
static_assert(offsetof(ProgramInstruction, first) == offsetof(datamunge_optim_ProgramInstruction, first));
static_assert(offsetof(ProgramInstruction, second) == offsetof(datamunge_optim_ProgramInstruction, second));
static_assert(offsetof(ProgramInstruction, literal) == offsetof(datamunge_optim_ProgramInstruction, literal));
static_assert(static_cast<int>(ProgramOperation::cosine) == DATAMUNGE_OPTIM_PROGRAM_COSINE);
static_assert(static_cast<int>(ProgramSearchMethod::gene_expression) == DATAMUNGE_OPTIM_PROGRAM_SEARCH_GENE_EXPRESSION);

/// @brief Views C++ instructions as their layout-identical C structs.
/// @param p C++ instructions.
/// @return The same storage as C instructions.
datamunge_optim_ProgramInstruction* c_view(ProgramInstruction* p) {
  return reinterpret_cast<datamunge_optim_ProgramInstruction*>(p);
}

/// @brief Copies C instructions into C++ instructions.
/// @param p C instructions.
/// @param n Count.
/// @return Owned C++ copy.
std::vector<ProgramInstruction> copy(const datamunge_optim_ProgramInstruction* p, std::size_t n) {
  std::vector<ProgramInstruction> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.push_back({static_cast<ProgramOperation>(p[i].operation), p[i].first, p[i].second, p[i].literal});
  return out;
}

/// @brief Calls the C++ objective on the program the C search compiled.
/// @param user The borrowed ProgramObjective.
/// @param inputs Input slot count.
/// @param instructions Validated instructions.
/// @param count Instruction count.
/// @param output Result slot.
/// @param loss Receives the fitness.
/// @return DATAMUNGE_OK, or DATAMUNGE_RUNTIME_ERROR with the exception held for base::check().
datamunge_status objective_trampoline(void* user, std::size_t inputs,
                                      const datamunge_optim_ProgramInstruction* instructions, std::size_t count,
                                      std::size_t output, double* loss) {
  return base::guard([&] {
    const GeneticProgram program(inputs, copy(instructions, count), output);
    *loss = (*static_cast<const ProgramObjective*>(user))(program);
  });
}

} // namespace

GeneticProgram::GeneticProgram(std::size_t inputs, std::vector<ProgramInstruction> instructions,
                               std::size_t output)
    : inputs_(inputs), instructions_(std::move(instructions)), output_(output) {
  base::check(datamunge_optim_genetic_program_validate(inputs_, c_view(instructions_.data()), instructions_.size(),
                                                       output_));
}

double GeneticProgram::evaluate(std::span<const double> input) const {
  double out = 0;
  base::check(datamunge_optim_genetic_program_evaluate(
      inputs_, reinterpret_cast<const datamunge_optim_ProgramInstruction*>(instructions_.data()),
      instructions_.size(), output_, input.data(), input.size(), &out));
  return out;
}

ProgramSearchResult genetic_programming_search(const ProgramObjective& objective, const ProgramSearchOptions& options) {
  const datamunge_optim_ProgramSearchOptions c_options{
      options.evaluations, options.seed,       static_cast<int>(options.method), options.input_count,
      options.size,        options.population, options.mutation,                options.crossover};
  struct Owner {
    datamunge_optim_ProgramSearchResult c{}; ///< The C result.
    ~Owner() { datamunge_optim_ProgramSearchResult_free(&c); }
  } owner;
  base::check(datamunge_optim_genetic_programming_search(objective ? objective_trampoline : nullptr,
                                                         const_cast<ProgramObjective*>(&objective), &c_options,
                                                         &owner.c));
  const auto& c = owner.c;
  return {GeneticProgram(c.inputs, copy(c.instructions, c.instruction_count), c.output), c.value, c.evaluations};
}

} // namespace datamunge::optim
