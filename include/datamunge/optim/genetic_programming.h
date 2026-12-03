/** @file genetic_programming.h
 *  @brief Protected feed-forward scalar programs and their genetic search with tree,
 *         Cartesian and gene-expression representations.
 *
 *  A program has `inputs` input slots followed by one slot per instruction; operands refer to
 *  earlier slots. Arithmetic runs in long double, division is protected (the numerator is
 *  returned when |denominator| < 1e-12) and every node saturates to the finite double range.
 *
 *  The search draws from a local MT19937-64 stream seeded with options.seed: uniforms are
 *  datamunge_random_uniform01(), slot/operation picks datamunge_random_uniform_u64() and
 *  Gaussian constants datamunge_random_normal() (one source, so Box-Muller spares are reused).
 *
 *  C++: datamunge/optim/genetic_programming.hpp wraps this API.
 *
 *  References: Koza (1992), Genetic Programming; Miller and Thomson (2000),
 *  doi:10.1007/978-3-540-46239-2_9; Ferreira (2001), arXiv:cs/0102027.
 */
#ifndef DATAMUNGE_OPTIM_GENETIC_PROGRAMMING_H
#define DATAMUNGE_OPTIM_GENETIC_PROGRAMMING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Instruction symbols. */
typedef enum datamunge_optim_ProgramOperation {
  DATAMUNGE_OPTIM_PROGRAM_CONSTANT = 0, /**< Finite literal. */
  DATAMUNGE_OPTIM_PROGRAM_ADD = 1,      /**< first + second. */
  DATAMUNGE_OPTIM_PROGRAM_SUBTRACT = 2, /**< first - second. */
  DATAMUNGE_OPTIM_PROGRAM_MULTIPLY = 3, /**< first * second. */
  DATAMUNGE_OPTIM_PROGRAM_DIVIDE = 4,   /**< Protected first / second. */
  DATAMUNGE_OPTIM_PROGRAM_SINE = 5,     /**< sin(first). */
  DATAMUNGE_OPTIM_PROGRAM_COSINE = 6    /**< cos(first). */
} datamunge_optim_ProgramOperation;

/** @brief One feed-forward instruction (layout of the C++ ProgramInstruction). */
typedef struct datamunge_optim_ProgramInstruction {
  int operation;  /**< A datamunge_optim_ProgramOperation. */
  size_t first;   /**< First operand slot (unary and binary operations). */
  size_t second;  /**< Second operand slot (binary operations). */
  double literal; /**< Value of a constant. */
} datamunge_optim_ProgramInstruction;

/** @brief Validates a program and clears unused operands in place (second of non-binary,
 *         first of constants).
 *  @param inputs Number of input slots (positive).
 *  @param instructions The instructions, modified in place.
 *  @param count Number of instructions.
 *  @param output Result slot, below inputs + count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid genetic program input or output
 *          size", "Unknown program operation", "Invalid genetic program instruction"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_genetic_program_validate(size_t inputs,
                                                                          datamunge_optim_ProgramInstruction* instructions,
                                                                          size_t count, size_t output);

/** @brief Evaluates a validated program.
 *  @param inputs Number of input slots.
 *  @param instructions Validated instructions.
 *  @param count Number of instructions.
 *  @param output Result slot.
 *  @param input Finite input values.
 *  @param input_size Must equal inputs.
 *  @param out Receives the output slot's value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid genetic program input values");
 *          DATAMUNGE_OUT_OF_RANGE when output is not below inputs + count; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_genetic_program_evaluate(
    size_t inputs, const datamunge_optim_ProgramInstruction* instructions, size_t count, size_t output,
    const double* input, size_t input_size, double* out);

/** @brief Genotype and variation rule. */
typedef enum datamunge_optim_ProgramSearchMethod {
  DATAMUNGE_OPTIM_PROGRAM_SEARCH_TREE = 0,           /**< Prefix trees, subtree crossover/mutation. */
  DATAMUNGE_OPTIM_PROGRAM_SEARCH_CARTESIAN = 1,      /**< Feed-forward graph, (1+lambda) neutral drift. */
  DATAMUNGE_OPTIM_PROGRAM_SEARCH_GENE_EXPRESSION = 2 /**< Head/tail gene expressed breadth-first. */
} datamunge_optim_ProgramSearchMethod;

/** @brief Budget, representation size and variation controls (see the C++ ProgramSearchOptions). */
typedef struct datamunge_optim_ProgramSearchOptions {
  size_t evaluations; /**< Positive fitness-call budget; default 1000. */
  uint64_t seed;      /**< MT19937-64 seed; default 42. */
  int method;         /**< A datamunge_optim_ProgramSearchMethod; default tree. */
  size_t input_count; /**< Positive number of input slots; default 1. */
  size_t size;        /**< Max tree height (1-12), CGP node count or GEP head length; default 6. */
  size_t population;  /**< Population or CGP offspring per generation, at least 2; default 32. */
  double mutation;    /**< Mutation probability or rate in [0, 1]; default 0.15. */
  double crossover;   /**< Crossover probability in [0, 1]; default 0.8. */
} datamunge_optim_ProgramSearchOptions;

/** @brief The default options.
 *  @return The defaults. */
DATAMUNGE_C_API datamunge_optim_ProgramSearchOptions datamunge_optim_ProgramSearchOptions_default(void);

/** @brief Fitness of a validated program (to minimize).
 *  @param user Caller data.
 *  @param inputs Number of input slots.
 *  @param instructions The validated instructions (borrowed for the call).
 *  @param count Number of instructions.
 *  @param output Result slot.
 *  @param loss Receives the fitness.
 *  @return DATAMUNGE_OK, or a failure that stops the search and is returned. */
typedef datamunge_status (*datamunge_optim_ProgramObjective)(void* user, size_t inputs,
                                                             const datamunge_optim_ProgramInstruction* instructions,
                                                             size_t count, size_t output, double* loss);

/** @brief Library-owned best program. Release with datamunge_optim_ProgramSearchResult_free(). */
typedef struct datamunge_optim_ProgramSearchResult {
  size_t inputs;                                    /**< Input slot count. */
  datamunge_optim_ProgramInstruction* instructions; /**< Validated instructions (NULL when none). */
  size_t instruction_count;                         /**< Number of instructions. */
  size_t output;                                    /**< Result slot. */
  double value;                                     /**< Fitness of the program. */
  size_t evaluations;                               /**< Fitness calls made. */
} datamunge_optim_ProgramSearchResult;

/** @brief Releases a result's instructions and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_optim_ProgramSearchResult_free(datamunge_optim_ProgramSearchResult* r);

/** @brief Evolves a program under a fixed fitness-call budget; every method scores an explicit
 *         zero constant first and keeps the earliest best program.
 *  @param objective Fitness callback (NULL is invalid).
 *  @param user Passed to objective.
 *  @param options Controls.
 *  @param out Receives the best program.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid genetic programming options or
 *          objective"); DATAMUNGE_DOMAIN_ERROR ("Genetic program objective must be finite");
 *          DATAMUNGE_NO_MEMORY; or the objective's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_genetic_programming_search(
    datamunge_optim_ProgramObjective objective, void* user, const datamunge_optim_ProgramSearchOptions* options,
    datamunge_optim_ProgramSearchResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_GENETIC_PROGRAMMING_H */
