/** @file general_problem_solver.h
 *  @brief Bounded depth-first forward planning over 64-bit fact masks (GPS-style operators with
 *         positive preconditions, add and delete effects), search events and plan certificates.
 *
 *  An operator applies when state & require == require and yields (state & ~remove) | add.
 *  A state is pruned when it was already expanded at the same or a smaller depth.
 *
 *  C++: datamunge/algorithms/general_problem_solver.hpp wraps this API.
 *
 *  Reference: Newell, Shaw and Simon (1959), Report on a general problem-solving program,
 *  Proc. Int. Conf. Information Processing.
 */
#ifndef DATAMUNGE_ALGORITHMS_GENERAL_PROBLEM_SOLVER_H
#define DATAMUNGE_ALGORITHMS_GENERAL_PROBLEM_SOLVER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief "No operator" sentinel (SIZE_MAX). */
#define DATAMUNGE_ALGORITHMS_PLANNING_NO_ACTION ((size_t)-1)

/** @brief One operator. */
typedef struct datamunge_algorithms_PlanningAction {
  datamunge_text name; /**< Display label. */
  uint64_t require;    /**< Required facts. */
  uint64_t add;        /**< Facts added after deletion. */
  uint64_t remove;     /**< Facts deleted. */
} datamunge_algorithms_PlanningAction;

/** @brief Owned operators (names point into one buffer). Release with datamunge_algorithms_PlanningActions_free(). */
typedef struct datamunge_algorithms_PlanningActions {
  datamunge_algorithms_PlanningAction* actions; /**< Operators. */
  size_t count;                                 /**< Number of operators. */
  char* names;                                  /**< Storage of the names. */
} datamunge_algorithms_PlanningActions;

/** @brief Search counts. */
typedef struct datamunge_algorithms_PlanningWork {
  size_t visits;          /**< Entered frames. */
  size_t expanded;        /**< Expansions. */
  size_t operator_checks; /**< Precondition tests. */
  size_t applicable;      /**< Successful tests. */
  size_t repeat_prunes;   /**< Arrivals no shallower than a prior expansion. */
  size_t reopenings;      /**< Prior states reached at a smaller depth. */
  size_t depth_cutoffs;   /**< Non-goal visits at the depth limit. */
  size_t backtracks;      /**< Popped operators after a failed child. */
  size_t distinct_states; /**< States admitted to the depth map. */
  size_t peak_stack;      /**< Largest frame stack. */
} datamunge_algorithms_PlanningWork;

/** @brief Outcome. Release with datamunge_algorithms_PlanningRun_free(). */
typedef struct datamunge_algorithms_PlanningRun {
  bool found;                             /**< Whether the goals were reached within budget. */
  uint64_t final_state;                   /**< Terminal state on success, else 0. */
  size_t* action_indices;                 /**< Operator positions of the plan (empty on failure). */
  size_t action_count;                    /**< Plan length. */
  datamunge_algorithms_PlanningWork work; /**< Counts. */
} datamunge_algorithms_PlanningRun;

/** @brief Search events. */
typedef enum datamunge_algorithms_PlanningEventKind {
  DATAMUNGE_ALGORITHMS_PLANNING_VISIT = 0,    /**< Enter a frame. */
  DATAMUNGE_ALGORITHMS_PLANNING_GOAL = 1,     /**< Goals satisfied. */
  DATAMUNGE_ALGORITHMS_PLANNING_CUTOFF = 2,   /**< Depth limit. */
  DATAMUNGE_ALGORITHMS_PLANNING_REPEAT = 3,   /**< Pruned repeat. */
  DATAMUNGE_ALGORITHMS_PLANNING_REOPEN = 4,   /**< Re-expansion at a smaller depth. */
  DATAMUNGE_ALGORITHMS_PLANNING_TEST = 5,     /**< Precondition test. */
  DATAMUNGE_ALGORITHMS_PLANNING_APPLY = 6,    /**< Operator applied. */
  DATAMUNGE_ALGORITHMS_PLANNING_BACKTRACK = 7, /**< Operator popped. */
  DATAMUNGE_ALGORITHMS_PLANNING_FINISH = 8,   /**< Success propagated. */
  DATAMUNGE_ALGORITHMS_PLANNING_EXHAUSTED = 9 /**< Every operator tested. */
} datamunge_algorithms_PlanningEventKind;

/** @brief One event. */
typedef struct datamunge_algorithms_PlanningEvent {
  datamunge_algorithms_PlanningEventKind kind; /**< Event. */
  uint64_t state;                              /**< Current state. */
  uint64_t next_state;                         /**< Successor for apply, else state. */
  size_t depth;                                /**< Operators selected so far. */
  size_t action_index;                         /**< Operator or DATAMUNGE_ALGORITHMS_PLANNING_NO_ACTION. */
  size_t previous_depth;                       /**< Prior expansion depth when has_previous_depth. */
  bool applicable;                             /**< Test result (false otherwise). */
  bool has_previous_depth;                     /**< Whether previous_depth is set. */
} datamunge_algorithms_PlanningEvent;

/** @brief Run and events. Release with datamunge_algorithms_PlanningTrace_free(). */
typedef struct datamunge_algorithms_PlanningTrace {
  datamunge_algorithms_PlanningRun run;      /**< The run. */
  datamunge_algorithms_PlanningEvent* events; /**< Events in order. */
  size_t event_count;                        /**< Number of events. */
} datamunge_algorithms_PlanningTrace;

/** @brief Replay of a proposed plan. Release with datamunge_algorithms_PlanningCertificate_free(). */
typedef struct datamunge_algorithms_PlanningCertificate {
  bool applicable;      /**< Every operator's preconditions held. */
  bool reaches_goals;   /**< The last reached state satisfies the goals. */
  size_t applied;       /**< Successful applications. */
  uint64_t final_state; /**< Last reached state. */
  uint64_t* states;     /**< Initial state plus each reached successor. */
  size_t state_count;   /**< Number of states. */
} datamunge_algorithms_PlanningCertificate;

/** @brief Releases @p a and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_PlanningActions_free(datamunge_algorithms_PlanningActions* a);
/** @brief Releases @p r and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_PlanningRun_free(datamunge_algorithms_PlanningRun* r);
/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_PlanningTrace_free(datamunge_algorithms_PlanningTrace* t);
/** @brief Releases @p c and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_PlanningCertificate_free(datamunge_algorithms_PlanningCertificate* c);

/** @brief Name of @p kind ("visit", "goal", ...).
 *  @return DATAMUNGE_INVALID_ARGUMENT for an undeclared kind. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_planning_event_name(datamunge_algorithms_PlanningEventKind kind,
                                                                          const char** out);

/** @brief Depth-first plan search with at most @p max_steps operators.
 *  @return DATAMUNGE_LENGTH_ERROR if a counter overflows; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_general_problem_solver_run(
    uint64_t initial, uint64_t goals, const datamunge_algorithms_PlanningAction* actions, size_t count,
    size_t max_steps, datamunge_algorithms_PlanningRun* out);

/** @brief Search recording every event (max_events 0 disables the quota).
 *  @return DATAMUNGE_LENGTH_ERROR when the next event exceeds the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_general_problem_solver_trace(
    uint64_t initial, uint64_t goals, const datamunge_algorithms_PlanningAction* actions, size_t count,
    size_t max_steps, size_t max_events, datamunge_algorithms_PlanningTrace* out);

/** @brief Replays @p indices from @p initial (max_states 0 disables the quota).
 *  @return DATAMUNGE_OUT_OF_RANGE for an invalid index; DATAMUNGE_LENGTH_ERROR over the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_check_planning_plan(
    uint64_t initial, uint64_t goals, const datamunge_algorithms_PlanningAction* actions, size_t count,
    const size_t* indices, size_t index_count, size_t max_states, datamunge_algorithms_PlanningCertificate* out);

/** @brief Binary-counter operators "carry-k" (require and remove bits below k, add bit k).
 *  @return DATAMUNGE_INVALID_ARGUMENT unless 1 <= bits <= 64; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_planning_binary_counter(
    size_t bits, datamunge_algorithms_PlanningActions* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GENERAL_PROBLEM_SOLVER_H */
