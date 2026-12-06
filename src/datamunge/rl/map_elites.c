/** @file map_elites.c
 *  @brief Native owned MAP-Elites payload storage and lifecycle. */
#include <datamunge/base/alloc.h>
#include <datamunge/rl/map_elites.h>
#include <string.h>

/** @brief Native cell storage owning its parameter array. */
typedef struct Cell {
  double* parameters; /**< Owned contiguous parameter values. */
  size_t  size;       /**< Parameter count. */
  double  score;      /**< Finite elite score when occupied. */
  size_t  id;         /**< Arrival ID. */
  bool    occupied;   /**< Distinguishes empty cells from elites with empty parameters. */
} Cell;

/** @brief Geometry and order of candidate arrivals, independent of payload storage. */
typedef struct Grid {
  size_t bins[2];   /**< Number of bins along each axis. */
  double widths[2]; /**< Width of a regular bin before the open-ended last bin. */
  size_t next_id;   /**< Candidate ID to assign on the next valid insertion. */
} Grid;

/** @brief One owned archive with row-major payload storage. */
struct datamunge_rl_MapElites {
  Grid   grid;  /**< Shared geometry and insertion sequence. */
  Cell*  cells; /**< Owned cell array. */
  size_t size;  /**< Number of cells. */
};

datamunge_status datamunge_rl_MapElites_create(
    const size_t             bins[2],
    const double             widths[2],
    datamunge_rl_MapElites** out) {
  if (!out || !bins || !widths ||
      !datamunge_rl_map_elites_geometry_valid(bins, widths, PTRDIFF_MAX / sizeof(Cell)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_MAP_ELITES_GEOMETRY_ERROR);

  const size_t            size    = bins[0] * bins[1];
  const Grid              grid    = {{bins[0], bins[1]}, {widths[0], widths[1]}, 0};
  datamunge_rl_MapElites* archive = datamunge_alloc(sizeof *archive);
  if (!archive)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate MapElites archive");
  *archive = (datamunge_rl_MapElites){grid, datamunge_calloc(size, sizeof(Cell)), size};
  if (!archive->cells) {
    datamunge_free(archive);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate MapElites cells");
  }
  *out = archive;
  return DATAMUNGE_OK;
}

void datamunge_rl_MapElites_free(datamunge_rl_MapElites* archive) {
  if (!archive)
    return;
  for (size_t i = 0; i < archive->size; ++i)
    datamunge_free(archive->cells[i].parameters);
  datamunge_free(archive->cells);
  datamunge_free(archive);
}

/** @brief Make an independent contiguous copy of caller-supplied parameters. */
static datamunge_status copy_parameters(datamunge_cvec_f64 values, double** out) {
  if (values.size > PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "MapElites parameter vector exceeds capacity");
  if (!values.size) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  double* buffer = datamunge_alloc(values.size * sizeof(double));
  if (!buffer)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate MapElites parameters");
  if (values.stride == 1)
    memcpy(buffer, values.data, values.size * sizeof(double));
  else
    for (size_t i = 0; i < values.size; ++i)
      buffer[i] = datamunge_cvec_f64_get(values, i);
  *out = buffer;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_MapElites_copy(
    const datamunge_rl_MapElites* source,
    datamunge_rl_MapElites**      out) {
  if (!source || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "MapElites copy needs an archive and output");
  datamunge_rl_MapElites* copy = NULL;
  DATAMUNGE_TRY(datamunge_rl_MapElites_create(source->grid.bins, source->grid.widths, &copy));
  copy->grid.next_id = source->grid.next_id;
  for (size_t i = 0; i < source->size; ++i) {
    const Cell* original = &source->cells[i];
    if (!original->occupied)
      continue;
    double*                parameters = NULL;
    const datamunge_status status =
        copy_parameters(datamunge_cvec_f64_of(original->parameters, original->size), &parameters);
    if (status != DATAMUNGE_OK) {
      datamunge_rl_MapElites_free(copy);
      return status;
    }
    copy->cells[i] = (Cell){parameters, original->size, original->score, original->id, true};
  }
  *out = copy;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_MapElites_insert(
    datamunge_rl_MapElites* archive,
    const double            behavior[2],
    double                  score,
    datamunge_cvec_f64      parameters,
    size_t*                 cell,
    bool*                   replaced) {
  if (!archive || !behavior || !cell || !replaced || (parameters.size && !parameters.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_MAP_ELITES_CANDIDATE_ERROR);
  size_t                 index  = 0;
  const datamunge_status status = datamunge_rl_map_elites_cell(
      archive->grid.bins, archive->grid.widths, archive->grid.next_id, behavior, score, &index);
  if (status != DATAMUNGE_OK)
    return datamunge_error(
        status,
        "%s",
        status == DATAMUNGE_OVERFLOW ? DATAMUNGE_RL_MAP_ELITES_CAPACITY_ERROR
                                     : DATAMUNGE_RL_MAP_ELITES_CANDIDATE_ERROR);

  Cell*      incumbent = &archive->cells[index];
  const bool accept =
      datamunge_rl_map_elites_replaces(incumbent->occupied, incumbent->score, score);
  double* buffer = NULL;
  if (accept)
    DATAMUNGE_TRY(copy_parameters(parameters, &buffer));
  const size_t id = datamunge_rl_map_elites_advance(&archive->grid.next_id);
  if (accept) {
    datamunge_free(incumbent->parameters);
    *incumbent = (Cell){buffer, parameters.size, score, id, true};
  }
  *cell     = index;
  *replaced = accept;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_MapElites_get(
    const datamunge_rl_MapElites* archive,
    size_t                        cell,
    datamunge_rl_MapElitesElite*  out) {
  if (!archive || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "MapElites cell read needs an archive and output");
  if (cell >= archive->size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "MapElites: cell outside the grid");
  const Cell* entry = &archive->cells[cell];
  *out = (datamunge_rl_MapElitesElite){datamunge_cvec_f64_of(entry->parameters, entry->size),
                                       entry->score,
                                       entry->id,
                                       entry->occupied};
  return DATAMUNGE_OK;
}
