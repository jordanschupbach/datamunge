# Short names matching the C++ API (dm::BSR, dm::PSR, dm::RGBA): aliases of the R6 class generators,
# so BSR$new(...) builds a BSplineRegression.
BSR <- BSplineRegression
PSR <- PSplineRegression
RGBA <- RGB

# The SWIG bindings' STL container wrappers, for older code: containers now cross as plain
# R values (vectors as atomic vectors or lists, pairs as list(first =, second =)).
#' Container constructors kept for older code
#'
#' The SWIG bindings wrapped C++ containers in objects; containers now cross as plain R values.
#' These constructors return those plain values.
#'
#' @param x Values to convert.
#' @param first,second The elements of the pair.
#' @return `DVector()`, `IVector()` and `SVector()` return a numeric, integer or character
#'   vector; `DPair()` and `IPair()` return `list(first =, second =)`.
#' @examples
#' DVector(1:3)
#' DPair(1, 2)$second
#' @md
DVector <- function(x = numeric()) as.numeric(x)
#' @rdname DVector
IVector <- function(x = integer()) as.integer(x)
#' @rdname DVector
SVector <- function(x = character()) as.character(x)
#' @rdname DVector
DPair <- function(first, second) list(first = as.numeric(first), second = as.numeric(second))
#' @rdname DVector
IPair <- function(first, second) list(first = as.integer(first), second = as.integer(second))
