# Weight files of the networks. One file per model version in inst/extdata; see data-raw/export_weights.py for the format.
# All options of a version stand in the header of its file, and nothing here depends on one version.

# The version used when the user does not choose one. New versions are added next to the old ones, so that an old
# p-value can be computed again.
default_version <- "bfnet_v1"

# Networks in memory, by version. They live as long as the session.
loaded <- new.env(parent = emptyenv())

weight_files <- function() {
  f <- list.files(system.file("extdata", package = "deepgof"), pattern = "\\.bin$", full.names = TRUE)
  names(f) <- sub("\\.bin$", "", basename(f))
  f
}

# Reads a weight file and checks its checksum. The header is turned into the pieces that the rest of the package needs.
read_model <- function(path) {
  m <- dg_load(readBin(path, "raw", n = file.size(path)))
  h <- m$header
  words <- function(key) strsplit(h[[key]], " ")[[1]]
  ints <- function(key) as.integer(words(key))
  by_rows <- function(key) {
    pairs <- strsplit(words(key), ":")
    data.frame(rows = as.integer(vapply(pairs, `[`, "", 1)), columns = as.integer(vapply(pairs, `[`, "", 2)))
  }
  options <- strsplit(words("config"), "=")
  config <- stats::setNames(as.integer(vapply(options, `[`, "", 2)), vapply(options, `[`, "", 1))
  bayes <- h[["architecture"]] == "bfnet"
  # `average_exp`: how the results of several networks become one, see --combine in data-raw/export_weights.py
  list(ptr = m$ptr, version = h[["version"]], architecture = h[["architecture"]], networks = as.integer(h[["networks"]]), config = config,
       bayes = bayes, draws = bayes && config[["eq"]] == 0, average_exp = h[["combine"]] == "lme",
       categories = ints("categories"), rows = ints("rows"), columns = by_rows("columns"),
       warn_rows = ints("warn-rows"), warn_columns = by_rows("warn-columns"), least_share = as.numeric(h[["least-share"]]),
       leverage = bayes && "lev" %in% names(config) && config[["lev"]] == 1,
       main_only = h[["models"]] != "any", weights = as.integer(h[["weights"]]), rounded = h[["numbers"]] == "int16", sha256 = h[["sha256"]],
       note = if ("note" %in% names(h)) h[["note"]] else "")
}

get_model <- function(version = NULL) {
  if (is.null(version)) version <- default_version
  known <- is.character(version) && length(version) == 1
  if (known && !is.null(loaded[[version]])) return(loaded[[version]])
  f <- weight_files()
  if (!known || !version %in% names(f))
    refuse("`version` must be one of those listed by deepgof_versions(): ", paste(names(f), collapse = ", "))
  assign(version, read_model(f[[version]]), envir = loaded)
  loaded[[version]]
}

# The networks take more columns than they were trained with, but nobody knows how well they work with many of them
most_columns <- 30

# Largest number of columns at n rows, from a table for some numbers of rows
columns_at <- function(table, n) {
  floor(stats::approx(table$rows, table$columns, xout = n, rule = 2)$y)
}

#' Versions of the pretrained networks
#'
#' Lists the sets of networks that are shipped with the package, with the kind of data sets they were trained on.
#'
#' The weights are fixed. A new version of the networks gets a new name and is added next to the old ones, so that a
#' p-value from an older version of the package can still be computed with the argument `version` of [deepgof()]. Each
#' weight file carries the SHA-256 checksum of its weights, which is checked when the file is read.
#'
#' There are two architectures. Networks of the architecture `"bfnet"` read the covariates and the fitted model, and propose
#' ways in which the model could be wrong; the response enters through score statistics for these proposals only. Such networks
#' can score outcomes drawn at the fit, and they say at which covariates the model fails. Networks of the architecture `"eqnet"`
#' read the response together with the covariates. They need refits, and give nothing but a score.
#'
#' The version `eqnet_v3` is the direct network of the paper (Ebrahim 2027). It is there for comparison and is not the one to use. Every misfit in its training data had a positive sign, so
#' it may be less sensitive to a misfit that points the other way, for example to an interaction with a negative coefficient.
#'
#' @return A data frame with one row per version:
#'   \item{version}{name of the version, the value for the argument `version` of [deepgof()].}
#'   \item{default}{`TRUE` for the version that [deepgof()] uses by default.}
#'   \item{architecture}{`"bfnet"` or `"eqnet"`.}
#'   \item{method}{the values for the argument `method` of [deepgof()] that work with this version.}
#'   \item{networks}{number of networks.}
#'   \item{weights}{number of weights of each network.}
#'   \item{min_rows, max_rows}{range of the number of rows in training.}
#'   \item{max_columns}{largest number of covariate columns in training. Smaller data sets had fewer columns, see the
#'     section on the training range in [deepgof()].}
#'   \item{categories}{numbers of response categories in training.}
#'   \item{models}{`"main effects"` if the version is meant for models with main effects only, otherwise `"any"`.}
#'   \item{leverage}{the value that `leverage = NULL` in [deepgof()] stands for.}
#'   \item{note}{a remark on the version, mostly empty.}
#'   \item{sha256}{checksum of the weights.}
#' @seealso [deepgof()]
#' @examples
#' subset(deepgof_versions(), select = -sha256)
#' @export
deepgof_versions <- function() {
  rows <- lapply(names(weight_files()), function(v) {
    m <- get_model(v)
    data.frame(version = v, default = v == default_version, architecture = m$architecture,
               method = if (m$draws) "draws, refit" else "refit", networks = m$networks, weights = m$weights, min_rows = min(m$rows),
               max_rows = max(m$rows), max_columns = max(m$columns$columns), categories = paste(range(m$categories), collapse = " to "),
               models = if (m$main_only) "main effects" else "any", leverage = m$leverage, note = m$note, sha256 = m$sha256, stringsAsFactors = FALSE)
  })
  do.call(rbind, rows)
}
