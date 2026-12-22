#' @details
#' The main function is [deepgof()]. It takes a fitted model, or a formula and a data frame, and returns a test result with the
#' places where the model fails. See its help page for the models it accepts, the range of data sets the networks were trained
#' on, and what the p-values mean. [misfit_shape()] estimates what the model misses at one place, and [deepgof_versions()]
#' lists the networks in the package. The vignette shows the test on real data sets: `vignette("deepgof")`.
#' @useDynLib deepgof, .registration = TRUE
#' @importFrom Rcpp evalCpp
"_PACKAGE"
