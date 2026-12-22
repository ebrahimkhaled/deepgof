# Where the model fails, and what the misfit looks like. Both use the Bayes factors of networks of the architecture "bfnet".

# log of the sum of exponentials
log_sum <- function(x) max(x) + log(sum(exp(x - max(x))))

# The kinds of places. A misfit of any kind in the first line has its own place, with a p-value. The other two put many directions of
# the first kinds together.
place_kinds <- c("covariate", "pair", "triple", "row", "spread")
whole_names <- c(row = "whole row", spread = "varying effects or hidden groups", joint = "all covariates",
                 products = "all squares and products")

# The name of a pair or a triple. The blanks matter: a colon without them stands for an interaction in the names of the columns.
member_name <- function(columns) paste(columns, collapse = " : ")

# Names for the factors that come back from the compiled code; NULL for an architecture without them
named_factors <- function(factors, columns) {
  if (!length(factors)) return(NULL)
  # in the order (1, 2), (1, 3), ..., as in the compiled code
  several <- function(k) if (length(columns) >= k) as.vector(utils::combn(columns, k, member_name))
  pairs <- several(2)
  triples <- if (nrow(factors[[1]]$triple$log_bf)) several(3)
  lapply(factors, function(q) {
    for (what in c("log_bf", "log_weight")) {
      rownames(q$covariate[[what]]) <- columns
      if (nrow(q$pair[[what]])) rownames(q$pair[[what]]) <- pairs
      if (nrow(q$triple[[what]])) rownames(q$triple[[what]]) <- triples
      for (k in names(whole_names)) rownames(q[[k]][[what]]) <- whole_names[[k]]
    }
    q
  })
}

# The element `places` of a test result. The compiled code gives the log Bayes factor of every place, the number of simulated
# responses that reach it, and the largest one of every simulated response. `average_exp` is an option of the model: there is one average
# over the places of all networks, whose weights add up to one, and not one for each network.
place_table <- function(r, factors, used, average_exp) {
  if (is.null(factors)) return(NULL)
  first <- lapply(factors[[1]], `[[`, "log_bf")
  first <- first[vapply(first, length, 1L) > 0]
  kind <- rep(names(first), vapply(first, nrow, 1L))
  # what a place adds to the average of a network, on the log scale, and its share
  part <- vapply(factors, function(q) {
    unlist(lapply(q[names(first)], function(f) apply(f$log_bf + f$log_weight, 1, log_sum)), use.names = FALSE)
  }, numeric(length(kind)))
  part <- matrix(part, length(kind))
  share <- if (average_exp) rowSums(exp(part - log_sum(part))) else rowMeans(exp(sweep(part, 2, apply(part, 2, log_sum))))
  # the compiled code does this for the places
  whole <- vapply(setdiff(names(first), place_kinds), function(k) {
    a <- vapply(factors, function(q) log_sum(q[[k]]$log_bf + q[[k]]$log_weight), 0)
    w <- vapply(factors, function(q) log_sum(q[[k]]$log_weight), 0)
    if (average_exp) log_sum(a) - log_sum(w) else mean(a - w)
  }, 0)
  log_bf <- c(r$place, whole)
  p <- adjusted <- rep(NA_real_, length(kind))
  if (!r$stopped) {
    places <- seq_along(r$place)
    p[places] <- (r$above + 1) / (used + 1)
    adjusted[places] <- vapply(r$place, function(b) sum(r$largest >= b - tie) + 1, 0) / (used + 1)
  }
  data.frame(place = unlist(lapply(first, rownames), use.names = FALSE), kind = kind, log_bf = unname(log_bf), p.value = p,
             p.adjusted = adjusted, share = share, stringsAsFactors = FALSE)
}

#' Estimated shape of a misfit
#'
#' Estimates what the model misses at one place: at a covariate, at a pair or a triple of covariates, or in the row as a whole.
#'
#' The networks propose several functions for each place, and [deepgof()] measures how well they go with the residuals. Here the
#' misfit is taken as a combination of these functions, whose coefficients have the prior distribution that is behind the
#' Bayes factors. The estimate is the posterior mean of the misfit, and `sd` is its posterior standard deviation. Several groups
#' of functions are mixed with their posterior weights, and several networks with the weights they have in the score.
#'
#' The estimate is on the scale of the linear predictor, the log odds of a higher category. A positive value at a row means that higher
#' categories are more likely there than the model says. What the model can take up is not a misfit, so that part has been
#' taken out. If the effect of a covariate is a square, for example, the estimate looks like a parabola without its linear
#' trend.
#'
#' The proposals for a covariate also depend on the rest of the row, so rows with the same value of the covariate can have somewhat
#' different estimates. The plot shows the estimates of the rows as points and their smoothed course as a line, with a band of two
#' posterior standard deviations. For a pair of covariates it shows the estimates by colour, or one line for each value if one of
#' the two has only two values. For a triple there are two such plots, for small and for large values of one of the covariates.
#'
#' Where the model is almost sure of the category, the data say little about the log odds. Estimates and standard deviations can be
#' very large at such rows. Use `ylim` to look at the other ones.
#'
#' This is a description of a misfit, not a test for it. The p-values of the places in [summary()][summary.deepgof()] say whether there
#' is more than chance. The prior distribution pulls the estimate towards zero, so the true misfit is often larger than it looks here.
#'
#' @param x result of [deepgof()], or of `misfit_shape()` for the plot. The networks must be of the architecture `"bfnet"`.
#' @param place name of the place as in `x$places`: a column of the model matrix, a pair such as `"a : b"` or a triple such as
#'   `"a : b : c"`, which can also be given as `c("a", "b")` or `c("a", "b", "c")`, `"whole row"`, or `"varying effects or hidden groups"`
#'   if the version has this place. The default is the place with the largest Bayes factor. The places without a p-value, `"all covariates"`
#'   and `"all squares and products"`, have no shape.
#' @return A data frame of class `"misfit_shape"` with one row for each row of the data and each cut point between two categories:
#'   \item{row}{number of the row, after rows with missing values were left out and weights were expanded.}
#'   \item{x, x2, x3}{the covariate, or the covariates of a pair or a triple. For the other places `x` is the linear predictor.}
#'   \item{cut}{the cut point between two neighbouring categories.}
#'   \item{estimate, sd}{posterior mean and standard deviation of the misfit.}
#'   The attribute `place` is the line of `x$places`, and the attribute `columns` has the names of the covariates.
#' @seealso [deepgof()]
#' @examples
#' set.seed(1)
#' d <- data.frame(x = rnorm(300), z = rnorm(300))
#' d$y <- rbinom(300, 1, plogis(d$x^2 - 1 + 0.5 * d$z))
#' test <- deepgof(y ~ x + z, data = d, seed = 1)
#' shape <- misfit_shape(test, "x")
#' shape
#' plot(shape)
#' @export
misfit_shape <- function(x, place = NULL) {
  if (!inherits(x, "deepgof")) refuse("`x` must be a result of deepgof()")
  if (is.null(x$places)) refuse("the networks of version '", x$version, "' do not tell where a misfit is")
  known <- x$places[x$places$kind %in% place_kinds, ]
  if (is.null(place)) {
    at <- which.max(known$log_bf)
  } else {
    parts <- function(name) strsplit(as.character(name), " : ", fixed = TRUE)
    wanted <- if (length(place) == 1) parts(place)[[1]] else place
    at <- which(vapply(parts(known$place), setequal, NA, wanted))[1]             # the order of the covariates does not matter
    if (is.na(at) && length(place) == 1 && place %in% x$places$place)
      refuse("\"", place, "\" stands for a misfit that is spread over several covariates, and it has no shape of its own; try the single place ",
             "with the largest share, \"", top_places(x)$place[1], "\"")
    if (is.na(at)) refuse("`place` must be one of the names in `x$places`, for example \"", known$place[1], "\"")
  }
  d <- x$data
  p <- length(x$columns)
  line <- known[at, ]
  whole <- line$kind %in% names(whole_names)
  within <- at - match(line$kind, known$kind) + 1
  j <- switch(line$kind, covariate = at, pair = utils::combn(p, 2)[, within], triple = utils::combn(p, 3)[, within], integer())
  value <- lapply(j, function(k) d$seen[, k] * d$spread[k] + d$centre[k])
  if (whole) value <- list(drop(d$seen %*% (x$slopes * d$spread)) + sum(x$slopes * d$centre) + if (length(d$offset)) d$offset else 0)

  model <- get_model(x$version)
  index <- if (x$networks == "five") seq_len(model$networks) else 1L
  s <- dg_shape(model$ptr, index, d$seen, fit_basis(d$seen, d$ridge > 0)$B, d$offset, d$y, length(d$cuts) + 1, d$psi, at, d$ridge,
                x$leverage)
  w <- rep(0, length(index))
  if (model$average_exp) w <- vapply(x$factors, function(q) {
    f <- q[[line$kind]]
    log_sum((f$log_bf + f$log_weight)[match(line$place, rownames(f$log_bf)), ])
  }, 0)
  w <- exp(w - log_sum(w))
  middle <- drop(s$mean %*% w)
  spread <- sqrt(pmax(drop((s$variance + s$mean^2) %*% w) - middle^2, 0))
  rows <- rep(seq_len(x$rows), length(d$cuts))
  out <- data.frame(row = rows, as.data.frame(stats::setNames(value, c("x", "x2", "x3")[seq_along(value)]))[rows, , drop = FALSE],
                    cut = factor(rep(d$cuts, each = x$rows), d$cuts),
                    estimate = -middle,                # the compiled code works with cut point - x'slopes
                    sd = spread, row.names = NULL)
  structure(out, class = c("misfit_shape", "data.frame"), place = line,
            columns = if (whole) "linear predictor" else x$columns[j])
}

#' @export
print.misfit_shape <- function(x, n = 6, ...) {
  a <- attr(x, "place")
  if (is.null(a)) return(NextMethod())                  # a part of the data frame
  range_text <- function(v) paste(format(range(v), digits = 2, trim = TRUE), collapse = " to ")
  cat("Estimated misfit at ", a$place, ": log Bayes factor ", format(a$log_bf, digits = 3),
      if (!is.na(a$p.adjusted)) paste0(", adjusted p-value ", format(a$p.adjusted, digits = 2)), "\n",
      "estimates ", range_text(x$estimate), ", posterior standard deviations ", range_text(x$sd), "\n\n", sep = "")
  print(utils::head(as.data.frame(x), n), digits = 3, row.names = FALSE)
  if (nrow(x) > n) cat("and", count(nrow(x) - n, "more row"), "\n")
  invisible(x)
}

#' @export
as.data.frame.misfit_shape <- function(x, ...) {
  attr(x, "place") <- attr(x, "columns") <- NULL
  class(x) <- "data.frame"
  x
}

#' @rdname misfit_shape
#' @param xlab,ylab,main,xlim,ylim as in [plot()][graphics::plot.default()].
#' @param col the colours of the lines; for a pair of covariates with many values, the colours of a scale from the smallest to
#'   the largest estimate. The defaults are colours that colour-blind readers can tell apart.
#' @param ... further arguments for [plot()][graphics::plot.default()].
#' @export
plot.misfit_shape <- function(x, xlab = NULL, ylab = NULL, main = NULL, xlim = NULL, ylim = NULL, col = NULL, ...) {
  name <- attr(x, "columns")
  if (is.null(name)) refuse("this is only a part of the result of misfit_shape()")
  main <- or(main, paste("Estimated misfit at", attr(x, "place")$place))
  d <- as.data.frame(x)
  if (length(name) == 3) return(invisible(plot_triple(x, d, name, main, xlab, ylab, xlim, ylim, col, ...)))
  two <- function(v) length(unique(v)) <= 2
  if (length(name) == 2 && two(d$x)) {                  # the covariate with two values makes the lines
    d[c("x", "x2")] <- d[c("x2", "x")]
    name <- rev(name)
  }
  if (length(name) == 2 && !two(d$x2)) {
    d$estimate <- stats::ave(d$estimate, d$row)         # the mean over the cut points
    d <- d[!duplicated(d$row), ]
    col <- or(col, grDevices::hcl.colors(11, "Blue-Red 3"))
    top <- max(abs(d$estimate), 1e-8)
    step <- findInterval(d$estimate, seq(-top, top, length.out = length(col) + 1), all.inside = TRUE)
    xlim <- or(xlim, range(d$x) + c(0, diff(range(d$x)) / 6))            # room for the legend
    plot(d$x, d$x2, xlab = or(xlab, name[1]), ylab = or(ylab, name[2]), main = main, xlim = xlim, ylim = ylim, pch = 21, bg = col[step],
         col = "grey40", ...)
    show <- unique(round(seq(1, length(col), length.out = 3)))
    graphics::legend("topright", legend = format(seq(-top, top, length.out = length(show)), digits = 2), pt.bg = col[show], pch = 21,
                     col = "grey40", bg = "white", title = "estimate")
    return(invisible(x))
  }
  # one line for each cut point, or for each value of the second covariate
  group <- if (length(name) == 1) d$cut else factor(paste(name[2], "=", format(d$x2, digits = 3, trim = TRUE)))
  col <- rep_len(or(col, c("#0072B2", "#D55E00", "#009E73", "#CC79A7")), nlevels(group))
  band <- data.frame(x = d$x, low = d$estimate - 2 * d$sd, middle = d$estimate, high = d$estimate + 2 * d$sd)
  curves <- lapply(split(band, group), smoothed)
  if (is.null(ylim)) {
    ylim <- range(0, d$estimate, unlist(lapply(curves, `[`, c("low", "high"))))
    if (nlevels(group) > 1) ylim[2] <- ylim[2] + diff(ylim) / 8          # room for the legend
  }
  plot(d$x, d$estimate, type = "n", xlim = xlim, ylim = ylim, xlab = or(xlab, name[1]), ylab = or(ylab, "misfit (log odds)"),
       main = main, ...)
  graphics::abline(h = 0, col = "grey60", lty = 2)
  graphics::points(d$x, d$estimate, pch = 16, cex = 0.5, col = grDevices::adjustcolor(col, 0.35)[group])
  for (k in seq_along(curves)) {
    v <- curves[[k]]
    graphics::polygon(c(v$x, rev(v$x)), c(v$low, rev(v$high)), col = grDevices::adjustcolor(col[k], 0.18), border = NA)
    graphics::lines(v$x, v$middle, col = col[k], lwd = 2)
  }
  if (nlevels(group) > 1) graphics::legend("top", legend = levels(group), col = col, lwd = 2, horiz = TRUE, bty = "n")
  invisible(x)
}

# Two plots of a pair side by side, for small and for large values of the covariate with the fewest different ones
plot_triple <- function(x, d, name, main, xlab, ylab, xlim, ylim, col, ...) {
  value <- c("x", "x2", "x3")
  third <- which.min(vapply(d[value], function(v) length(unique(v)), 1L))
  v <- d[[value[third]]]
  large <- if (length(unique(v)) <= 2) v > min(v) else v > stats::median(v)
  text <- function(v) if (length(unique(v)) == 1) paste("=", format(v[1], digits = 3)) else paste(format(range(v), digits = 2, trim = TRUE), collapse = " to ")
  old <- graphics::par(mfrow = c(1, 2))
  on.exit(graphics::par(old))
  for (part in unique(c(FALSE, TRUE)[c(any(!large), any(large))])) {
    s <- d[large == part, ]
    s[c("x", "x2")] <- s[value[-third]]
    s$x3 <- NULL
    plot(structure(s, class = class(x), place = attr(x, "place"), columns = name[-third]), xlab = xlab, ylab = ylab, xlim = xlim, ylim = ylim,
         col = col, main = paste0(main, "\n", name[third], " ", text(v[large == part])), ...)
  }
  x
}

# The course of some columns along x: means if x has few values, a local regression otherwise
smoothed <- function(d) {
  if (length(unique(d$x)) <= 10) return(stats::aggregate(d[-1], d["x"], mean))
  fit <- lapply(d[-1], function(y) stats::lowess(d$x, y, f = 0.3, iter = 0))
  data.frame(x = fit[[1]]$x, lapply(fit, `[[`, "y"))
}
