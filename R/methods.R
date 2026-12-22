# print, summary, plot and as.data.frame for the result of deepgof()

or <- function(a, b) if (is.null(a)) b else a

#' Print a goodness-of-fit test
#'
#' Shows the p-value and how it was computed, the places where a misfit is most likely, and what to look at next.
#'
#' The shares of the places add up to one whether there is a misfit or not. They say where the misfit is if there is one. The adjusted
#' p-values say which places are more than chance, see [deepgof()]. The places `all covariates` and `all squares and products` have no
#' p-value. They stand for a misfit that is spread over several covariates.
#'
#' @param x result of [deepgof()].
#' @param places largest number of places to show.
#' @param digits number of significant digits of the score.
#' @param ... not used.
#' @return `x`, invisibly.
#' @seealso [summary.deepgof()] for all places and the estimates.
#' @examples
#' d <- data.frame(x = rep(0:9, 12), y = rep(c(0, 1, 1), 40))
#' print(deepgof(y ~ x, data = d, networks = "one", seed = 1), places = 2)
#' @export
print.deepgof <- function(x, places = 3, digits = max(3L, getOption("digits") - 3L), ...) {
  line <- function(name, ...) cat(strwrap(paste0(...), initial = formatC(name, width = -10), prefix = strrep(" ", 10)), sep = "\n")
  cat("\n\t", sub(" \\(.*", "", x$method), "\n\n", sep = "")
  line("data:", x$data.name)
  K <- length(x$levels)
  line("model:", if (K == 2) "logistic regression" else paste("proportional-odds model with", K, "categories"), ", ", count(x$rows, "row"),
       ", ", count(length(x$columns), "covariate column"))
  line("method:", if (x$simulation == "draws") paste(count(x$nsim, "response"), "drawn from the fitted model")
                  else paste(count(length(x$scores), "simulated response"), "with a new fit to each of them"),
       ", ", if (x$networks == "five") "five networks" else "one network", ", seed ", x$seed)
  line("result:", "score ", format(x$observed, digits = digits), ", p-value ", p_text(x$p.value))
  for (l in c(x$notes, if (x$stopped) paste("stopped early, at", count(x$h, "refit"), "with a score as large as the observed one"), refit_text(x),
              if (length(x$outside)) paste("outside the training range:", x$outside),
              if (nzchar(x$version_note)) paste0("networks ", x$version, ": ", x$version_note))) line("note:", l)
  if (!is.null(x$places) && places > 0) {
    cat("\nWhere a misfit is most likely", if (x$p.value > 0.05) ", if there is one", ":\n", sep = "")
    print_places(utils::head(by_share(x$places), places), c("place", "share", "p.adjusted"))
  }
  cat("\n")
  # the name of a pair stays in one piece
  cat(gsub("\001", " ", strwrap(gsub(" : ", "\001:\001", advice(x), fixed = TRUE)), fixed = TRUE), sep = "\n")
  cat("\n")
  invisible(x)
}

p_text <- function(p) format(p, digits = 2, scientific = p < 1e-4)

by_share <- function(d) d[order(-d$share, -d$log_bf), ]

# the places that have a p-value, the largest share at the top
top_places <- function(x) by_share(x$places[x$places$kind %in% place_kinds, ])

print_places <- function(d, columns) {
  d$log_bf <- format(round(d$log_bf, 2), nsmall = 2)
  d$share <- format(round(d$share, 3), nsmall = 3)
  for (k in c("p.value", "p.adjusted")) d[[k]] <- ifelse(is.na(d[[k]]), "", format(round(d[[k]], 4), scientific = FALSE))
  d$place <- formatC(d$place, width = -max(nchar(c(d$place, "place"))))
  names(d)[names(d) == "place"] <- formatC("place", width = -max(nchar(d$place)))
  columns[columns == "place"] <- names(d)[1]
  print(d[columns], row.names = FALSE)
}

# One sentence about the result, and one on what to look at next
advice <- function(x) {
  if (x$p.value > 0.05)
    return(paste("The test gives no reason to change the model. This does not prove that the model is right: with few rows only a strong",
                 "misfit can be seen."))
  wrong <- "At the 5% level the model does not describe the data."
  if (is.null(x$places)) return(paste(wrong, "These networks do not say where it fails; those of architecture \"bfnet\" do."))
  top <- top_places(x)[1, ]
  parts <- strsplit(top$place, " : ", fixed = TRUE)[[1]]
  several <- paste(paste(parts[-length(parts)], collapse = ", "), "and", parts[length(parts)])
  ordinal <- length(x$levels) > 2
  two <- top$kind == "covariate" && length(unique(x$data$seen[, parts[1]])) == 2
  guess <- switch(top$kind,
    covariate = if (!two) paste0("the effect of ", top$place, " may be curved", if (ordinal) ", or differ between the cut points")
                else paste0("the effect of ", top$place, " may ", if (ordinal) "differ between the cut points" else "not be the same for all rows"),
    # a curved effect often shows at a pair, above all if the other covariate hardly varies
    pair = , triple = paste("an interaction of", several, "may be missing, or the effect of one of them may be curved"),
    row = paste0("the misfit is not tied to single covariates, and another link", if (ordinal) " or other slopes for each cut point", " may fit better"),
    spread = "the effects may vary between the rows, or a covariate may be missing")
  # with a joint place at the top, the best single place is only a part of the answer
  joint <- switch(by_share(x$places)$kind[1],
    joint = paste0(" The largest share is that of all covariates together, so the effects of several covariates may be curved",
                   if (ordinal) ", or differ between the cut points", "."),
    products = " The largest share is that of all squares and products, so the model may lack curved effects or interactions.")
  paste0(wrong, joint, " Look next at ", if (x$stopped) "summary()" else paste0("misfit_shape() with place = \"", top$place, "\""),
         if (!is.null(joint)) ", the single place with the largest share", ": ", guess, ".")
}

refit_text <- function(x) {
  if (x$failed + x$redrawn == 0) return(NULL)
  paste0(count(x$redrawn, "simulated response"), " drawn again because the model could not be fitted, ", count(x$failed, "refit"), " missing")
}

#' Summary of a goodness-of-fit test
#'
#' Shows the test, the places where a misfit is most likely, the distribution of the scores of the simulated responses, the Monte Carlo
#' error of the p-value, and the estimates.
#'
#' The help page of [deepgof()] explains the places and their adjusted p-values. Networks of the architecture `"eqnet"` do not tell
#' places apart, so this part is missing for them.
#'
#' The p-value of a test with simulated responses changes a little from seed to seed. Its Monte Carlo standard error is about
#' \eqn{\sqrt{p (1 - p) / m}}{sqrt(p (1 - p) / m)} with \eqn{m} simulated responses, or \eqn{p \sqrt{(1 - p) / h}}{p sqrt((1 - p) / h)}
#' after early stopping. If the p-value is close to your level on this scale, use a larger `nsim`.
#'
#' @param object result of [deepgof()].
#' @param places largest number of places to show.
#' @param x result of `summary()`.
#' @param digits number of significant digits.
#' @param ... not used.
#' @return A list of class `"summary.deepgof"` with the test result (`test`), the places ordered by their shares (`places`), the
#'   quantiles of the scores of the simulated responses (`quantiles`), the Monte Carlo standard error of the p-value (`mc.error`) and
#'   the estimates (`coefficients`).
#' @examples
#' set.seed(3)
#' d <- data.frame(dose = runif(150, 0, 10), age = rnorm(150, 50, 10))
#' d$y <- rbinom(150, 1, plogis(1.5 - 0.15 * (d$dose - 5)^2))
#' summary(deepgof(y ~ dose + age, data = d, networks = "one", seed = 1))
#' @export
summary.deepgof <- function(object, places = 8, ...) {
  p <- object$p.value
  all <- object$places
  if (!is.null(all)) {
    all <- rbind(top_places(object), all[!all$kind %in% place_kinds, ])
    rownames(all) <- NULL
  }
  structure(list(test = object, places = all, show = places,
                 quantiles = stats::quantile(object$scores, c(0, 0.05, 0.25, 0.5, 0.75, 0.95, 1), na.rm = TRUE),
                 mc.error = if (object$stopped) p * sqrt((1 - p) / object$h) else sqrt(p * (1 - p) / object$used),
                 coefficients = c(object$cutpoints, object$slopes)), class = "summary.deepgof")
}

#' @rdname summary.deepgof
#' @export
print.summary.deepgof <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  t <- x$test
  print(t, places = 0)
  if (!is.null(x$places)) {
    real <- x$places$kind %in% place_kinds
    d <- rbind(utils::head(x$places[real, ], x$show), x$places[!real, ])
    cat(if (sum(real) > x$show) paste("The", x$show, "places with the largest shares, of", sum(real)) else "Places", ":\n", sep = "")
    print_places(d, c("place", "log_bf", "p.value", "p.adjusted", "share"))
    cat("\n")
  }
  cat("Scores of the simulated responses:\n")
  print(x$quantiles, digits = digits)
  cat("\nMonte Carlo standard error of the p-value: ", format(x$mc.error, digits = 2), "\n", sep = "")
  cat("Smallest p-value that ", count(t$nsim, "simulated response"), " can give: ", format(1 / (t$nsim + 1), digits = 2), "\n", sep = "")
  cat("Networks: version ", t$version, ", residuals of the observed response ", if (t$leverage) "" else "not ", "multiplied by sqrt(1 - leverage)\n", sep = "")
  cat("\n", if (t$penalised) "Penalised fit" else "Maximum likelihood fit", ", logit P(Y <= j) = cut point j - x'slopes",
      if (length(t$data$offset)) " - offset", ":\n", sep = "")
  print(x$coefficients, digits = digits)
  cat("log-likelihood ", format(t$loglik, digits = digits + 3), "\n", sep = "")
  invisible(x)
}

#' Plot of a goodness-of-fit test
#'
#' With `type = "scores"` the plot is a histogram of the scores of the simulated responses with the score of the observed response
#' marked. If the model is right, the observed score looks like one of the others. The p-value is, up to a small correction, the share
#' of the simulated responses to the right of the line.
#'
#' With `type = "places"` it shows the logarithms of the Bayes factors of the places in decreasing order. The line marks the value that
#' the largest one exceeds in 5% of the simulated responses. A place to the right of it has an adjusted p-value below 5%, up to
#' ties and rounding.
#'
#' @param x result of [deepgof()].
#' @param type `"scores"` or `"places"`. The second one needs networks of the architecture `"bfnet"`.
#' @param places largest number of places to show.
#' @param breaks number of bars or other breaks of the histogram, as in [hist()].
#' @param main,xlab,ylab,xlim as in [plot()][graphics::plot.default()]. The default limits include everything that is marked.
#' @param col colours of the bars and of the line, or of the points and of the line. The default is a pair that colour-blind
#'   readers can tell apart.
#' @param ... further arguments for [plot()][graphics::plot.default()].
#' @return `x`, invisibly.
#' @seealso [misfit_shape()] for the shape of the misfit at one place.
#' @examples
#' set.seed(2)
#' d <- data.frame(x = rnorm(150), z = rnorm(150), w = rnorm(150))
#' d$y <- rbinom(150, 1, plogis(1.5 * d$x * d$z))
#' test <- deepgof(y ~ x + z + w, data = d, seed = 1)
#' plot(test)
#' plot(test, type = "places")
#' @export
plot.deepgof <- function(x, type = c("scores", "places"), places = 15, breaks = 20, main = NULL, xlab = NULL, ylab = NULL, xlim = NULL,
                         col = c("#56B4E9", "#D55E00"), ...) {
  type <- match.arg(type)
  col <- rep_len(col, 2)
  if (type == "scores") {
    bars <- graphics::hist(x$scores[!is.na(x$scores)], breaks = breaks, plot = FALSE)
    xlim <- or(xlim, range(bars$breaks, x$observed))
    plot(bars, xlim = xlim, main = or(main, "Scores of the simulated responses"), xlab = or(xlab, "score"),
         ylab = or(ylab, "number of responses"), col = col[1], border = "white", ...)
    graphics::abline(v = x$observed, col = col[2], lwd = 2)
    graphics::mtext(paste0("observed ", format(x$observed, digits = 3), ", p = ", format(x$p.value, digits = 2)), side = 3, line = 0.2,
                    at = x$observed, col = col[2], adj = (x$observed - xlim[1]) / diff(xlim), cex = graphics::par("cex"))
    return(invisible(x))
  }
  if (is.null(x$places)) refuse("the networks of version '", x$version, "' do not tell where a misfit is")
  d <- x$places[x$places$kind %in% place_kinds, ]
  d <- utils::head(d[order(-d$log_bf), ], places)
  limit <- stats::quantile(x$largest, 0.95, type = 1, names = FALSE)
  label <- vapply(d$place, function(s) paste(strwrap(s, 22), collapse = "\n"), "", USE.NAMES = FALSE)
  wide <- max(graphics::strwidth(label, "inches", cex = graphics::par("cex.axis"))) + 0.4
  old <- graphics::par(mai = replace(graphics::par("mai"), 2, min(wide, 0.6 * graphics::par("fin")[1])))
  on.exit(graphics::par(old))
  at <- rev(seq_len(nrow(d)))
  plot(d$log_bf, at, xlim = or(xlim, range(0, d$log_bf, limit)), ylim = c(0.5, nrow(d) + 0.5), yaxt = "n", pch = 16, col = col[1], cex = 1.3,
       main = "", xlab = or(xlab, "log Bayes factor"), ylab = or(ylab, ""), ...)
  # long names leave little room for the axis, so the title stands in the middle of the figure
  size <- graphics::par("cex.main") * graphics::par("cex")
  graphics::mtext(or(main, "Bayes factors of the places"), side = 3, line = 1.7, at = graphics::grconvertX(0.5, "nfc", "user"),
                  cex = size, font = graphics::par("font.main"), col = graphics::par("col.main"))
  graphics::axis(2, at = at, labels = label, las = 1, tick = FALSE)
  graphics::segments(0, at, d$log_bf, at, col = col[1], lwd = 2)
  graphics::abline(v = 0, col = "grey60")
  graphics::abline(v = limit, col = col[2], lwd = 2, lty = 2)
  graphics::mtext("5% limit", side = 3, line = 0.2, at = limit, col = col[2], cex = graphics::par("cex"))
  invisible(x)
}

#' Test result as a data frame
#'
#' One row with the main numbers of a test, so that the results of many tests can be put together with [rbind()]. The places are in
#' the element `places` of the test result, which is a data frame already.
#'
#' @param x result of [deepgof()].
#' @param row.names,optional see [as.data.frame()].
#' @param ... not used.
#' @return A data frame with one row and the columns `data`, `rows`, `columns`, `categories`, `networks`, `version`, `simulation`,
#'   `leverage`, `penalised`, `statistic`, `p.value`, `nsim`, `used`, `failed`, `redrawn`, `stopped` and `seed`.
#' @examples
#' d <- data.frame(x = rep(0:9, 12), y = rep(c(0, 1, 1), 40))
#' test <- deepgof(y ~ x, data = d, networks = "one", seed = 1)
#' as.data.frame(test)
#' @export
as.data.frame.deepgof <- function(x, row.names = NULL, optional = FALSE, ...) {
  data.frame(data = x$data.name, rows = x$rows, columns = length(x$columns), categories = length(x$levels), networks = x$networks,
             version = x$version, simulation = x$simulation, leverage = x$leverage, penalised = x$penalised, statistic = x$observed,
             p.value = x$p.value, nsim = x$nsim, used = x$used, failed = x$failed, redrawn = x$redrawn, stopped = x$stopped, seed = x$seed,
             row.names = row.names, stringsAsFactors = FALSE)
}
