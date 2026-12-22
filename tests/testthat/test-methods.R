# print, summary, plot and as.data.frame

set.seed(31)
d <- data.frame(x = rnorm(110), z = rnorm(110))
d$y <- rbinom(110, 1, plogis(d$x))
r <- deepgof(y ~ x + z, data = d, networks = "one", nsim = 39, seed = 8)

test_that("the result is a test result like others", {
  expect_s3_class(r, c("deepgof", "htest"), exact = TRUE)
  expect_named(r$statistic, "score")
  expect_named(r$parameter, "nsim")
  expect_identical(unname(r$parameter), 39L)
  expect_length(r$p.value, 1)
  expect_type(r$method, "character")
  expect_identical(r$data.name, "y ~ x + z, data = d")
  expect_identical(r$call, quote(deepgof(object = y ~ x + z, data = d, networks = "one", nsim = 39, seed = 8)))
  expect_equal(unname(r$slopes), unname(coef(glm(y ~ x + z, binomial, d))[-1]), tolerance = 1e-5)
  expect_equal(unname(r$cutpoints), -unname(coef(glm(y ~ x + z, binomial, d))[1]), tolerance = 1e-5)
})

test_that("print shows the test and its settings", {
  expect_output(print(r), "Goodness-of-fit test with pretrained networks")
  expect_output(print(r), "logistic regression, 110 rows, 2 covariate columns")
  expect_output(print(r), "39 responses drawn from the fitted model, one network, seed 8")
  expect_output(print(r), paste("p-value", format(r$p.value, digits = 2)))
  refit <- deepgof(y ~ x + z, data = d, networks = "one", method = "refit", nsim = 19, seed = 8)
  expect_output(print(refit), "19 simulated responses with a new fit to each of them")
  capture.output(shown <- withVisible(print(r)))
  expect_false(shown$visible)
  lines <- capture.output(print(r, places = 2))
  at <- grep("^Where a misfit is most likely", lines)
  expect_match(lines[at + 1], "place +share +p.adjusted")
  expect_identical(lines[at + 4], "")
  expect_no_match(capture.output(print(r, places = 0)), "most likely")
})

test_that("print says what to look at next", {
  top <- function(place, kind, p = 0.01, levels = 0:1) {
    q <- r
    q$p.value <- p
    q$levels <- as.character(levels)
    q$places <- data.frame(place = place, kind = kind, log_bf = 5, p.value = 0.01, p.adjusted = 0.01, share = 0.9)
    q
  }
  expect_match(advice(top("x", "covariate", 0.3)), "no reason to change the model")
  expect_match(advice(top("x", "covariate")), "does not describe the data.*place = \"x\": the effect of x may be curved\\.$")
  expect_match(advice(top("x", "covariate", levels = 1:3)), "may be curved, or differ between the cut points")
  expect_match(advice(top("x : z", "pair")), "an interaction of x and z may be missing, or the effect of one of them may be curved\\.$")
  expect_match(advice(top("x : z : w", "triple")), "an interaction of x, z and w may be missing")
  expect_match(advice(top("whole row", "row")), "not tied to single covariates")
  expect_match(advice(top("varying effects or hidden groups", "spread")), "a covariate may be missing")
  # a joint place at the top is shown, and the sentence names the best single place as well
  both <- top("x : z", "pair")
  both$places <- rbind(both$places, data.frame(place = whole_names[["products"]], kind = "products", log_bf = 9, p.value = NA, p.adjusted = NA,
                                               share = 0.95))
  expect_match(advice(both), "that of all squares and products, so .* place = \"x : z\", the single place with the largest share: an interaction")
  lines <- capture.output(print(both, places = 2))
  at <- grep("^Where a misfit is most likely", lines)
  expect_match(lines[at + 2], "^ all squares and products +0.950 *$")
  expect_match(lines[at + 3], "^ x : z +0.900 +0.01$")
  both$places$kind[2] <- "joint"
  expect_match(advice(both), "that of all covariates together, so the effects of several covariates may be curved\\.")
  long <- top(paste(strrep("a", 40), ":", strrep("b", 40)), "pair")
  expect_match(capture.output(print(long)), paste(strrep("a", 40), ":", strrep("b", 40)), all = FALSE)
})

test_that("summary adds the places and the Monte Carlo error", {
  s <- summary(r)
  expect_s3_class(s, "summary.deepgof")
  expect_equal(s$mc.error, sqrt(r$p.value * (1 - r$p.value) / 39))
  expect_equal(unname(s$quantiles[4]), median(r$scores))
  expect_false(is.unsorted(-s$places$share[s$places$kind %in% place_kinds]))
  expect_setequal(s$places$place, r$places$place)
  expect_output(print(s), "Scores of the simulated responses")
  expect_output(print(s), "Smallest p-value that 39 simulated responses can give: 0.025", fixed = TRUE)
  expect_output(print(summary(r, places = 2)), paste("The 2 places with the largest shares, of", sum(r$places$kind %in% place_kinds)))
  early <- deepgof(y ~ x + z, data = d, networks = "one", method = "refit", nsim = 99, seed = 8, sequential = TRUE, h = 3)
  expect_true(early$stopped)
  expect_equal(summary(early)$mc.error, early$p.value * sqrt((1 - early$p.value) / 3))
  expect_output(print(early), "stopped early, at 3 refits")
  expect_output(print(summary(early)), "whole row")
})

test_that("plot draws without an error and returns its argument", {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_identical(withVisible(plot(r))$visible, FALSE)
  expect_identical(plot(r, breaks = 10, col = "grey", main = "x"), r)
  far <- r
  far$observed <- 100
  expect_silent(plot(far))
  far$scores[1:5] <- NA
  expect_silent(plot(far))
  old <- graphics::par("mai")
  expect_silent(plot(r, type = "places", places = 3, xlim = c(-5, 5)))
  expect_identical(graphics::par("mai"), old)
  # the longest name in narrow figures
  graphics::par(mfrow = c(1, 4))
  far$places$place[1] <- whole_names[["spread"]]
  expect_silent(plot(far, type = "places"))
})

test_that("results can be stacked as data frames", {
  a <- as.data.frame(r)
  expect_identical(nrow(a), 1L)
  expect_identical(a$p.value, r$p.value)
  expect_identical(a$statistic, r$observed)
  b <- rbind(a, as.data.frame(deepgof(y ~ x, data = d, networks = "one", method = "refit", nsim = 19, seed = 1)))
  expect_identical(b$columns, 2:1)
  expect_identical(b$simulation, c("draws", "refit"))
})

test_that("a note points to the leverage factor if there are few rows for each parameter", {
  set.seed(4)
  d <- data.frame(matrix(rnorm(90 * 8), 90))
  d$y <- rbinom(90, 1, plogis(d$X1))
  said <- function(...) any(grepl("leverage = TRUE", deepgof(..., nsim = 19, seed = 1, quiet = TRUE)$notes, fixed = TRUE))
  small <- glm(y ~ ., family = binomial, data = d)
  expect_true(said(small))
  expect_false(said(small, leverage = TRUE))
  expect_false(said(glm(y ~ X1 + X2, family = binomial, data = d)))
  expect_message(deepgof(small, nsim = 19, seed = 1), "rows for each parameter")
})
