# Where the model fails: the table of places and the estimated misfit.

set.seed(21)
n <- 160
d <- data.frame(a = rnorm(n), b = rnorm(n, 5, 2), c = rbinom(n, 1, 0.5))
d$y <- rbinom(n, 1, plogis(0.5 * d$a + (d$b / 2 - 2.5)^2 - 1))
at_place <- function(r, place, what) r$places[[what]][match(place, r$places$place)]

test_that("networks of the other architecture have no places", {
  skip_if_not("eqnet_v3" %in% deepgof_versions()$version)
  r <- deepgof(y ~ a + b, data = d, networks = "one", nsim = 19, seed = 1, version = "eqnet_v3")
  expect_null(r$places)
  expect_null(r$factors)
  expect_null(r$largest)
  expect_error(misfit_shape(r), "do not tell where a misfit is")
  expect_error(plot(r, type = "places"), "do not tell where a misfit is")
})

test_that("the score of a network without correction is the weighted average of the factors", {
  with_version("pure", "bfnet_pure", r <- deepgof(y ~ a + b + c, data = d, nsim = 50, seed = 1, version = "pure"))
  expect_length(r$factors, 1)
  q <- r$factors[[1]]
  expect_identical(dim(q$covariate$log_bf), c(3L, 2L))
  expect_identical(rownames(q$covariate$log_bf), c("a", "b", "c"))
  expect_identical(rownames(q$pair$log_bf), c("a : b", "a : c", "b : c"))
  part <- unlist(lapply(q, function(f) f$log_bf + f$log_weight))
  expect_equal(log_sum_exp(part), r$observed, tolerance = 1e-8)
  expect_equal(sum(exp(unlist(lapply(q, `[[`, "log_weight")))), 1, tolerance = 1e-8)         # so the score is a log Bayes factor

  t <- r$places
  expect_identical(t$place, c("a", "b", "c", "a : b", "a : c", "b : c", "whole row", "all covariates", "all squares and products"))
  expect_identical(t$kind, rep(c("covariate", "pair", "row", "joint", "products"), c(3, 3, 1, 1, 1)))
  expect_equal(sum(t$share), 1)
  # one covariate by hand
  b <- q$covariate$log_bf["b", ]; w <- q$covariate$log_weight["b", ]
  expect_equal(t$share[2], sum(exp(b + w - r$observed)), tolerance = 1e-8)
  expect_equal(t$log_bf[2], log(sum(exp(b + w)) / sum(exp(w))), tolerance = 1e-8)
  expect_equal(t$log_bf[8], log(sum(exp(q$joint$log_bf + q$joint$log_weight)) / sum(exp(q$joint$log_weight))), tolerance = 1e-8)
})

test_that("places that a network does not know are left out", {
  with_version("bare", "bfnet_bare", r <- deepgof(y ~ a + b, data = d, nsim = 19, seed = 1, version = "bare"))
  expect_identical(r$places$place, c("a", "b"))
  with_version("full", "bfnet_corr", r <- deepgof(y ~ a, data = d, nsim = 19, seed = 1, version = "full"))
  expect_identical(r$places$place, c("a", "whole row", "varying effects or hidden groups", "all covariates", "all squares and products"))
  expect_identical(is.na(r$places$p.value), c(FALSE, FALSE, FALSE, TRUE, TRUE))
  expect_equal(sum(r$places$share), 1)
})

test_that("triples of covariates are places, if the networks know them", {
  with_version("bfnet_three", "bfnet_three", {
    m <- transform(d, e = rnorm(n))
    r <- deepgof(y ~ a + b + c + e, data = m, nsim = 39, seed = 1, version = "bfnet_three")
    triples <- c("a : b : c", "a : b : e", "a : c : e", "b : c : e")
    expect_identical(r$places$place[r$places$kind == "triple"], triples)
    expect_identical(r$places$kind[c(4, 10, 11, 14, 15, 16)], c("covariate", "pair", "triple", "triple", "row", "spread"))
    expect_identical(rownames(r$factors[[1]]$triple$log_bf), triples)
    expect_equal(log_sum_exp(unlist(lapply(r$factors[[1]], function(f) f$log_bf + f$log_weight))), r$observed, tolerance = 1e-8)
    expect_equal(sum(r$places$share), 1)
    s <- misfit_shape(r, "a : c : e")
    expect_identical(misfit_shape(r, c("e", "a", "c")), s)
    expect_identical(attr(s, "columns"), c("a", "c", "e"))
    expect_equal(s[c("x", "x2", "x3")], m[c("a", "c", "e")], ignore_attr = TRUE)
    # with two covariates there is no triple, and its weight goes to a Bayes factor of one
    two <- deepgof(y ~ a + b, data = m, nsim = 19, seed = 1, version = "bfnet_three")
    expect_false("triple" %in% two$places$kind)
    all <- unlist(lapply(two$factors[[1]], function(f) f$log_bf + f$log_weight))
    weight <- sum(exp(unlist(lapply(two$factors[[1]], `[[`, "log_weight"))))
    expect_lt(weight, 1)
    expect_equal(two$observed, log(sum(exp(all)) + 1 - weight), tolerance = 1e-8)
    grDevices::pdf(NULL)
    on.exit(grDevices::dev.off())
    old <- graphics::par("mfrow")
    expect_silent(shown <- withVisible(plot(s)))
    expect_false(shown$visible)
    expect_silent(plot(misfit_shape(r, "a : b : e")))
    expect_identical(graphics::par("mfrow"), old)
  })
})

test_that("effects that vary between subjects are a place of their own, if the networks know it", {
  with_version("bfnet_wide", "bfnet_wide", {
    r <- deepgof(y ~ a + b, data = d, nsim = 39, seed = 1, version = "bfnet_wide")
    varying <- "varying effects or hidden groups"
    expect_identical(r$places$place[1:5], c("a", "b", "a : b", "whole row", varying))
    expect_true(all(r$places$p.adjusted[1:5] >= r$places$p.value[1:5]))
    s <- misfit_shape(r, varying)
    expect_identical(attr(s, "columns"), "linear predictor")
    expect_equal(s$x, drop(as.matrix(d[c("a", "b")]) %*% r$slopes))
    expect_true(all(s$sd > 0))
    grDevices::pdf(NULL)
    on.exit(grDevices::dev.off())
    expect_silent(plot(s))
  })
})

test_that("adjusted p-values are never below the others, and follow the order of the Bayes factors", {
  r <- deepgof(y ~ a + b + c, data = d, nsim = 199, seed = 1)
  t <- r$places[!is.na(r$places$p.value), ]
  expect_identical(t$place[1:6], c("a", "b", "c", "a : b", "a : c", "b : c"))
  expect_true(all(t$p.adjusted >= t$p.value))
  expect_false(is.unsorted(t$p.adjusted[order(-t$log_bf)]))
  expect_identical(length(r$largest), 199L)
})

test_that("the misfit is found where it is, with its shape", {
  # How well this works is a property of the networks, so the misfit is large. That the numbers are right is tested against the
  # reference in test-parity.R.
  set.seed(31)
  m <- data.frame(a = rnorm(300), b = rnorm(300, 5, 2), c = rbinom(300, 1, 0.5))
  square <- (m$b / 2 - 2.5)^2
  m$y <- rbinom(300, 1, plogis(0.5 * m$a + square - 1))
  r <- deepgof(y ~ a + b + c, data = m, seed = 1)
  expect_lte(r$p.value, 0.01)
  expect_lte(at_place(r, "b", "p.adjusted"), 0.01)
  single <- r$places[r$places$kind == "covariate", ]
  expect_identical(single$place[which.max(single$log_bf)], "b")
  expect_gt(at_place(r, "a : c", "p.adjusted"), 0.01)
  s <- misfit_shape(r, "b")
  expect_identical(dim(s), c(300L, 5L))
  expect_equal(s$x, m$b)
  expect_true(all(s$sd > 0))
  # the true misfit is the square without what a linear effect can take up
  expect_gt(cor(s$estimate, resid(lm(square ~ a + b + c, m))), 0.8)
})

test_that("the sign of the misfit is that of the log odds of the higher category", {
  # categories in the other order: the same misfit with the other sign
  set.seed(3)
  m <- data.frame(x = rnorm(250))
  m$y <- rbinom(250, 1, plogis(m$x^2 - 1))
  up <- misfit_shape(deepgof(y ~ x + I(x / 10 + x^3 / 50), data = m, seed = 1), "x")
  down <- misfit_shape(deepgof(1 - y ~ x + I(x / 10 + x^3 / 50), data = m, seed = 1), "x")
  expect_gt(cor(up$estimate, m$x^2), 0.5)
  expect_lt(cor(down$estimate, m$x^2), -0.5)
})

test_that("the place can be given in several ways", {
  set.seed(4)
  m <- transform(d, o = cut(a * (b - 5) / 2 + rlogis(n), c(-Inf, -1, 1, Inf), ordered_result = TRUE))
  r <- deepgof(o ~ a + b + c, data = m, nsim = 99, seed = 1)
  s <- misfit_shape(r, c("a", "b"))
  expect_identical(misfit_shape(r, "a : b"), s)
  expect_identical(misfit_shape(r, "b : a"), s)
  expect_identical(attr(s, "columns"), c("a", "b"))
  expect_identical(nrow(s), 320L)
  expect_identical(levels(s$cut), names(r$cutpoints))
  expect_equal(s$x2[1:160], m$b)
  expect_identical(attr(misfit_shape(r), "place")$place, r$places$place[which.max(replace(r$places$log_bf, is.na(r$places$p.value), -Inf))])
  w <- misfit_shape(r, "whole row")
  expect_equal(w$x[1:160], drop(as.matrix(m[c("a", "b", "c")]) %*% r$slopes), tolerance = 1e-8, ignore_attr = TRUE)
  expect_error(misfit_shape(r, "q"), "must be one of the names")
  expect_error(misfit_shape(r, "all covariates"), "no shape of its own; try the single place with the largest share, \"")
  expect_error(misfit_shape(lm(a ~ b, d)), "result of deepgof")
})

test_that("a covariate that is an interaction keeps its name apart from the pairs", {
  r <- suppressWarnings(deepgof(y ~ a * b, data = d, nsim = 19, seed = 1))
  expect_identical(r$columns, c("a", "b", "a:b"))
  expect_setequal(r$places$place[r$places$kind == "pair"], c("a : b", "a : a:b", "b : a:b"))
  expect_identical(attr(misfit_shape(r, "a:b"), "place")$kind, "covariate")
  expect_identical(attr(misfit_shape(r, "b : a:b"), "columns"), c("b", "a:b"))
})

test_that("the shape uses the same fit and the same residuals as the test", {
  m <- transform(d, o = c / 2)
  run <- function(...) deepgof(y ~ a + b + offset(o), data = m, networks = "one", nsim = 19, seed = 1, ...)
  plain <- run(leverage = FALSE)
  s <- misfit_shape(plain, "whole row")
  expect_equal(s$x, drop(as.matrix(m[c("a", "b")]) %*% plain$slopes) + m$o, ignore_attr = TRUE)
  expect_false(isTRUE(all.equal(misfit_shape(run(leverage = TRUE), "b")$estimate, misfit_shape(plain, "b")$estimate)))
  # with the prior instead of the likelihood alone there is hardly a difference in these data
  expect_equal(misfit_shape(run(leverage = FALSE, penalised = TRUE), "b")$estimate, misfit_shape(plain, "b")$estimate, tolerance = 0.1)
})

test_that("the weights of all places of five networks add up to one", {
  r <- deepgof(y ~ a + b + c, data = d, nsim = 19, seed = 1)
  skip_if_not(get_model()$average_exp && get_model()$bayes)
  expect_length(r$factors, 5)
  of <- function(q, what) unlist(lapply(q, function(f) f[[what]]))
  weight <- vapply(r$factors, function(q) sum(exp(of(q, "log_weight"))), 0)
  expect_equal(sum(weight), 1, tolerance = 1e-8)
  expect_gt(max(weight) - min(weight), 1e-3)                                     # the networks do not count alike
  expect_equal(log_sum_exp(unlist(lapply(r$factors, function(q) of(q, "log_bf") + of(q, "log_weight")))), r$observed, tolerance = 1e-8)
  expect_equal(sum(r$places$share), 1)
})

test_that("several networks count by their Bayes factors if the version says so", {
  # two networks with places a and b, and all covariates together
  network <- function(bf, joint, weight) {
    m <- function(v, names) matrix(v, length(names), 1, dimnames = list(names, NULL))
    list(covariate = list(log_bf = m(bf, c("a", "b")), log_weight = m(log(weight[1:2]), c("a", "b"))),
         joint = list(log_bf = m(joint, "all covariates"), log_weight = m(log(weight[3]), "all covariates")))
  }
  q <- list(network(c(0, 1), 2, c(0.5, 0.25, 0.25)), network(c(3, 0), 0, c(0.25, 0.25, 0.5)))
  r <- list(place = c(0, 0), above = c(0, 0), largest = numeric(9), stopped = FALSE)
  a <- c(0.5, 0.25 * exp(1), 0.25 * exp(2)); b <- c(0.25 * exp(3), 0.25, 0.5)
  same <- place_table(r, q, 9, FALSE)
  expect_equal(same$share, (a / sum(a) + b / sum(b)) / 2)
  expect_equal(same$log_bf[3], 1)
  by_bf <- place_table(r, q, 9, TRUE)
  expect_equal(by_bf$share, (a + b) / sum(a + b))
  expect_equal(by_bf$log_bf[3], log((0.25 * exp(2) + 0.5) / 0.75))
})

test_that("a shape can be printed and plotted", {
  r <- deepgof(y ~ a + b + c, data = d, nsim = 99, seed = 1)
  s <- misfit_shape(r, "b")
  expect_output(print(s), "Estimated misfit at b: log Bayes factor")
  expect_output(print(s), "and 154 more rows")
  expect_output(print(head(s, 2)), "estimate")
  expect_s3_class(as.data.frame(s), "data.frame", exact = TRUE)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  for (place in list("b", "c", "whole row", c("a", "b"), c("a", "c"), c("c", "b"))) expect_silent(shown <- withVisible(plot(misfit_shape(r, place))))
  expect_false(shown$visible)
  expect_silent(plot(s, xlab = "dose", main = "", col = "black", xlim = c(0, 8), ylim = c(-2, 2)))
  expect_silent(plot(misfit_shape(r, c("a", "b")), ylim = c(0, 6), main = "pair"))
  expect_error(plot(head(s)[c("row", "x")]), "only a part")
})
