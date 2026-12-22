# The fit of the cumulative logit model, and the rules that say when a fit does not exist.

set.seed(4)
n <- 150
X <- cbind(rnorm(n), rbinom(n, 1, 0.4), rexp(n))
eta <- drop(X %*% c(0.8, -0.5, 0.3))
y2 <- rbinom(n, 1, plogis(eta)) + 1L
y4 <- 1L + rowSums(outer(eta + rlogis(n), c(-1, 0.2, 1.4), ">"))

test_that("two categories give the fit of glm()", {
  g <- glm(y2 - 1 ~ X, family = binomial, epsilon = 1e-14, maxit = 50)
  f <- dg_fit(X, y2, 2)
  expect_identical(f$status, 0L)
  expect_equal(f$psi, unname(c(-coef(g)[1], coef(g)[-1])), tolerance = 1e-7)
  expect_equal(f$loglik, as.numeric(logLik(g)), tolerance = 1e-8)
  expect_equal(f$prob[, 2], unname(fitted(g)), tolerance = 1e-7)
})

test_that("four categories give the fit of polr()", {
  skip_if_not_installed("MASS")
  g <- MASS::polr(factor(y4, ordered = TRUE) ~ X, control = list(reltol = 1e-14))
  f <- dg_fit(X, y4, 4)
  expect_identical(f$status, 0L)
  expect_equal(f$psi, unname(c(g$zeta, coef(g))), tolerance = 1e-4)
  expect_gte(f$loglik, as.numeric(logLik(g)) - 1e-8)
  expect_lt(f$max_score, 1e-6)
  expect_equal(rowSums(f$prob), rep(1, n))
})

test_that("the start does not change the result", {
  f <- dg_fit(X, y4, 4)
  expect_equal(dg_fit(X, y4, 4, f$psi)$psi, f$psi, tolerance = 1e-8)
  expect_equal(dg_fit(X, y4, 4, c(-3, 0, 3, 1, 1, -1))$psi, f$psi, tolerance = 1e-7)
  # cut points in the wrong order give probabilities below zero, and the default start is used instead
  expect_equal(dg_fit(X, y4, 4, c(1, 0, -1, 0, 0, 0))$psi, f$psi, tolerance = 1e-7)
})

test_that("fits that do not exist are recognised", {
  status <- function(...) dg_fit(...)$status
  expect_identical(status(X, ifelse(y4 == 2, 3L, y4), 4), 1L)                  # an empty category
  expect_identical(status(cbind(X, X[, 1]), y2, 2), 3L)                        # two equal columns
  # the estimates run off: noticed by their size, or before that by an information matrix close to singular
  gone <- c(3L, 5L)
  expect_true(status(X, ifelse(X[, 1] > 0, 2L, 1L), 2) %in% gone)              # a covariate separates the categories
  expect_true(status(X, ifelse(X[, 2] == 1, 1L, y2), 2) %in% gone)             # one group has only one outcome
  expect_true(status(X, 1L + (X[, 1] > -1) + (X[, 1] > 0) + (X[, 1] > 1), 4) %in% gone)
  expect_false(status(X, y4, 4, maxit = 1) == 0L)                              # stopped before the maximum
})

test_that("bad input is refused", {
  expect_error(dg_fit(X, y2[-1], 2), "different numbers of rows")
  expect_error(dg_fit(X, y2 - 1L, 2), "must hold 1 to 2")
  expect_error(dg_fit(X, replace(y2, 3, NA), 2), "must hold 1 to 2")
  expect_error(dg_fit(X, y2, n + 1), "bad size")
  expect_error(dg_fit(X, y2, 2, offset = 1:3), "offset has the wrong length")
  expect_error(dg_fit(X, y2, 2, c(0, 0)), "wrong length")
})

test_that("an offset is a part of the linear predictor", {
  o <- rnorm(n)
  g <- glm(y2 - 1 ~ X + offset(o), family = binomial, epsilon = 1e-14, maxit = 50)
  f <- dg_fit(X, y2, 2, offset = o)
  expect_equal(f$psi, unname(c(-coef(g)[1], coef(g)[-1])), tolerance = 1e-7)
  expect_equal(f$prob[, 2], unname(fitted(g)), tolerance = 1e-7)
  # a column with slope one
  all <- dg_fit(cbind(X, o), y4, 4)
  expect_equal(dg_fit(X, y4, 4, offset = all$psi[7] * o)$psi, all$psi[1:6], tolerance = 1e-7)
})

test_that("a penalised fit maximises the likelihood times the prior density", {
  for (K in c(2, 4)) {
    y <- if (K == 2) y2 else y4
    f <- dg_fit(X, y, K, ridge = 0.04)
    expect_identical(f$status, 0L)
    value <- function(psi) {
      cum <- cbind(0, plogis(outer(drop(X %*% -psi[-seq_len(K - 1)]), psi[seq_len(K - 1)], "+")), 1)
      sum(log(cum[cbind(1:n, y + 1)] - cum[cbind(1:n, y)])) - 0.02 * sum(psi[-seq_len(K - 1)]^2)
    }
    slope <- vapply(seq_along(f$psi), function(j) { e <- replace(0 * f$psi, j, 1e-4); (value(f$psi + e) - value(f$psi - e)) / 2e-4 }, 0)
    expect_lt(max(abs(slope)), 1e-5)
    expect_equal(value(f$psi) + 0.02 * sum(f$psi[-seq_len(K - 1)]^2), f$loglik, tolerance = 1e-10)        # without the prior
  }
})

test_that("a penalised fit exists whatever the covariates separate", {
  S <- scale(X)
  fit <- function(...) dg_fit(S, ..., ridge = 0.04)
  for (f in list(fit(ifelse(X[, 1] > 0, 2L, 1L), 2), fit(ifelse(X[, 2] == 1, 1L, y2), 2),
                 fit(1L + (X[, 1] > -1) + (X[, 1] > 0) + (X[, 1] > 1), 4), fit(replace(rep(1L, n), 1, 2L), 2))) {
    expect_identical(f$status, 0L)
    expect_lt(max(abs(f$psi)), 40)
  }
  expect_identical(fit(ifelse(y4 == 2, 3L, y4), 4)$status, 1L)                 # but it needs all categories
})

test_that("the columns for the fit span the same space and keep the estimates", {
  Z <- standardised(cbind(a = X[, 1], b = X[, 2], c = X[, 1] + X[, 3] / 1000, d = X[, 3]))$Z
  b <- fit_basis(Z)
  expect_equal(b$B, sweep(Z %*% b$map, 2, b$shift, "+"), tolerance = 1e-8, ignore_attr = TRUE)
  expect_setequal(b$B[, 2], 0:1)
  expect_equal(b$B[, 1], Z[, 1], ignore_attr = TRUE)
  f <- dg_fit(b$B, y4, 4)
  expect_identical(f$status, 0L)
  # column c is nearly a, so that the slopes of the standardised columns are far above 25 without any separation
  ZX <- glm(y2 ~ X[, 1] + X[, 2] + X[, 3], family = gaussian)                  # only for its model matrix
  expect_equal(f$loglik, dg_fit(X, y4, 4)$loglik, tolerance = 1e-8)
  expect_identical(qr(cbind(model.matrix(ZX), b$B))$rank, 4L)
  # without columns that are nearly the same, only the coding of column b changes
  b <- fit_basis(Z[, 1:2])
  expect_equal(b$map, diag(c(1, diff(range(Z[, 2]))^-1)), ignore_attr = TRUE)
})
