# What deepgof() makes of fitted models and formulas: same model, same result; and which models it refuses.

set.seed(3)
n <- 160
d <- data.frame(x = rnorm(n, 50, 10), z = rnorm(n), g = factor(sample(letters[1:4], n, TRUE)), l = runif(n) < 0.3,
                w = sample(0:3, n, TRUE), o = runif(n))
d$y <- cut(0.04 * d$x + d$z + (d$g == "b") + rlogis(n), c(-Inf, 1.5, 3, 4, Inf), labels = c("no", "low", "mid", "high"), ordered_result = TRUE)
d$b <- as.integer(d$y > "low")
d$f <- factor(d$b, labels = c("neg", "pos"))
d$ord <- factor(d$g, ordered = TRUE)
test <- function(object, ..., quiet = TRUE) deepgof(object, ..., networks = "one", nsim = 19, seed = 1, quiet = quiet)
# glm(..., family = binomial), with `d` as the data if no others are given
logit <- function(...) {
  call <- match.call()
  call[[1]] <- quote(stats::glm)
  call$family <- quote(binomial)
  if (is.null(call$data)) call$data <- quote(d)
  eval.parent(call)
}
same <- function(a, b) {
  expect_equal(a$observed, b$observed, tolerance = 1e-4)
  expect_equal(a$scores, b$scores, tolerance = 1e-4)
  expect_equal(a$loglik, b$loglik, tolerance = 1e-8)
}

# ---------------------------------------------------------------- binary models
test_that("0/1, factor and logical responses, and glm() and formula, give the same result", {
  a <- test(logit(b ~ x + z + g + l))
  same(test(logit(f ~ x + z + g + l)), a)
  same(test(logit((b == 1) ~ x + z + g + l)), a)
  same(test(b ~ x + z + g + l, data = d), a)
  same(test(logit(b ~ x + z + g + l, model = FALSE)), a)
  same(with(d, test(b ~ x + z + g + l)), a)
  expect_identical(test(logit(f ~ x + z))$levels, c("neg", "pos"))
  expect_identical(a$columns, c("x", "z", "gb", "gc", "gd", "lTRUE"))
})

test_that("the coding of factors does not matter", {
  a <- test(logit(b ~ x + g + l))
  same(test(logit(b ~ x + ord + l)), a)                                # orthogonal polynomials in the fit
  same(test(logit(b ~ x + g + l, contrasts = list(g = "contr.sum"))), a)
  same(test(logit(b ~ g + x + l - 1)), test(logit(b ~ g + x + l)))      # no intercept, but the dummies add up to one
})

test_that("grouped data and count weights become one row per observation", {
  a <- data.frame(dose = rep(1:8, each = 2), sex = rep(c("f", "m"), 8), m = 10)
  a$r <- c(1, 0, 2, 2, 3, 1, 4, 5, 5, 6, 6, 5, 8, 7, 9, 9)
  long <- a[rep(1:16, each = 10), ]
  long$y <- unlist(Map(function(r, m) rep(1:0, c(r, m - r)), a$r, a$m))
  one <- test(logit(y ~ dose + sex, data = long))
  expect_identical(one$rows, 160L)
  same(test(logit(cbind(r, m - r) ~ dose + sex, data = a)), one)
  same(test(logit(r / m ~ dose + sex, data = a, weights = m)), one)
  same(test(cbind(r, m - r) ~ dose + sex, data = a), one)
  expect_message(test(cbind(r, m - r) ~ dose + sex, data = a, quiet = FALSE), "one row per trial: 16 rows became 160 rows")

  w <- test(logit(b ~ x + z, weights = w))
  expect_identical(w$rows, sum(d$w))
  expect_match(w$notes, "weights read as counts")
  same(w, test(b ~ x + z, data = d[rep(seq_len(n), d$w), ]))
  expect_error(test(suppressWarnings(logit(b ~ x + z, weights = o))), "weights are not whole numbers")
  big <- transform(a, r = 200 * r, m = 200 * m)
  expect_error(test(cbind(r, m - r) ~ dose + sex, data = big), "32,000 observations altogether.*stops at 20,000 rows")
})

test_that("an offset enters the linear predictor", {
  a <- test(b ~ x + z + offset(o), data = d)
  expect_match(a$notes, "offset is part of the linear predictor")
  g <- logit(b ~ x + z + offset(o))
  expect_equal(unname(a$slopes), unname(coef(g)[-1]), tolerance = 1e-5)
  same(test(g), a)
  same(test(logit(b ~ x + z, offset = o)), a)
  same(test(logit(b ~ x + z + offset(o / 2), offset = o / 2)), a)
  expect_gt(abs(a$observed - test(b ~ x + z, data = d)$observed), 1e-4)
  # shifted by a constant: another cut point, and nothing else
  b <- test(b ~ x + z + offset(o + 2), data = d)
  expect_equal(b$observed, a$observed, tolerance = 1e-4)
  expect_equal(b$cutpoints, a$cutpoints + 2, tolerance = 1e-5)
  same(test(b ~ x + z + offset(0 * o), data = d), test(b ~ x + z, data = d))
  # repeated with the rows
  w <- d[rep(seq_len(n), d$w), ]
  same(test(logit(b ~ x + offset(o), weights = w)), test(b ~ x + offset(o), data = w))
  expect_error(test(b ~ x + offset(1 / (o - o[3])), data = d), "offset has missing or infinite values")
})

test_that("missing values and useless columns are left out", {
  m <- d
  m$x[1:7] <- NA
  a <- test(d$b[-(1:7)] ~ x + z, data = d[-(1:7), ])
  same(test(b ~ x + z, data = m), a)
  same(test(logit(b ~ x + z, data = m)), a)
  same(test(logit(b ~ x + z, data = m, na.action = na.exclude)), a)
  expect_message(test(b ~ x + z, data = m, quiet = FALSE), "7 rows with missing values left out")
  expect_message(test(logit(b ~ x + z, data = m), quiet = FALSE), "7 rows with missing values left out")
  s <- test(b ~ x + z + k + q, data = transform(d, k = 2, q = 5 - 3 * x))
  expect_identical(s$columns, c("x", "z"))
  expect_match(s$notes, "left out: k, q")
})

# ---------------------------------------------------------------- ordinal models
test_that("polr() and a formula give the same result", {
  skip_if_not_installed("MASS")
  a <- test(y ~ x + z + g, data = d)
  same(test(MASS::polr(y ~ x + z + g, data = d)), a)
  expect_identical(a$levels, levels(d$y))
  expect_named(a$cutpoints, c("no|low", "low|mid", "mid|high"))
  p <- MASS::polr(y ~ x + z + g, data = d, control = list(reltol = 1e-12))
  expect_equal(unname(a$slopes), unname(coef(p)), tolerance = 1e-3)
  expect_equal(unname(a$cutpoints), unname(p$zeta), tolerance = 1e-3)
  same(test(MASS::polr(y ~ x + z, data = d, weights = w)), test(y ~ x + z, data = d[rep(seq_len(n), d$w), ]))
  expect_error(test(MASS::polr(y ~ x + z, data = d, method = "probit")), "link 'probit'")
  same(test(MASS::polr(y ~ x + offset(o), data = d)), test(y ~ x + offset(o), data = d))
  expect_match(test(MASS::polr(y ~ x, data = transform(d, x = replace(x, 3, NA))))$notes, "1 row with missing values")
})

test_that("clm() and a formula give the same result, and its extensions are refused", {
  skip_if_not_installed("ordinal")
  clm <- ordinal::clm
  same(test(clm(y ~ x + z + g, data = d)), test(y ~ x + z + g, data = d))
  expect_error(test(clm(y ~ x, data = d, link = "probit")), "link 'probit'")
  expect_error(test(clm(y ~ x, scale = ~ z, data = d)), "scale effects")
  expect_error(test(clm(y ~ x, nominal = ~ z, data = d)), "nominal effects")
  expect_error(test(clm(y ~ x, data = d, threshold = "equidistant")), "equidistant thresholds")
  same(test(clm(y ~ x + offset(o), data = d)), test(y ~ x + offset(o), data = d))
  expect_match(test(clm(y ~ x, data = transform(d, x = replace(x, 3, NA))))$notes, "1 row with missing values")
})

test_that("lrm() and a formula give the same result, and its extensions are refused", {
  skip_on_cran()
  skip_if_not_installed("rms")
  lrm <- rms::lrm
  same(test(lrm(y ~ x + z + g, d, x = TRUE, y = TRUE)), test(y ~ x + z + g, data = d))
  same(test(lrm(b ~ x + z, d, x = TRUE, y = TRUE)), test(b ~ x + z, data = d))
  expect_error(test(lrm(y ~ x, d)), "x = TRUE, y = TRUE")
  expect_error(test(lrm(b ~ x, d, x = TRUE, y = TRUE, penalty = 3)), "penalised")
  expect_error(test(lrm(b ~ x + offset(o), d, x = TRUE, y = TRUE)), "offset, which an object of lrm\\(\\) does not hold")
  expect_match(test(lrm(y ~ x, transform(d, x = replace(x, 3, NA)), x = TRUE, y = TRUE))$notes, "1 row with missing values")
  rcs <- rms::rcs
  spline <- lrm(y ~ rcs(x, 4) + z, d, x = TRUE, y = TRUE)
  expect_length(test(spline)$columns, 4)
  expect_identical(read_lrm(spline)$odd, "spline in x")
})

# ---------------------------------------------------------------- refusals
test_that("models that the test was not built for are refused", {
  expect_error(test(lm(x ~ z, d)), "class 'lm'")
  expect_error(test(d), "class 'data.frame'")
  expect_error(test(glm(w ~ x, poisson, d)), "family 'poisson'")
  expect_error(test(glm(b ~ x, quasibinomial, d)), "quasi-binomial")
  expect_error(test(glm(b ~ x, binomial("cloglog"), d)), "link 'cloglog'")
  expect_error(test(logit(b ~ x - 1)), "no intercept")
  expect_error(test(logit(b ~ 1)), "no covariates")
  expect_error(test(logit(b ~ x, y = FALSE)), "y = TRUE")
  expect_error(test(~ x, data = d), "no response")
  expect_error(test(g ~ x, data = d), "without an order")
  expect_error(test(as.integer(y) ~ x, data = d), "0 and 1 only")
  expect_error(test(factor(x, ordered = TRUE) ~ z, data = d), "160 categories, and deepgof\\(\\) takes at most 100")
  expect_error(test(rep(1, n) ~ z, data = d), "only one category")
  expect_error(test(b ~ g, data = d), "parameter for every combination")
  expect_error(test(b ~ I(x > 50) * l, data = d), "parameter for every combination")
  expect_error(test(b ~ ., data = cbind(b = d$b[1:12], as.data.frame(matrix(rnorm(144), 12)))), "too few rows")
  additive <- structure(logit(b ~ x), class = c("gam", "glm", "lm"))
  expect_error(test(additive), "smooth terms")
})

test_that("an object that is not at the maximum of the likelihood is refused", {
  early <- suppressWarnings(logit(b ~ x + z, control = list(maxit = 1)))
  expect_error(test(early), "not the maximum likelihood fit")
})

test_that("a model without maximum likelihood estimates gets a penalised fit, unless the user does not want it", {
  expect_error(test(I(x > 50) ~ x + z, data = d, penalised = FALSE), "estimates do not exist.*penalised = TRUE")
  expect_message(a <- test(I(x > 50) ~ x + z, data = d, quiet = FALSE), "penalised fit: normal prior.*estimates do not exist")
  expect_true(a$penalised)
  expect_gt(a$p.value, 0)
  expect_output(print(a), "penalised fit")
  expect_output(print(summary(a)), "Penalised fit, logit P")
  same(suppressWarnings(test(logit(x > 50 ~ x + z))), a)
  expect_false(test(b ~ x + z, data = d)$penalised)
  # on request, also where the other fit exists; then the prior matters little
  b <- test(y ~ x + z, data = d, penalised = TRUE)
  expect_true(b$penalised)
  expect_match(b$notes, "standardised covariates$")
  expect_equal(b$slopes, test(y ~ x + z, data = d)$slopes, tolerance = 0.02)
  expect_error(test(b ~ x, data = d, penalised = 5), "`penalised` must be")
})

# ---------------------------------------------------------------- many categories
test_that("neighbouring categories are merged into groups of equal size", {
  expect_identical(merged_categories(c(4, 9, 1), 5), 1:3)
  expect_identical(merged_categories(rep(10, 10), 5), rep(1:5, each = 2))
  expect_identical(merged_categories(c(50, 1, 1, 1, 1, 50), 3), c(1L, 2L, 2L, 2L, 2L, 3L))
  # against all ways to cut
  set.seed(6)
  for (K in 6:9) {
    size <- rpois(K, 8) + 1
    cuts <- combn(K - 1, 4)
    spread <- function(group) sum(tapply(size, group, sum)^2)
    all <- apply(cuts, 2, function(at) spread(findInterval(seq_len(K), at + 1)))
    expect_equal(spread(merged_categories(size, 5)), min(all))
  }
  expect_identical(merged_names(letters[1:6], c(1, 1, 2, 3, 3, 3)), c("a to b", "c", "d to f"))
})

test_that("more than five categories are merged after the fit", {
  d$many <- factor(findInterval(0.04 * d$x + d$z + rlogis(n), seq(-1, 5, length.out = 8)), ordered = TRUE)
  expect_message(a <- test(many ~ x + z, data = d, quiet = FALSE), "9 categories were merged after the fit: ")
  expect_length(a$merged, 5)
  expect_length(a$cutpoints, 8)
  expect_identical(a$levels, levels(d$many))
  expect_output(print(a), "proportional-odds model with 9 categories")
  expect_null(test(y ~ x, data = d)$merged)
  s <- misfit_shape(a, "x")
  expect_identical(nlevels(s$cut), 4L)
  skip_if_not_installed("MASS")
  p <- MASS::polr(many ~ x + z, data = d)
  same(test(p), a)
  expect_equal(unname(a$slopes), unname(coef(p)), tolerance = 1e-3)
})

test_that("bad arguments are refused", {
  expect_error(deepgof(b ~ x, data = d, sequental = TRUE), "unused argument: sequental")
  expect_error(deepgof(b ~ x, data = d, nsim = 10), "`nsim` must be")
  expect_error(deepgof(b ~ x, data = d, nsim = 99.5), "`nsim` must be")
  expect_error(deepgof(b ~ x, data = d, nsim = 1e8), "`nsim` must be")
  expect_error(deepgof(b ~ x, data = d, method = "bootstrap"), "draws")
  expect_error(deepgof(b ~ x, data = d, seed = -1), "`seed` must be")
  expect_error(deepgof(b ~ x, data = d, seed = 1:2), "`seed` must be")
  expect_error(deepgof(b ~ x, data = d, cores = 0), "`cores` must be")
  expect_error(deepgof(b ~ x, data = d, sequential = NA), "`sequential` must be")
  expect_error(deepgof(b ~ x, data = d, sequential = TRUE), "early stopping is for method = \"refit\"")
  expect_error(deepgof(b ~ x, data = d, method = "refit", sequential = TRUE, h = 0), "`h` must be")
  expect_error(deepgof(b ~ x, data = d, quiet = "no"), "`quiet` must be")
  expect_error(deepgof(b ~ x, data = d, leverage = NA), "`leverage` must be")
  skip_if_not("eqnet_v3" %in% names(weight_files()))
  expect_error(deepgof(b ~ x, data = d, leverage = TRUE, version = "eqnet_v3"), "`leverage` has no meaning")
  expect_error(deepgof(b ~ x, data = d, networks = "two"), "five")
  expect_error(deepgof(b ~ x, data = d, version = "v9"), "`version` must be")
})

# ---------------------------------------------------------------- outside the training range
outside <- function(code, text) {
  expect_warning(r <- code, text, class = "deepgof_range")
  expect_gt(r$p.value, 0)
  expect_match(r$outside, text, all = FALSE)
}

test_that("data far from the training data give a warning and a result", {
  many <- function(n, p) cbind(b = d$b[1:n], as.data.frame(matrix(rnorm(n * p), n)))
  outside(test(b ~ x, data = d[1:40, ]), "40 rows, trained with 100 to 800")
  outside(test(b ~ ., data = many(150, 16)), "16 covariate columns, trained with at most 10 at this number of rows")
  rare <- factor(ifelse(d$x > 66, "c", ifelse(d$z > 0, "b", "a")), ordered = TRUE)
  outside(test(rare ~ o + l, data = d), "of the rows")
  expect_no_warning(test(b ~ ., data = many(150, 15)))
  expect_no_warning(test(b ~ log(x) + z + g, data = d))
  expect_warning(expect_length(test(b ~ ., data = many(160, 30))$columns, 30), "30 covariate columns", class = "deepgof_range")
  expect_error(test(b ~ ., data = many(160, 31)), "31 covariate columns, and deepgof\\(\\) takes at most 30.*trained with at most 15")
})

test_that("interactions and polynomials are part of the model", {
  expect_no_warning(a <- test(logit(b ~ x * z)))
  expect_identical(a$columns, c("x", "z", "x:z"))
  expect_no_warning(a <- test(logit(b ~ poly(x, 2) + z)))
  same(a, test(logit(b ~ poly(x, 2, raw = FALSE) + z)))
})

test_that("versions for main effects only warn about other models", {
  strict <- get_model()
  strict$main_only <- TRUE
  strict$warn_rows <- strict$rows
  strict$warn_columns <- strict$columns
  with_version("strict", strict, {
    test <- function(...) deepgof(..., networks = "one", nsim = 19, seed = 1, version = "strict")
    outside(test(logit(b ~ x * z)), "not only main effects: x:z")
    outside(test(logit(b ~ poly(x, 2) + z)), "not only main effects: poly")
    outside(test(b ~ x + I(x^2) + z, data = d), "x in more than one term")
    outside(test(b ~ x + I(x + z / 1e4), data = d), "almost the same")
    outside(test(b ~ x, data = d[1:90, ]), "90 rows, trained with 100 to 800")
    outside(test(b ~ ., data = cbind(b = d$b[1:100], as.data.frame(matrix(rnorm(900), 100)))), "9 covariate columns, trained with at most 8")
    expect_no_warning(test(b ~ log(x) + z + g, data = d))
  })
})
