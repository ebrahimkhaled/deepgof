# The p-value: what is drawn, how the scores are ranked, and what does not change the result.

set.seed(11)
n <- 120
d <- data.frame(x = rnorm(n, 20, 4), z = rnorm(n), g = factor(sample(c("a", "b", "c"), n, TRUE)))
d$y <- cut(0.2 * d$x + d$z^2 + rlogis(n), c(-Inf, 3, 5, Inf), labels = c("low", "mid", "high"), ordered_result = TRUE)
d$b <- as.integer(d$y == "high")
d$o <- d$x / 10
d$many <- factor(findInterval(0.2 * d$x + d$z + rlogis(n), 0:7), ordered = TRUE)
test <- function(..., networks = "one", nsim = 19, seed = 1) deepgof(..., data = d, networks = networks, nsim = nsim, seed = seed)

# The whole test once more, in R, from the compiled pieces that are tested on their own. `version` holds networks that do not
# read the response.
by_hand <- function(formula, method, nsim, seed, version = NULL, networks = 1:5, leverage = get_model(version)$leverage, penalised = NULL) {
  model <- get_model(version)
  p <- prepare(read_formula(formula, d), model, penalised)
  groups <- max(p$group)
  # The fit of all categories, with the cut points of the merged ones: the one between two groups is the last of the groups before,
  # whatever categories are empty. NULL if there is no fit.
  fit <- function(y) {
    left <- sort(unique(y))
    if (length(unique(p$group[left])) < groups) return(NULL)
    f <- dg_fit(p$basis$B, match(y, left), length(left), offset = p$offset, ridge = p$ridge)
    if (f$status != 0) return(NULL)
    at <- vapply(seq_len(groups - 1), function(g) sum(p$group[left] <= g), 0L)
    list(psi = c(f$psi[at], f$psi[-seq_len(length(left) - 1)]), prob = f$prob)
  }
  first <- fit(p$y)
  cum <- t(apply(first$prob, 1, cumsum))[, -p$K, drop = FALSE]
  draw <- function(i, attempt) 1L + as.integer(rowSums(dg_uniforms(seed, 0, i, attempt, n) > cum))
  # Scores (first row) and log Bayes factors of the places for the outcome vectors Y at one fit. With Bayes factors every network
  # counts by its own weight, and the scores are divided by the sum of the weights at the observed fit, `all`.
  results <- function(Y, psi, all = NULL) {
    each <- lapply(networks, function(k) {
      r <- dg_outcomes(model$ptr, k, p$seen, p$basis$B, groups, matrix(p$group[Y], n), psi, 0, leverage, p$offset, p$ridge)
      q <- r$factors[place_kinds]
      weight <- unlist(lapply(q[vapply(q, function(f) length(f$log_bf) > 0, NA)], function(f) apply(f$log_weight, 1, log_sum_exp)))
      list(value = rbind(r$score, r$place), weight = matrix(c(0, weight) + r$total, 1 + nrow(r$place), ncol(Y)))
    })
    value <- simplify2array(lapply(each, `[[`, "value"))
    if (!model$average_exp) return(apply(value, 1:2, mean))
    weight <- simplify2array(lapply(each, `[[`, "weight"))
    sums <- apply(weight, 1:2, log_sum_exp)
    if (!is.null(all)) sums[1, ] <- all
    structure(apply(value + weight, 1:2, log_sum_exp) - sums, all = sums[1, 1])
  }
  out <- if (method == "draws") {
    results(cbind(p$y, vapply(seq_len(nsim), draw, p$y, attempt = 0)), first$psi)
  } else {
    observed <- results(cbind(p$y), first$psi)
    cbind(observed, vapply(seq_len(nsim), function(i) {
      for (attempt in 0:5) {
        y <- draw(i, attempt)
        own <- fit(y)
        if (!is.null(own)) return(results(cbind(y), own$psi, attr(observed, "all"))[, 1])
      }
      rep(NA_real_, nrow(observed))
    }, numeric(nrow(observed))))
  }
  list(observed = out[1, 1], scores = out[1, -1], place = out[-1, 1], others = out[-1, -1])
}

expect_same_test <- function(r, h) {
  nsim <- length(h$scores)
  expect_equal(r$observed, h$observed, tolerance = 1e-5)
  expect_equal(r$scores, h$scores, tolerance = 1e-5)
  expect_equal(r$p.value, (1 + sum(h$scores >= h$observed - 1e-12)) / (nsim + 1))
  at <- r$places$kind %in% place_kinds
  expect_equal(r$places$log_bf[at], h$place, tolerance = 1e-5)
  expect_equal(r$places$p.value[at], (1 + rowSums(h$others >= h$place - 1e-12)) / (nsim + 1))
  top <- apply(h$others, 2, max)
  expect_equal(r$largest, top, tolerance = 1e-5)
  expect_equal(r$places$p.adjusted[at], vapply(h$place, function(b) (1 + sum(top >= b - 1e-12)) / (nsim + 1), 0))
  expect_true(all(is.na(r$places$p.value[!at])))
}

test_that("draws at the fit are scored as the help page says", {
  for (f in c(y ~ x + z + g, b ~ x + z + I(z^2)))
    expect_same_test(test(f, networks = "five", nsim = 60, seed = 7), by_hand(f, "draws", 60, 7))
})

test_that("refits are scored as the help page says", {
  for (f in c(y ~ x + z + g, b ~ x + z + I(z^2)))
    expect_same_test(test(f, networks = "five", method = "refit", nsim = 25, seed = 7), by_hand(f, "refit", 25, 7))
})

test_that("the factor for the observed response can be switched on and off", {
  on <- test(y ~ x + z + g, leverage = TRUE)
  off <- test(y ~ x + z + g, leverage = FALSE)
  expect_identical(on$scores, off$scores)                 # it is not for responses drawn at the fit
  expect_gt(abs(on$observed - off$observed), 1e-4)
  expect_identical(test(y ~ x + z + g)[c("observed", "leverage")], (if (get_model()$leverage) on else off)[c("observed", "leverage")])
  for (method in c("draws", "refit")) for (leverage in c(TRUE, FALSE))
    expect_same_test(test(y ~ x + z + g, method = method, leverage = leverage, seed = 5),
                     by_hand(y ~ x + z + g, method, 19, 5, networks = 1, leverage = leverage))
})

test_that("the factor is the root of one minus the mean leverage of a row", {
  p <- prepare(read_formula(b ~ x + z + g, d), get_model())
  leverage <- function(y, K, ...) {
    psi <- dg_fit(p$seen, y, K, ...)$psi
    1 - dg_outcomes(get_model()$ptr, 1, p$seen, p$seen, K, cbind(y), psi, leverage = TRUE, ...)$shrink^2
  }
  expect_equal(leverage(p$y, 2), unname(hatvalues(glm(b ~ x + z + g, binomial, d))), tolerance = 1e-5)
  for (K in 3:5) {
    u <- d$z + rlogis(n)
    expect_equal(sum(leverage(1L + findInterval(u, quantile(u, seq_len(K - 1) / K)), K)), (K - 1 + 4) / (K - 1), tolerance = 1e-8)
  }
  expect_lt(sum(leverage(p$y, 2, ridge = 0.04)), sum(leverage(p$y, 2)))           # a penalised fit follows the response less
})

test_that("offsets, penalised fits and merged categories go through draws and refits", {
  expect_gt(nlevels(d$many), 5)
  for (method in c("draws", "refit")) {
    expect_same_test(test(y ~ z + g + offset(o), method = method), by_hand(y ~ z + g + offset(o), method, 19, 1, networks = 1))
    expect_same_test(test(y ~ x + z, method = method, penalised = TRUE), by_hand(y ~ x + z, method, 19, 1, networks = 1, penalised = TRUE))
    expect_same_test(test(many ~ x + z, method = method), by_hand(many ~ x + z, method, 19, 1, networks = 1))
  }
  # a separated response has a penalised fit, and so do the responses drawn from it
  r <- test(I(z > 0) ~ z + g, method = "refit", leverage = TRUE)
  expect_true(r$penalised)
  expect_same_test(r, by_hand(I(z > 0) ~ z + g, "refit", 19, 1, networks = 1, leverage = TRUE))
})

test_that("networks can be averaged on the scale of their scores and of their Bayes factors", {
  bytes <- readBin(weight_files()[[default_version]], "raw", 3e7)
  now <- if (get_model()$average_exp) "combine: lme" else "combine: mean"
  other <- setdiff(c("combine: lme", "combine: mean"), now)
  at <- grepRaw(now, bytes, fixed = TRUE)
  file <- tempfile()
  on.exit(unlink(file))
  writeBin(c(bytes[seq_len(at - 1)], charToRaw(other), bytes[-seq_len(at - 1 + nchar(now))]), file)
  with_version("other", read_model(file), {
    expect_identical(get_model("other")$average_exp, !get_model()$average_exp)
    expect_same_test(test(y ~ x + z, networks = "five", nsim = 30, version = "other"), by_hand(y ~ x + z, "draws", 30, 1, "other"))
    r <- test(y ~ x + z, networks = "five", method = "refit", nsim = 19, version = "other")
    expect_same_test(r, by_hand(y ~ x + z, "refit", 19, 1, "other"))
    expect_equal(sum(r$places$share), 1)
  })
})

test_that("networks that read the response are scored with refits and their own uniform numbers", {
  with_version("rand", "bfnet_rand", {
    r <- test(y ~ x + z, nsim = 19, version = "rand")
    expect_identical(r$simulation, "refit")
    p <- prepare(read_formula(y ~ x + z, d), get_model("rand"))
    fit <- dg_fit(p$seen, p$y, 3)
    score <- dg_score(get_model("rand")$ptr, 1, p$seen, 3, cbind(p$y), cbind(fit$psi), cbind(dg_uniforms(1, 1, 0, 0, n)), FALSE)
    expect_equal(r$observed, c(score), tolerance = 1e-5)
    expect_error(test(y ~ x + z, version = "rand", method = "draws"), "use method = \"refit\"")
  })
})

test_that("the networks can see other columns than those of the model", {
  # no function of the package does this yet, but the compiled code is ready for it
  m <- get_model()
  p <- prepare(read_formula(b ~ x + z, d), m)
  more <- fit_basis(standardised(cbind(d$x, d$z, d$x^2, d$z^2, d$x * d$z))$Z)
  r <- dg_run(m$ptr, 1L, p$seen, more$B, numeric(), p$y, 1:2, 0, m$leverage, FALSE, 40, 3, 0, 1)
  expect_identical(r$status, 0L)
  expect_length(r$psi, 6)
  expect_length(r$place, sum(test(b ~ x + z)$places$kind %in% place_kinds))
  prob <- dg_fit(more$B, p$y, 2)$prob[, 1]
  Y <- cbind(p$y, vapply(1:40, function(i) 1L + (dg_uniforms(3, 0, i, 0, n) > prob), p$y))
  expect_equal(r$scores, dg_outcomes(m$ptr, 1, p$seen, more$B, 2, Y, r$psi, 0, m$leverage)$score, tolerance = 1e-8)
  # what the model contains is taken out: the squares are no misfit now
  expect_lt(r$place[2], test(b ~ x + z)$places$log_bf[2])
})

test_that("draws may take steps towards their own fit before they are scored", {
  m <- labelled("d63_pure:1")$model
  p <- prepare(read_formula(y ~ x + z, d), m)
  fit <- dg_fit(p$seen, p$y, 3)
  cum <- t(apply(fit$prob, 1, cumsum))[, 1:2]
  Y <- vapply(1:30, function(i) 1L + as.integer(rowSums(dg_uniforms(1, 0, i, 0, n) > cum)), p$y)
  score <- function(steps) dg_outcomes(m$ptr, 1, p$seen, p$seen, 3, cbind(p$y, Y), fit$psi, steps)$score
  expect_equal(score(2)[1], score(0)[1])                  # the observed response is at its fit already
  expect_gt(max(abs(score(1) - score(0))), 0.01)
  expect_lt(max(abs(score(16) - score(15))), 1e-4)        # the steps settle down
})

# ---------------------------------------------------------------- what does not matter
test_that("the result does not depend on the number of threads, and more draws extend fewer", {
  for (method in c("draws", "refit")) {
    a <- test(y ~ x + z + g, networks = "five", method = method, nsim = 30)
    b <- test(y ~ x + z + g, networks = "five", method = method, nsim = 30, cores = 2)
    same <- setdiff(names(a), "call")
    expect_identical(a[same], b[same])
    expect_identical(test(y ~ x + z + g, networks = "five", method = method, nsim = 20)$scores, a$scores[1:20])
    expect_false(isTRUE(all.equal(test(y ~ x + z + g, networks = "five", method = method, nsim = 30, seed = 2)$scores, a$scores)))
  }
})

test_that("many draws are worked on in several passes with the same result", {
  skip_on_cran()
  wide <- cbind(d["b"], as.data.frame(matrix(rnorm(40 * n), n)))
  run <- function(nsim) suppressWarnings(deepgof(b ~ ., data = wide[1:15], networks = "one", nsim = nsim, seed = 1))
  a <- run(9000); b <- run(150)
  expect_length(a$scores, 9000)
  expect_equal(a$scores[1:150], b$scores, tolerance = 1e-12)
  expect_equal(a$places$log_bf, b$places$log_bf, tolerance = 1e-12)
  p <- a$places$p.value[!is.na(a$places$p.value)]
  expect_true(all(p >= 1 / 9001 & p <= 1))
  expect_length(a$largest, 9000)
})

test_that("responses that are scored together have the same scores as each one alone", {
  # 139 rows end in the middle of a block, and 300 responses are enough for tables of sums over several rows
  set.seed(8)
  X <- cbind(rnorm(139), rbinom(139, 1, 0.4), rexp(139))
  for (K in 2:5) for (l in c(paste0(default_version, ":1"), "bfnet_wide:1", "bfnet_signed:1", "bfnet_three:1")) {
    net <- labelled(l)
    Y <- matrix(sample.int(K, 139 * 300, TRUE), 139)
    Y[seq_len(K), ] <- seq_len(K)
    psi <- dg_fit(X, Y[, 1], K)$psi
    score <- function(j) dg_outcomes(net$ptr, net$network, X, X, K, Y[, j, drop = FALSE], psi)[c("score", "place")]
    all <- score(1:300)
    for (j in c(1, 66, 300)) expect_equal(lapply(all, function(a) if (is.matrix(a)) a[, j, drop = FALSE] else a[j]), score(j), tolerance = 1e-11)
  }
})

test_that("the units of the covariates do not matter", {
  a <- test(b ~ x + z)
  b <- test(b ~ I(1000 * x - 7) + z)
  expect_equal(b$scores, a$scores, tolerance = 1e-5)
  expect_equal(b$observed, a$observed, tolerance = 1e-5)
  expect_equal(unname(b$slopes), unname(a$slopes) / c(1000, 1), tolerance = 1e-7)
})

test_that("the random numbers of R are left alone when a seed is given", {
  set.seed(9)
  old <- .Random.seed
  test(b ~ x, seed = 3)
  test(b ~ x, seed = 3, method = "refit")
  expect_identical(.Random.seed, old)
})

test_that("without a seed the result follows set.seed()", {
  run <- function() deepgof(b ~ x, data = d, networks = "one", nsim = 19)
  set.seed(9); a <- run()
  set.seed(9); b <- run()
  c <- run()
  expect_identical(a$scores, b$scores)
  expect_false(a$seed == c$seed)
  expect_identical(test(b ~ x, seed = a$seed)$scores, a$scores)
})

test_that("responses that cannot be told apart have equal scores", {
  # many rows with the same covariates: exchanging their outcomes must not change a score by more than the tolerance for ties
  set.seed(5)
  X <- cbind(rep(0:4, 24), rep(0:1, each = 60))
  y <- 1L + rbinom(120, 1, plogis(-1 + X[, 1] / 2))
  Y <- cbind(y, replicate(7, { for (v in split(1:120, X %*% c(1, 10))) y[v] <- y[v][sample.int(length(v))]; y }))
  fit <- dg_fit(X, y, 2)
  m <- get_model()
  s <- dg_outcomes(m$ptr, 1, X, X, 2, Y, fit$psi)
  expect_equal(s$score, rep(s$score[1], 8), tolerance = 1e-9)
  expect_lt(diff(range(s$place - s$place[, 1])), 1e-9)
})

# ---------------------------------------------------------------- early stopping
test_that("early stopping uses the same refits and gives h / l", {
  full <- test(y ~ x + g, method = "refit", nsim = 99)
  early <- test(y ~ x + g, method = "refit", nsim = 99, sequential = TRUE, h = 5)
  above <- cumsum(full$scores >= full$observed - 1e-12)
  expect_gte(max(above), 5)
  l <- which(above == 5)[1]
  expect_true(early$stopped)
  expect_identical(early$scores, full$scores[seq_len(l)])
  expect_equal(early$p.value, 5 / l)
  expect_true(all(is.na(early$places$p.value) & is.na(early$places$p.adjusted)))
  expect_equal(early$places$log_bf, full$places$log_bf)
  expect_identical(test(y ~ x + g, method = "refit", nsim = 99, sequential = TRUE, h = 5, cores = 2)$scores, early$scores)
  # a run that does not stop has the usual p-value
  late <- test(y ~ x + g, method = "refit", nsim = 99, sequential = TRUE, h = 99)
  expect_false(late$stopped)
  expect_identical(late$p.value, full$p.value)
  expect_identical(late$places, full$places)
  expect_false(full$stopped)
})

# ---------------------------------------------------------------- does it work?
test_that("a wrong model is found, and the true one is not", {
  set.seed(1)
  m <- data.frame(x = rnorm(300), z = rnorm(300))
  m$y <- rbinom(300, 1, plogis(1.5 * m$x^2 - 1))
  for (method in c("draws", "refit")) {
    wrong <- deepgof(y ~ x + z, data = m, method = method, nsim = 99, seed = 1)
    expect_equal(wrong$p.value, 0.01)
    expect_equal(wrong$places$p.adjusted[1], 0.01)
    expect_gt(deepgof(y ~ x + I(x^2) + z, data = m, method = method, nsim = 99, seed = 1)$p.value, 0.05)
  }
})

test_that("refits that fail are drawn again, counted and reported", {
  set.seed(2)
  s <- data.frame(x = rnorm(60), g = rep(0:1, c(54, 6)))
  s$y <- c(rbinom(54, 1, 0.5), 1, 1, 1, 1, 1, 0)                        # often a group with one outcome only
  w <- NULL
  r <- withCallingHandlers(deepgof(y ~ x + g, data = s, networks = "one", method = "refit", nsim = 49, seed = 1),
                           warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") })
  expect_match(w, "could not be fitted", all = FALSE)
  expect_gt(r$redrawn, 5)
  expect_identical(r$used + r$failed, 49L)
  expect_identical(sum(is.na(r$scores)), r$failed)
  expect_identical(length(r$largest), r$used)
  expect_equal(r$p.value, (1 + sum(r$scores >= r$observed, na.rm = TRUE)) / (1 + r$used))
  expect_output(print(r), "simulated responses drawn again because the model")
  # draws need no fit
  expect_identical(deepgof(y ~ x + g, data = s, networks = "one", nsim = 49, seed = 1)$redrawn, 0L)
})
