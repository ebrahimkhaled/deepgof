# The compiled networks must give the results of PyTorch. The fixtures come from data-raw/make_fixtures.py. They hold results in
# single precision, as the networks run in the simulations, and in double precision.

expect_close <- function(x, y, tolerance, what) expect_lt(max(0, abs(x - y) / pmax(1, abs(y))), tolerance, label = what)

# The references come from the weights as they were trained. Some files store them in 16 bits, which moves a score by up to 0.001.
more <- function(net) if (net$model$rounded) 10 else 1

# observed fits and refits of a few data sets, every fit on its own
expect_scores <- function(sets) {
  for (s in sets) for (l in colnames(s$single)) {
    net <- labelled(l)
    score <- dg_score(net$ptr, net$network, s$X, s$K, s$Y, s$psi, s$u, net$model$leverage)[, 1]
    expect_close(score, s$double[, l], 1e-4 * more(net), paste("score of", l, "on", s$name))
    expect_close(score, s$single[, l], 2e-4 * more(net), paste("score of", l, "on", s$name))
  }
}

expect_fits <- function(sets) {
  for (s in sets) for (i in seq_len(s$m)) {
    f <- dg_fit(s$X, s$Y[, i], s$K, if (i > 1) s$psi[, 1])
    expect_identical(f$status, 0L)
    expect_close(f$psi, s$psi[, i], 1e-6, paste("estimates of fit", i, "on", s$name))
  }
}

# many outcome vectors at one fit: the scores, the parts of the first score, and the places
expect_draws <- function(sets) {
  for (s in sets) for (l in names(s$nets)) {
    net <- labelled(l)
    r <- dg_outcomes(net$ptr, net$network, s$X, s$basis, s$K, s$Y, s$psi, s$steps, net$model$leverage)
    ref <- s$nets[[l]]
    what <- paste(l, "on", s$name)
    expect_close(r$score, ref$double, 1e-4 * more(net), paste("score of", what))
    expect_close(r$score, ref$single, 2e-4 * more(net), paste("score of", what))
    expect_close(r$total, ref$total, 1e-4 * more(net), paste("weight of", what))
    expect_identical(dim(r$place), dim(ref$place))
    expect_close(r$place, ref$place, 1e-4 * more(net), paste("places of", what))
    for (k in names(ref$log_bf)) for (part in c("log_bf", "log_weight")) {
      expect_identical(dim(r$factors[[k]][[part]]), dim(ref[[part]][[k]]))
      expect_close(r$factors[[k]][[part]], ref[[part]][[k]], 1e-4 * more(net), paste(part, k, "of", what))
    }
  }
}

small <- read_sets(fixture("sets_small.bin.gz"))

test_that("scores and fits agree with the reference on a few data sets", {
  expect_scores(small)
  expect_fits(small)
})

test_that("many outcome vectors at one fit agree with the reference on a few data sets", {
  draws <- read_draws(fixture("draws_small.bin.gz"), small)
  expect_true(any(vapply(draws, function(s) ncol(s$basis) > ncol(s$X), NA)))      # columns of the model that the networks do not see
  expect_draws(draws)
})

test_that("everything agrees with the reference for 100 to 800 rows, 2 to 5 categories and 1 to 15 columns", {
  skip_on_cran()
  sets <- read_sets(fixture("sets_large.bin.gz"))
  expect_setequal(vapply(sets, `[[`, 0L, "K"), 2:5)
  expect_equal(range(vapply(sets, `[[`, 0L, "p")), c(1, 15))
  expect_equal(range(vapply(sets, `[[`, 0L, "n")), c(100, 800))
  expect_scores(sets)
  expect_fits(sets)
  draws <- read_draws(fixture("draws_large.bin.gz"), sets)
  expect_setequal(vapply(draws, `[[`, 0L, "steps"), 0:2)
  expect_draws(draws)
})

test_that("the estimated misfit agrees with its definition", {
  names(small) <- vapply(small, `[[`, "", "name")
  for (r in read_shapes(fixture("shapes.bin.gz"))) {
    s <- small[[r$set]]
    net <- labelled(r$label)
    v <- dg_shape(net$ptr, net$network, s$X, s$X, numeric(), s$Y[, 1], s$K, s$psi[, 1], r$place, 0, net$model$leverage)
    at <- rep(seq_len(s$n) %% 4 == 1, s$K - 1)
    for (k in c("mean", "variance"))
      expect_close(v[[k]][at], c(r[[k]]), 1e-4 * more(net), paste(k, "at place", r$place, "of", r$label, "on", r$set))
  }
})

test_that("the test networks switch every option on and off", {
  config <- vapply(sub("\\.bin$", "", list.files(test_path("fixtures"), pattern = "^bfnet_.*\\.bin$")),
                   function(f) labelled(paste0(f, ":1"))$model$config, get_model()$config)
  off <- rownames(config)[apply(config == 0, 1, any)]
  expect_setequal(off, c("h0", "h2", "h3", "hq", "hv", "joint", "psi", "mean", "nodes", "nodes2", "sym", "pw", "pure", "cut", "eq", "lev"))
  expect_true(all(apply(config > 0, 1, any)))
  expect_setequal(config["mean", ], 0:2)
})

test_that("a score does not depend on the order of rows and columns or on the units of a covariate", {
  s <- small[[4]]
  J <- s$K - 1
  rows <- rev(seq_len(s$n)); cols <- c(2:s$p, 1)
  psi <- rbind(s$psi[seq_len(J), ] + rep(3 / 10 * colSums(s$psi[-seq_len(J), ]), each = J), s$psi[J + cols, ] / 10)
  for (l in colnames(s$single)) {
    net <- labelled(l)
    old <- dg_score(net$ptr, net$network, s$X, s$K, s$Y, s$psi, s$u, net$model$leverage)
    new <- dg_score(net$ptr, net$network, s$X[rows, cols] * 10 + 3, s$K, s$Y[rows, ], psi, s$u[rows, ], net$model$leverage)
    expect_equal(new, old, tolerance = 1e-5, label = l)
  }
})
