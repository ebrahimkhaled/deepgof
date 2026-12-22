# Philox4x32-10 in plain R. A 32-bit word is a double here, and products are put together from halves of 16 bits.
philox <- function(ctr, key) {
  mul <- function(a, b) {
    high <- (a %/% 65536) * b
    low <- (high %% 65536) * 65536 + (a %% 65536) * b
    c(high %/% 65536 + low %/% 2^32, low %% 2^32)
  }
  xor <- function(a, b) bitwXor(a %/% 65536, b %/% 65536) * 65536 + bitwXor(a %% 65536, b %% 65536)
  for (r in 1:10) {
    p <- mul(0xD2511F53, ctr[1]); q <- mul(0xCD9E8D57, ctr[3])
    ctr <- c(xor(xor(q[1], ctr[2]), key[1]), q[2], xor(xor(p[1], ctr[4]), key[2]), p[2])
    key <- (key + c(0x9E3779B9, 0xBB67AE85)) %% 2^32
  }
  ctr
}

test_that("the generator in R gives the published test vectors", {
  expect_equal(philox(c(0, 0, 0, 0), c(0, 0)), c(0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8))
  all <- 2^32 - 1
  expect_equal(philox(rep(all, 4), rep(all, 2)), c(0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd))
  expect_equal(philox(c(0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), c(0xa4093822, 0x299f31d0)),
               c(0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1))
})

test_that("the uniform numbers are those of Philox4x32-10", {
  expected <- function(seed, kind, refit, attempt, n) {
    u <- vapply(seq_len(ceiling(n / 2)) - 1, function(i) {
      x <- philox(c(i, refit, attempt, kind), c(seed, 0x64676F66))
      ((x[c(1, 3)] %/% 32) * 67108864 + x[c(2, 4)] %/% 64) / 2^53
    }, numeric(2))
    c(u)[seq_len(n)]
  }
  expect_equal(dg_uniforms(1, 0, 1, 0, 7), expected(1, 0, 1, 0, 7), tolerance = 1e-12)
  expect_equal(dg_uniforms(2147483647, 1, 199, 5, 4), expected(2147483647, 1, 199, 5, 4), tolerance = 1e-12)
})

test_that("uniform numbers look uniform, and streams differ", {
  u <- dg_uniforms(5, 0, 1, 0, 20000)
  expect_true(all(u >= 0 & u < 1))
  expect_gt(ks.test(u, "punif")$p.value, 1e-4)
  expect_lt(abs(cor(u[-1], u[-20000])), 0.03)
  other <- list(dg_uniforms(6, 0, 1, 0, 20000), dg_uniforms(5, 1, 1, 0, 20000), dg_uniforms(5, 0, 2, 0, 20000), dg_uniforms(5, 0, 1, 1, 20000))
  for (v in other) expect_lt(abs(cor(u, v)), 0.03)
  expect_identical(dg_uniforms(5, 0, 1, 0, 11), u[1:11])
})

test_that("the normal quantile function is that of R", {
  p <- c(1e-300, 1e-20, 1e-10, 1e-5, 0.01, 0.074, 0.076, 0.3, 0.5, 0.7, 0.924, 0.926, 0.99, 1 - 1e-5, 1 - 1e-10)
  expect_equal(dg_qnorm(p), qnorm(p), tolerance = 1e-10)
})
