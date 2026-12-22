# The weight files and the table of versions.

test_that("the versions are listed with their training range and checksum", {
  v <- deepgof_versions()
  expect_s3_class(v, "data.frame")
  expect_identical(v$version[v$default], default_version)
  expect_identical(v$version, names(weight_files()))
  expect_true(all(v$networks >= 1 & v$weights > 0 & v$min_rows < v$max_rows & v$max_columns >= 1))
  expect_true(all(v$architecture %in% c("bfnet", "eqnet") & v$models %in% c("any", "main effects")))
  expect_identical(v$method == "refit", v$architecture == "eqnet")
  expect_match(v$sha256, "^[0-9a-f]{64}$")
  for (name in v$version) expect_identical(get_model(name)$version, name)
})

test_that("the weights of a released version never change", {
  skip_if_not("eqnet_v3" %in% names(weight_files()))
  expect_identical(get_model("eqnet_v3")$sha256, "8982c2b3c35084a7321abbcd58f9a3a8e6f13ed7404c322568a285aec85b58f7")
  skip_if_not("bfnet_v1" %in% names(weight_files()))
  expect_identical(get_model("bfnet_v1")$sha256, "fbc9e70c403cec65d8f21d638735e37d7bb40eaf681eb07c623b9918f89061f7")
})

test_that("the largest number of columns grows with the number of rows", {
  table <- data.frame(rows = c(100, 200, 400, 800), columns = c(8, 12, 15, 15))
  expect_equal(columns_at(table, c(50, 100, 150, 200, 400, 800, 5000)), c(8, 8, 10, 12, 15, 15, 15))
})

test_that("the options of a version are read from its file", {
  m <- labelled("bfnet_corr:1")$model
  expect_identical(m$config[c("hidden", "h1", "r1", "hq", "mean", "pw")], c(hidden = 8L, h1 = 3L, r1 = 2L, hq = 2L, mean = 2L, pw = 1L))
  expect_true(m$bayes && m$draws)
  expect_false(m$average_exp || m$leverage)
  three <- labelled("bfnet_three:1")$model
  expect_identical(three$config[c("h3", "r3", "lev")], c(h3 = 2L, r3 = 3L, lev = 1L))
  expect_true(three$leverage)
  expect_identical(m$warn_rows, c(50L, 5000L))
  expect_identical(m$columns, data.frame(rows = c(100L, 200L, 400L, 800L), columns = c(8L, 12L, 15L, 15L)))
  expect_false(labelled("bfnet_rand:1")$model$draws)
})

test_that("an unknown version is refused", {
  expect_error(get_model("v0"), "must be one of")
  expect_error(get_model(3), "must be one of")
  expect_error(get_model(rep(default_version, 2)), "must be one of")
})

test_that("a damaged weight file is not used", {
  bytes <- function(name) readBin(fixture(name), "raw", file.size(fixture(name)))
  good <- bytes("bfnet_bare.bin")
  text <- function(from, to, file = good) {
    at <- grepRaw(from, file, fixed = TRUE)
    c(file[seq_len(at - 1)], charToRaw(to), file[-seq_len(at - 1 + nchar(from))])
  }
  expect_silent(dg_load(good))
  expect_error(dg_load(raw(0)), "not a weight file")
  expect_error(dg_load(charToRaw("something else")), "not a weight file")
  expect_error(dg_load(good[1:200]), "header does not end")
  expect_error(dg_load(replace(good, length(good) - 5, xor(good[length(good) - 5], as.raw(1)))), "checksum is wrong")
  expect_error(dg_load(good[-length(good)]), "checksum is wrong")
  expect_error(dg_load(text("architecture: bfnet", "architecture: other")), "unknown architecture")
  expect_error(dg_load(text("joint=0", "joind=0")), "unknown config entry")
  expect_error(dg_load(text("h1=3", "h1=4")), "wrong shape")
  expect_error(dg_load(text("mean=0", "mean=7")), "bad options")
  expect_error(dg_load(text("lev=0", "lev=2")), "bad options")
  expect_error(dg_load(text("clip: 100 800 15", "clip: 100 80")), "bad field 'clip'")
  expect_error(dg_load(text("combine: mean", "combine: best")), "bad field 'combine'")
  expect_error(dg_load(text("numbers: float32", "numbers: float64")), "bad field 'numbers'")
  expect_error(dg_load(text("numbers: float32", "numbers: int16")), "wrong number of weights")
  expect_error(dg_load(text("tensor: g1.weight", "tensor: gx.weight")), "no weights named g1.weight")
  expect_error(dg_load(text("networks: 1", "networks: 2")), "wrong number of weights")
  expect_error(dg_load(text("sha256: ", "sha999: ")), "no field 'sha256'")
  # a file with weights that the architecture does not use
  expect_error(dg_load(text("psi=1", "psi=0", bytes("bfnet_psi.bin"))), "has no use for c1.weight")
})
