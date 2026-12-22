# Readers of the files written by data-raw/make_fixtures.py; the layouts are described there in write_sets(), write_draws() and
# write_shapes().
open_fixture <- function(path) {
  con <- gzfile(path, "rb")
  int <- function(n) readBin(con, "integer", n, size = 4, endian = "little")
  head <- int(2)
  text <- function(n) rawToChar(readBin(con, "raw", n))
  list(con = con, int = int, text = text, sets = head[1], labels = if (head[2] > 0) strsplit(text(head[2]), " ")[[1]] else character(),
       byte = function(n) readBin(con, "integer", n, size = 1),
       num = function(n, size = 8) readBin(con, "double", n, size = size, endian = "little"))
}

read_sets <- function(path) {
  f <- open_fixture(path)
  on.exit(close(f$con))
  lapply(seq_len(f$sets), function(i) {
    name <- trimws(f$text(32))
    s <- f$int(4)
    n <- s[1]; K <- s[2]; p <- s[3]; m <- s[4]; k <- length(f$labels)
    list(name = name, n = n, K = K, p = p, m = m, X = matrix(f$num(n * p), n), Y = matrix(f$byte(n * m), n),
         psi = matrix(f$num((K - 1 + p) * m), ncol = m), u = matrix(f$num(n * m), n),
         single = matrix(f$num(m * k), m, dimnames = list(NULL, f$labels)),
         double = matrix(f$num(m * k), m, dimnames = list(NULL, f$labels)))
  })
}

# `sets` is what read_sets() gives for the other file; the covariates are taken from there
read_draws <- function(path, sets) {
  f <- open_fixture(path)
  on.exit(close(f$con))
  names(sets) <- vapply(sets, `[[`, "", "name")
  parts <- c("covariate", "pair", "triple", "row", "spread", "joint", "products")
  lapply(seq_len(f$sets), function(i) {
    name <- trimws(f$text(32))
    s <- f$int(6)
    n <- s[1]; K <- s[2]; p <- s[3]; m <- s[4]; r <- s[5]
    X <- basis <- sets[[name]]$X
    psi <- sets[[name]]$psi[, 1]
    if (r) {
      basis <- matrix(f$num(n * r), n)
      psi <- f$num(K - 1 + r)
    }
    Y <- matrix(f$byte(n * m), n)
    nets <- lapply(f$labels, function(label) {
      groups <- f$int(7)
      members <- c(p, if (groups[2]) choose(p, 2) else 0, if (groups[3]) choose(p, 3) else 0, 1, 1, 1, 1)
      single <- f$num(m)
      double <- f$num(m)
      total <- f$num(1)
      part <- function() stats::setNames(lapply(1:7, function(k) matrix(f$num(members[k] * groups[k], 4), members[k], groups[k])), parts)
      log_bf <- part()
      log_weight <- part()
      places <- sum(members[1:3]) + sum(groups[4:5] > 0)
      list(single = single, double = double, total = total, log_bf = log_bf, log_weight = log_weight, place = matrix(f$num(places * m, 4), places))
    })
    list(name = name, n = n, K = K, p = p, m = m, steps = s[6], X = X, basis = basis, psi = psi, Y = Y, nets = stats::setNames(nets, f$labels))
  })
}

read_shapes <- function(path) {
  con <- gzfile(path, "rb")
  on.exit(close(con))
  int <- function(n) readBin(con, "integer", n, size = 4, endian = "little")
  text <- function() trimws(rawToChar(readBin(con, "raw", 32)))
  lapply(seq_len(int(1)), function(i) {
    set <- text(); label <- text(); s <- int(3)
    num <- function() matrix(readBin(con, "double", s[2] * s[3], endian = "little"), s[2])
    list(set = set, label = label, place = s[1], mean = num(), variance = num())
  })
}

fixture <- function(name) testthat::test_path("fixtures", name)

# The network behind a label such as "eqnet_v3:2" or "bfnet_full:1"; the first part is a version of the package or a file here
labelled <- function(label) {
  part <- strsplit(label, ":")[[1]]
  model <- if (part[1] %in% names(deepgof:::weight_files())) deepgof:::get_model(part[1])
           else deepgof:::read_model(fixture(paste0(part[1], ".bin")))
  list(ptr = model$ptr, network = as.integer(part[2]), model = model)
}

# Runs some code with one more version of the networks. `model` is the name of a file here, or a list as read_model() makes it.
with_version <- function(name, model, code) {
  loaded <- deepgof:::loaded
  assign(name, if (is.character(model)) labelled(paste0(model, ":1"))$model else model, envir = loaded)
  on.exit(rm(list = name, envir = loaded))
  code
}

log_sum_exp <- function(x) max(x) + log(sum(exp(x - max(x))))
