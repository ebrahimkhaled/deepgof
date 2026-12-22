# From a fitted model, or a formula, to the data of the test.
#
# Every reader below returns a list with
#   X       numeric covariate columns without the intercept, factors in treatment coding
#   offset  the part of the linear predictor without a parameter, one number for each row; empty if there is none
#   y       response coded 1..K, and `levels`, the names of the categories
#   loglik  log-likelihood of the user's fit, to make sure that the model fitted here is the same one (NA for a formula)
#   odd     what is not a main effect in the model: interactions, polynomials, splines
#   notes   what was done to the data on the way
# and stops with a clear message if the test was not built for the model.

refuse <- function(...) stop(..., call. = FALSE)

whole <- function(x) is.numeric(x) && all(is.finite(x)) && all(abs(x - round(x)) < 1e-6)

count <- function(n, what) paste(format(n, big.mark = ","), if (n == 1) what else paste0(what, "s"))

# ---------------------------------------------------------------- one reader for each kind of object
# subclasses of glm that are not maximum likelihood fits of independent observations
not_ml <- c(gam = "a model with smooth terms", bam = "a model with smooth terms", svyglm = "a fit to survey data",
            geeglm = "a fit by estimating equations", gee = "a fit by estimating equations", brglm = "a bias-reduced fit",
            brglmFit = "a bias-reduced fit", bayesglm = "a fit with prior distributions", stanreg = "a Bayesian fit",
            glmrob = "a robust fit")

read_glm <- function(object) {
  known <- not_ml[intersect(class(object), names(not_ml))]
  if (length(known)) refuse("this is ", known[[1]], ". deepgof() tests models with linear effects that were fitted by maximum likelihood")
  family <- object$family$family
  if (is.null(family) || !family %in% c("binomial", "quasibinomial"))
    refuse("deepgof() tests logistic and proportional-odds models, and this is a model of family '", family, "'")
  if (family == "quasibinomial")
    refuse("a quasi-binomial model does not say how the response is distributed, so nothing can be simulated from it; ",
           "fit the model with family = binomial")
  if (object$family$link != "logit") refuse_link(object$family$link)
  if (is.null(object$y)) refuse("the fitted model does not hold its response; fit it again with y = TRUE")

  tt <- stats::terms(object)
  mf <- stats::model.frame(object)
  x <- covariates(tt, mf, lost_rows(object))
  y <- as.vector(object$y)
  w <- as.vector(object$prior.weights)
  if (!whole(w) || !whole(y * w)) refuse_weights()
  response <- stats::model.response(mf)
  lev <- if (is.factor(response) && nlevels(response) == 2) levels(response) else c("0", "1")
  # log-likelihood of single trials: the deviance is measured from the model that fits every proportion
  full <- sum(w * (ifelse(y > 0, y * log(y), 0) + ifelse(y < 1, (1 - y) * log(1 - y), 0)))
  grouped <- is.matrix(response) || any(y > 0 & y < 1)
  trials(x, round(y * w), round((1 - y) * w), lev, full - object$deviance / 2, if (grouped) "one row per trial" else "weights read as counts")
}

read_polr <- function(object) {
  if (!identical(object$method, "logistic")) refuse_link(object$method)
  ordinal(stats::terms(object), stats::model.frame(object), lost_rows(object), -object$deviance / 2)
}

read_clm <- function(object) {
  if (object$link != "logit") refuse_link(object$link)
  if (!is.null(object$S.terms)) refuse("the model has scale effects; deepgof() tests the proportional-odds model without them")
  if (!is.null(object$nom.terms)) refuse("the model has nominal effects; deepgof() tests the proportional-odds model without them")
  if (object$threshold != "flexible")
    refuse("the model has ", object$threshold, " thresholds; deepgof() tests models with flexible thresholds")
  mf <- if (is.null(object$model)) stats::model.frame(object) else object$model
  ordinal(object$terms, mf, lost_rows(object), object$logLik)
}

read_lrm <- function(object) {
  if (is.null(object$x) || is.null(object$y)) refuse("the fitted model does not hold its data; fit it again with x = TRUE, y = TRUE")
  if (!is.null(attr(object$terms, "offset")))
    refuse("the model has an offset, which an object of lrm() does not hold; give deepgof() the formula and the data, or a fit by glm() or polr()")
  if (any(unlist(object$penalty) > 0)) refuse("this is a penalised fit, and deepgof() tests models that were fitted by maximum likelihood")
  # codes of rms: 1 linear, 5 category, 7 scored, 8 stratum; all others are not plain main effects
  d <- object$Design
  X <- as.matrix(object$x)
  colnames(X) <- if (is.null(d$colnames)) colnames(X) else d$colnames
  kind <- c("2" = "polynomial in ", "3" = "linear spline in ", "4" = "spline in ", "9" = "", "10" = "matrix ", "11" = "transformation of ")
  odd <- !d$assume.code %in% c(1, 5, 7, 8)
  x <- list(X = X, offset = numeric(), odd = paste0(kind[as.character(d$assume.code[odd])], d$name[odd]), notes = about_rows(NULL, lost_rows(object)))
  counted(x, factor(object$y), object$weights, -object$deviance[length(object$deviance)] / 2)
}

read_formula <- function(formula, data) {
  if (missing(data)) data <- environment(formula)
  all <- stats::model.frame(formula, data, na.action = stats::na.pass, drop.unused.levels = TRUE)
  mf <- stats::na.omit(all)
  mf <- droplevels(structure(mf, na.action = NULL))
  tt <- stats::terms(all)
  if (attr(tt, "response") == 0) refuse("the formula has no response")
  x <- covariates(tt, mf, nrow(all) - nrow(mf))
  y <- stats::model.response(mf)
  if (is.matrix(y)) {
    if (ncol(y) != 2 || !whole(y) || any(y < 0)) refuse("a response with two columns must hold the numbers of successes and failures")
    return(trials(x, y[, 1], y[, 2], c("0", "1"), NA, "one row per trial"))
  }
  if (is.character(y)) y <- factor(y)
  if (is.factor(y) && nlevels(y) > 2 && !is.ordered(y))
    refuse("the response has ", nlevels(y), " categories without an order; make it an ordered factor with the levels in the right order")
  if (!is.factor(y) && !all(y %in% 0:1))
    refuse("a numeric response must hold 0 and 1 only; for an ordinal response use an ordered factor")
  counted(x, factor(y), NULL, NA)
}

ordinal <- function(tt, mf, lost, loglik) {
  counted(covariates(tt, mf, lost), factor(stats::model.response(mf)), stats::model.weights(mf), loglik)
}

# the number of rows that the fitting function left out because of missing values; lrm() keeps them in a list
lost_rows <- function(object) {
  gone <- object$na.action
  length(if (is.list(gone)) gone$omit else gone)
}

about_rows <- function(offset, lost) {
  c(if (lost) paste(count(lost, "row"), "with missing values left out"),
    if (length(offset)) "the offset is part of the linear predictor")
}

# ---------------------------------------------------------------- what is not supported
refuse_link <- function(link) refuse("deepgof() tests models with the logit link, and this model has the link '", link, "'")

refuse_weights <- function() {
  refuse("the weights are not whole numbers; deepgof() reads weights as counts of equal observations, and has no other use for them")
}

# ---------------------------------------------------------------- responses
# Weights are counts: a row with weight 3 stands for three equal observations.
counted <- function(x, y, w, loglik) {
  code <- as.integer(y)
  if (!is.null(w)) {
    if (!whole(w) || any(w < 0)) refuse_weights()
    x <- repeated(x, seq_along(code), round(w), round(w), "weights read as counts")
    code <- rep(code, round(w))
  }
  c(x, list(y = code, levels = levels(y), loglik = loglik))
}

# Rows with numbers of successes and failures become one row per trial.
trials <- function(x, success, failure, lev, loglik, why) {
  n <- length(success)
  times <- as.vector(rbind(success, failure))
  x <- repeated(x, rep(seq_len(n), each = 2), times, success + failure, why)
  c(x, list(y = rep(rep(2:1, n), times), levels = lev, loglik = loglik))
}

# `size` is the number of copies that each original row ends up with
most_trials <- 20000
repeated <- function(x, rows, times, size, why) {
  if (any(size != 1) && sum(size) > most_trials)
    refuse("the rows stand for ", count(sum(size), "observation"), " altogether, and deepgof() needs a row for each of them; it stops at ",
           count(most_trials, "row"), ". With so many observations almost every model fails a test, so look at the observed and fitted ",
           "proportions of the groups instead")
  if (any(size != 1)) x$notes <- c(x$notes, paste0(why, ": ", count(length(size), "row"), " became ", count(sum(size), "row")))
  x$X <- x$X[rep(rows, times), , drop = FALSE]
  if (length(x$offset)) x$offset <- x$offset[rep(rows, times)]
  x
}

# Merges neighbouring categories until `most` are left. The new ones are as equal in size as possible: the sum of their
# squared counts is as small as it can be. Returns the new category for each old one.
merged_categories <- function(size, most) {
  K <- length(size)
  if (K <= most) return(seq_len(K))
  total <- c(0, cumsum(size))
  best <- total[-1]^2                        # the old categories 1..k in one group
  before <- matrix(0, most, K)               # with g groups, the last category of the group before the last one
  for (g in 2:most) {
    old <- best
    for (k in K:g) {
      j <- (g - 1):(k - 1)
      cost <- old[j] + (total[k + 1] - total[j + 1])^2
      before[g, k] <- j[which.min(cost)]
      best[k] <- min(cost)
    }
  }
  group <- rep(1, K)
  last <- K
  for (g in most:2) {
    group[(before[g, last] + 1):last] <- g
    last <- before[g, last]
  }
  as.integer(group)
}

# Names for the merged categories, such as "2 to 4"
merged_names <- function(levels, group) {
  vapply(split(levels, group), function(v) if (length(v) == 1) v else paste(v[1], "to", v[length(v)]), "", USE.NAMES = FALSE)
}

# ---------------------------------------------------------------- covariates
# The columns of the model matrix without the intercept. Factors are coded by treatment contrasts whatever the fit used: the
# model is the same, and this is the coding that the networks were trained with. `lost`: rows with missing values that are gone.
covariates <- function(tt, mf, lost) {
  if (!length(attr(tt, "term.labels"))) refuse("the model has no covariates")
  offset <- as.numeric(stats::model.offset(mf))
  if (all(offset == 0, na.rm = TRUE)) offset <- numeric()
  odd <- not_main_effects(tt, mf)
  keep <- tt
  tt <- stats::delete.response(tt)
  attr(tt, "intercept") <- 1L
  inputs <- if (attr(keep, "response")) names(mf)[-attr(keep, "response")] else names(mf)
  coded <- inputs[vapply(mf[inputs], function(v) is.factor(v) || is.character(v) || is.logical(v), NA)]
  X <- stats::model.matrix(tt, mf, contrasts.arg = if (length(coded)) stats::setNames(rep(list("contr.treatment"), length(coded)), coded))
  if (attr(keep, "intercept") == 0) {        # harmless if the other columns add up to a constant, as the dummies of a factor do
    size <- function(M) qr(scale(M, center = FALSE), tol = 1e-7)$rank
    if (size(stats::model.matrix(keep, mf)) < size(X)) refuse("the model has no intercept, and the networks have never seen such a model")
  }
  list(X = X[, -1, drop = FALSE], offset = offset, odd = odd, notes = about_rows(offset, lost))
}

# Terms that are not a plain main effect: interactions, terms with several columns for one numeric covariate, and
# covariates that enter through more than one term.
not_main_effects <- function(tt, mf) {
  labels <- attr(tt, "term.labels")
  order <- attr(tt, "order")
  several <- vapply(labels, function(l) l %in% names(mf) && is.matrix(mf[[l]]) && ncol(mf[[l]]) > 1, NA)
  used <- lapply(labels[order == 1], function(l) unique(all.vars(str2lang(l))))
  twice <- unique(unlist(used)[duplicated(unlist(used))])
  constant <- function(v) length(get0(v, envir = environment(tt))) == 1
  twice <- twice[!vapply(twice, constant, NA)]
  c(labels[order > 1], labels[order == 1 & several],
    if (length(twice)) paste(twice, "in more than one term"))
}

# Centres and scales the columns, so that the units of the covariates do not matter, and drops those that add nothing to the
# model. The order of the others is kept.
standardised <- function(X) {
  if (any(!is.finite(X))) refuse("the covariates have missing or infinite values")
  centre <- colMeans(X)
  spread <- apply(X, 2, stats::sd)
  flat <- !(spread > 1e-10 * pmax(1, abs(centre)))
  spread[flat] <- 1
  Z <- sweep(sweep(X, 2, centre), 2, spread, "/")
  Z[, flat] <- 0
  q <- qr(cbind(1, Z), tol = 1e-7)
  keep <- sort(q$pivot[seq_len(q$rank)])[-1] - 1
  list(Z = Z[, keep, drop = FALSE], centre = centre[keep], spread = spread[keep], dropped = colnames(X)[setdiff(seq_len(ncol(X)), keep)])
}

# The columns that the model is fitted with. The fit calls the covariates separating when an estimate is larger than 25, and
# this needs columns on the scale of the training data: the two values of a column that has no more are 0 and 1, and the
# others stay standardised. A column that is nearly a linear function of the ones before it has a large slope without any
# separation, so it is replaced by the part that the others do not explain. None of this changes the model.
# B = shift + Z `map`, with one entry of `shift` for each column. In a penalised fit the prior is for the slopes of Z itself.
fit_basis <- function(Z, penalised = FALSE) {
  p <- ncol(Z); n <- nrow(Z)
  if (penalised) return(list(B = Z, shift = rep(0, p), map = diag(p)))
  two <- apply(Z, 2, function(z) length(unique(z)) == 2)
  low <- ifelse(two, apply(Z, 2, min), 0)
  size <- ifelse(two, apply(Z, 2, max) - low, 1)
  map <- diag(1 / size, p)
  shift <- -low / size
  B <- sweep(sweep(Z, 2, low), 2, size, "/")
  o <- order(!two)
  q <- qr(cbind(1, B[, o]), tol = 1e-12)
  r <- qr.R(q)
  near <- which(!two[o] & abs(diag(r))[-1] < 0.2 * sqrt(n - 1))
  if (length(near)) {
    back <- backsolve(r, diag(p + 1)[, near + 1, drop = FALSE]) * sqrt(n - 1)      # the new columns from 1 and the old ones
    at <- o[near]
    new <- cbind(1, B[, o]) %*% back
    shift[at] <- back[1, ] + drop(shift[o] %*% back[-1, , drop = FALSE])
    map[, at] <- map[, o, drop = FALSE] %*% back[-1, , drop = FALSE]
    B[, at] <- new
  }
  list(B = B, shift = shift, map = map)
}
