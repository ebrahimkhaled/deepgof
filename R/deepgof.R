#' Goodness-of-fit test with pretrained networks
#'
#' Tests whether a binary logistic regression model or a proportional-odds (cumulative logit) model describes its data, and
#' shows where it fails. The test statistic is the score of neural networks that were trained on simulated data sets to
#' recognise a wrong model. Their weights are fixed. The p-value comes from responses simulated from the model that is tested.
#' The paper calls this test DeepGOF-2 (Ebrahim 2027).
#'
#' @section How it works:
#' The networks read the covariates and the fitted model, but not the response. They propose ways in which the model could be
#' wrong: functions of one covariate, products of functions of two or three covariates, and functions of the row as a whole. For
#' every proposal the test computes a score statistic, which measures how well the proposed function goes with the residuals
#' of the model, after everything that the model already contains has been taken out of it. The statistics give Bayes factors,
#' each one for a misfit of one kind against no misfit. The score of a network is the logarithm of their weighted average, in some
#' versions with a small correction by a further network. A large score means misfit.
#'
#' With `networks = "five"` one weighted average goes over the Bayes factors of all five networks. Their weights come from the training,
#' and all of them together add up to one, so the networks need not count alike. (The version
#' `eqnet_v3`, the direct network of the paper, uses the mean of the five scores.) This usually has a little more power than one network, which needs about a fifth of
#' the time. Choose between the two before you look at a p-value.
#'
#' The p-value is \eqn{(1 + g) / (m + 1)}{(1 + g) / (m + 1)}, where \eqn{m} is the number of simulated responses and \eqn{g} the
#' number of them with a score at least as large as that of the observed response. There are two ways to score a simulated
#' response.
#' \describe{
#'   \item{`method = "draws"`}{The response is drawn from the fitted model and takes the place of the observed one. The model is
#'     not fitted again. This works because the proposals do not depend on the response, and because small errors of the
#'     estimates hardly change the score statistics. The networks run only once, and 999 draws take much less time than 199
#'     refits.}
#'   \item{`method = "refit"`}{The model is fitted again to every simulated response, and the networks read the new fit. This is
#'     the usual parametric bootstrap. It takes much longer, and the default is 199 responses.}
#' }
#' The type I error rate was close to the nominal one in our simulations with both methods. The two p-values of a data set are close to
#' each other, but not equal.
#'
#' All this describes networks of the architecture `"bfnet"`. Those of the older architecture `"eqnet"` (see [deepgof_versions()])
#' read the response too and return the score directly. They need refits, and they do not say where the model fails.
#'
#' @section Few rows for each parameter:
#' The estimates follow a part of the noise in the observed response. The fitted variances are therefore too small for it, and its
#' standardised residuals are too large, by about the factor \eqn{1 / \sqrt{1 - h_i}}{1 / sqrt(1 - h_i)} in a row with leverage
#' \eqn{h_i}. A response drawn at the fit has no part in the estimates. With many rows this makes no difference, but with few rows
#' for each parameter the observed response would have a larger score than the drawn ones too often. With `leverage = TRUE` the
#' residuals of the observed response are therefore multiplied by \eqn{\sqrt{1 - h_i}}{sqrt(1 - h_i)} before the score statistics are
#' computed. With more than two categories \eqn{h_i} is the mean over the cut points. In refits every simulated response is an observed one
#' for its own fit, and is treated in the same way. The default is the setting that is stored with the networks.
#'
#' The networks of the current version are used without this factor. In our simulations with 100 to 800 rows the test then rejected about
#' 5% of the right models, and 6% to 7% if there were fewer than about 15 rows for each parameter (slopes and cut points). With
#' `leverage = TRUE` it was conservative for logistic models with so few rows. Use it if an error rate slightly above the nominal one is not
#' acceptable, and decide before you see a p-value. The result has a note if there are fewer than 15 rows for each parameter.
#'
#' @section Separation:
#' If the covariates separate the categories, or nearly so, there are no maximum likelihood estimates: some slopes grow without a limit,
#' and [glm()] warns that fitted probabilities are 0 or 1. The test can then use a penalised fit. The slopes of the standardised
#' covariates get independent normal prior distributions with mean 0 and standard deviation 5, the cut points have no prior, and
#' the estimates maximise the likelihood times the prior density. Such estimates always exist. The score statistics do not
#' need the maximum likelihood estimates, because everything that a change of the parameters could explain has been taken out of them.
#'
#' By default (`penalised = NULL`) this happens only if the maximum likelihood fit fails, with a message and a line in the printed result. With
#' `penalised = TRUE` the penalised fit is always used, and with `penalised = FALSE` the function stops with an error if there is no
#' maximum likelihood fit. Refits use the same kind of fit as the observed response.
#'
#' We simulated data from right models and took the data sets without a maximum likelihood fit. At the 5% level the test with the
#' penalised fit rejected 5% of the logistic models and 8% of the proportional-odds models. With `leverage = TRUE` it rejected 3% and
#' 5%, so this setting is the better choice for proportional-odds models without a maximum likelihood fit. If a logistic model
#' lacked a square or an interaction, the test found this about as often as in similar data sets with a maximum likelihood fit.
#'
#' @section Where the model fails:
#' The Bayes factors belong to places: every covariate column, every pair of columns, in some versions every triple of columns, and the
#' whole row. A factor or a spline has several columns, and each of them is a place. A misfit in the whole row is not tied to single
#' covariates; a wrong link is an example, since it is a function of the linear predictor. Some versions have one more place, called
#' `varying effects or hidden groups`: the effects of the covariates are not the same for all subjects, or the data are a mixture of
#' groups with different effects. The element `places` of the result has one line for each place, and
#' [summary()][summary.deepgof()] shows the most important ones:
#' \describe{
#'   \item{`log_bf`}{the logarithm of the Bayes factor for a misfit at this place against no misfit, averaged over the networks.}
#'   \item{`p.value`}{the p-value for this place alone, from the same simulated responses.}
#'   \item{`p.adjusted`}{the p-value adjusted for the number of places (Westfall and Young 1993, single step): the share of the
#'     simulated responses whose largest `log_bf` over all places is at least as large as the one of this place.}
#'   \item{`share`}{the share of this place in the weighted average that makes the score. The shares add up to one. If the
#'     version has no correction network, they are the posterior probabilities of the places, given that there is a misfit.}
#' }
#' Some versions have further lines without p-values, for all covariates together and for all their squares and products together. They
#' stand for a misfit that is spread over several covariates. One of them can have the largest share although only one covariate is
#' modelled in a wrong way. The adjusted p-values then still say at which single places the misfit shows.
#'
#' Use the adjusted p-values to say where a model fails. If the model is right, the chance that any of them is 5% or less is
#' about 5%. If it is wrong at one covariate, this often shows up at other places as well, for example at pairs with this
#' covariate, or at a covariate that is correlated with it. The shares compare the places with each other. They add up to one also if
#' the model is right, so they are no evidence for a misfit. [misfit_shape()] estimates what the misfit at a place looks like.
#'
#' @section Which models:
#' The model has the form \eqn{P(Y \le j \mid x) = \mathrm{logit}^{-1}(\theta_j - x'\beta)}{P(Y <= j | x) =
#' logit^-1(theta_j - x'beta)}. With two categories it is logistic regression. The columns of the model matrix are the covariates of
#' the test. Interactions, polynomials and splines may be among them, because all that the model contains is taken out of the proposals.
#' Networks of the architecture `"eqnet"` were made for models with main effects only, and there is a warning if the model has
#' other terms.
#'
#' The networks read at most five categories. If the response has more, the model is fitted with all of them, and then neighbouring
#' categories are merged to five groups that are as equal in size as possible. A proportional-odds model stays one if categories
#' are merged: the slopes are the same, and the cut points are those between the groups. The result says which categories were merged.
#' A misfit that shows only within a group is not seen.
#'
#' An offset is a part of the linear predictor, in the fit, in the simulated responses and in what the networks read. There were no
#' offsets in the training data.
#'
#' These models are refused with an error: other links than the logit, scale effects, nominal effects (slopes that differ between the
#' categories), thresholds that are not flexible, models without an intercept, quasi-binomial models, penalised fits, and additive,
#' survey-weighted and mixed models.
#'
#' The test fits the model itself, with its own routine. If the maximum of the likelihood is not the one of `object`, the
#' object is refused, because then it is some other fit, or its fitting stopped too early. A binary model with a parameter for
#' every combination of covariate values is refused as well, because no response could contradict it.
#'
#' @section Coding of the covariates:
#' The units of a covariate do not matter, because all columns are centred and scaled. Factors are coded by treatment contrasts
#' whatever coding the fit used. This does not change the model, and it is the coding the networks were trained with. Columns
#' that are constant or a linear combination of the others are dropped, as [glm()] does. Rows with missing values are left out, by the
#' fitting function or by `deepgof()` if it gets a formula. The result says so in each case.
#'
#' For a binary response 0, `FALSE` or the reference level is the lower category. Turning the order of the categories around
#' gives the same model, but not quite the same score.
#'
#' @section Weights and grouped data:
#' Weights are read as counts: a row with weight 3 stands for three independent observations with the same values. The
#' rows are repeated that many times, and rows with weight zero are left out. In the same way a binomial response with
#' several trials per row, as in `glm(cbind(y, m - y) ~ x)`, becomes one row per trial. The number of rows in the next section is the one
#' after this step, and it can be at most 20,000. Weights that are not whole numbers are refused.
#'
#' @section Training range:
#' The networks were trained on data sets with 100 to 800 rows, up to 15 covariate columns (a factor with \eqn{k} levels counts
#' as \eqn{k - 1} columns), and two to five categories with an expected share of 7% or more. Small data sets had fewer columns: at
#' most 8 with 100 rows and at most 12 with 200 rows. We recommend to stay within these limits. The p-value is computed from
#' simulated responses of your own model, so it does not rest on this range, but the power does. In logistic models with a
#' single covariate column the test had no more power than the best published tests; with more columns, and in
#' proportional-odds models, it was ahead of them.
#'
#' There is a warning of class `"deepgof_range"` for fewer than 50 or more than 5000 rows, for more than 15 columns, and if a
#' category holds less than 5% of the rows. Networks of the architecture `"eqnet"` warn earlier, at the limits of their training
#' data. Models with more than 30 columns, and data with more than a million numbers in the model matrix, are refused.
#'
#' The training data had six kinds of misfit: a wrong shape of a covariate effect, a missing interaction, a wrong
#' link, slopes that differ between the categories, a variance that depends on the covariates, and mixtures of two models.
#' The test is meant for misfit of these kinds. If you suspect something else, use the classical test that was made for it.
#'
#' @section Refits that fail:
#' With `method = "refit"` a simulated response may have no maximum likelihood fit, because a category is empty or because the
#' covariates separate the categories. Such a response is drawn again, at most five times. If that does not help, the refit is
#' missing and the p-value is computed from the others. The numbers of repeated draws and of missing refits are returned. There is
#' a warning if more than 10% of the simulated responses could not be fitted. The data are then too sparse for the model.
#'
#' @section Early stopping:
#' With `method = "refit"` and `sequential = TRUE` the test stops as soon as `h` refits have a score at least as large as that of the
#' observed fit. This is the sequential Monte Carlo test of Besag and Clifford (1991). If the run stops at refit \eqn{l}, the p-value
#' is \eqn{h / l}, where \eqn{l} counts the refits that exist. If it does not stop, the p-value is the usual one. A model that fits
#' well needs only a few dozen refits in this way. With `nsim = 199` and `h = 10` the decision at the 5% level is always the same
#' as without early stopping. After a run that stopped early there are no p-values for the places.
#'
#' @section Random numbers:
#' All random numbers of the test come from a generator of its own, which starts from `seed`. The same data, settings and
#' seed give the same result for every value of `cores`, and a larger `nsim` adds simulated responses to the ones of a smaller `nsim`. If
#' `seed` is given, the random number generator of R is neither used nor changed. If it is `NULL`, one number is drawn from the
#' generator of R and used as the seed, so that [set.seed()] works as usual. In a simulation study use a different seed for
#' every data set, or leave it out.
#'
#' The networks of version `eqnet_v3` read a randomised quantile residual, which needs one uniform random number for
#' each row. These numbers also come from `seed`.
#'
#' @param object a fitted model from [glm()] with `family = binomial`, from `MASS::polr()`, `ordinal::clm()` or
#'   `rms::lrm()` (the last one fitted with `x = TRUE, y = TRUE`), or a formula.
#' @param data a data frame with the variables of the formula. Rows with missing values are left out. The response is a factor with
#'   two levels, an ordered factor, a logical or 0/1 variable, or a matrix with the numbers of successes and failures.
#' @param networks `"five"` (the default) or `"one"`, the faster version.
#' @param method how the simulated responses are scored: `"draws"` (the default) at the fit of the observed response, `"refit"` after
#'   a new fit. A version of the networks that reads the response needs refits, and then they are the default.
#' @param nsim number of simulated responses, at least 19. `NULL` means 999 draws or 199 refits.
#' @param seed a whole number from which all random numbers of the test are made, or `NULL`.
#' @param leverage multiply the residuals of the observed response by \eqn{\sqrt{1 - h_i}}{sqrt(1 - h_i)}? See the section on few rows for
#'   each parameter. `NULL` means the setting that is stored with the networks.
#' @param penalised use a fit with normal prior distributions for the slopes? `NULL` means only if there is no maximum likelihood fit. See
#'   the section on separation.
#' @param sequential with refits, stop early when the model clearly fits? See the section on early stopping.
#' @param h with `sequential = TRUE`, the number of refits with a score at least as large as the observed one that ends the
#'   run.
#' @param cores number of threads. The result does not depend on it. Draws use one thread for each network at most.
#' @param quiet if `TRUE`, no messages about the data are shown. Warnings are not affected.
#' @param version version of the networks, one of those listed by [deepgof_versions()]. `NULL` is the current one.
#' @param ... not used.
#'
#' @return An object of class `c("deepgof", "htest")`, a list with
#'   \item{statistic, parameter, p.value, method, data.name, alternative}{the usual parts of a test result. The statistic is the
#'     observed score, and the parameter is the number of simulated responses that the p-value is based on.}
#'   \item{observed}{the score of the observed response.}
#'   \item{scores}{the scores of the simulated responses in the order in which they were made, `NA` for a missing refit.}
#'   \item{simulation}{`"draws"` or `"refit"`.}
#'   \item{nsim, used, failed, redrawn}{the number of simulated responses asked for, the number used, the number of missing refits, and
#'     the number of simulated responses that had to be drawn again.}
#'   \item{places}{a data frame with the Bayes factors, p-values and shares of the places, see above. It is `NULL` for networks of
#'     the architecture `"eqnet"`.}
#'   \item{largest}{for every simulated response the largest `log_bf` over the places.}
#'   \item{factors}{for every network the log Bayes factors of the observed response for all groups of proposals, and the logarithms
#'     of their weights: matrices with one row for each covariate, pair or triple and one column for each group.}
#'   \item{networks, version, version_note, seed, leverage, penalised, sequential, h, stopped}{the settings, the remark on the version that
#'     [deepgof_versions()] shows, and whether the run stopped early.}
#'   \item{rows, columns, levels, merged}{number of rows, names of the covariate columns, names of the categories, and names of
#'     the categories after merging, or `NULL` if none were merged.}
#'   \item{cutpoints, slopes, loglik}{the estimates and the log-likelihood.}
#'   \item{notes, outside}{what was done to the data, and in which way they are outside the range above.}
#'   \item{data}{what [misfit_shape()] needs: the scaled covariate columns, the response and the estimates.}
#'   \item{call}{the call.}
#'   There are methods for [print()], [summary()], [plot()] and [as.data.frame()].
#'
#' @references
#' Ebrahim, E. K. (2027). A Pretrained Goodness-of-Fit Test for Logistic and Ordinal Regression. Manuscript.
#'
#' Besag, J. and Clifford, P. (1991). Sequential Monte Carlo p-values. \emph{Biometrika}, 78(2), 301-304.
#' \doi{10.1093/biomet/78.2.301}
#'
#' Hartford, J., Graham, D., Leyton-Brown, K. and Ravanbakhsh, S. (2018). Deep models of interactions across sets.
#' \emph{Proceedings of the 35th International Conference on Machine Learning}, 1909-1918. \doi{10.48550/arXiv.1803.02879}
#'
#' Stute, W., Gonzalez Manteiga, W. and Presedo Quindimil, M. (1993). Bootstrap based goodness-of-fit-tests. \emph{Metrika}, 40,
#' 243-256. \doi{10.1007/BF02613687}
#'
#' Westfall, P. H. and Young, S. S. (1993). \emph{Resampling-Based Multiple Testing}. Wiley, New York.
#'
#' @seealso [misfit_shape()] for the estimated misfit, [plot.deepgof()] and [summary.deepgof()] for a closer look at a result,
#'   [deepgof_versions()] for the networks.
#' @examples
#' # simulated data in which the effect of x is not linear on the logit scale
#' set.seed(1)
#' d <- data.frame(x = rnorm(200), z = rbinom(200, 1, 0.5))
#' d$y <- rbinom(200, 1, plogis(d$x^2 - 1 + 0.5 * d$z))
#'
#' fit <- glm(y ~ x + z, family = binomial, data = d)
#' test <- deepgof(fit, seed = 1)
#' test
#' summary(test)
#'
#' # the model with the missing term
#' deepgof(y ~ x + I(x^2) + z, data = d, seed = 1)
#'
#' # the parametric bootstrap with refits, one network and early stopping
#' deepgof(y ~ x + I(x^2) + z, data = d, networks = "one", method = "refit",
#'         sequential = TRUE, seed = 1)
#' @export
deepgof <- function(object, ...) UseMethod("deepgof")

#' @rdname deepgof
#' @export
deepgof.formula <- function(object, data, networks = c("five", "one"), method = c("draws", "refit"), nsim = NULL, seed = NULL,
                            leverage = NULL, penalised = NULL, sequential = FALSE, h = 10, cores = 1, quiet = FALSE, version = NULL, ...) {
  run_test(read_formula(object, data), networks, method, nsim, seed, leverage, penalised, sequential, h, cores, quiet, version,
           paste0(short(object), if (!missing(data) && is.name(substitute(data))) paste0(", data = ", substitute(data))),
           match.call(), ...)
}

#' @rdname deepgof
#' @export
deepgof.glm <- function(object, networks = c("five", "one"), method = c("draws", "refit"), nsim = NULL, seed = NULL, leverage = NULL,
                        penalised = NULL, sequential = FALSE, h = 10, cores = 1, quiet = FALSE, version = NULL, ...) {
  run_test(read_glm(object), networks, method, nsim, seed, leverage, penalised, sequential, h, cores, quiet, version,
           label(substitute(object), object), match.call(), ...)
}

#' @rdname deepgof
#' @export
deepgof.polr <- function(object, networks = c("five", "one"), method = c("draws", "refit"), nsim = NULL, seed = NULL, leverage = NULL,
                         penalised = NULL, sequential = FALSE, h = 10, cores = 1, quiet = FALSE, version = NULL, ...) {
  run_test(read_polr(object), networks, method, nsim, seed, leverage, penalised, sequential, h, cores, quiet, version,
           label(substitute(object), object), match.call(), ...)
}

#' @rdname deepgof
#' @export
deepgof.clm <- function(object, networks = c("five", "one"), method = c("draws", "refit"), nsim = NULL, seed = NULL, leverage = NULL,
                        penalised = NULL, sequential = FALSE, h = 10, cores = 1, quiet = FALSE, version = NULL, ...) {
  run_test(read_clm(object), networks, method, nsim, seed, leverage, penalised, sequential, h, cores, quiet, version,
           label(substitute(object), object), match.call(), ...)
}

#' @rdname deepgof
#' @export
deepgof.lrm <- function(object, networks = c("five", "one"), method = c("draws", "refit"), nsim = NULL, seed = NULL, leverage = NULL,
                        penalised = NULL, sequential = FALSE, h = 10, cores = 1, quiet = FALSE, version = NULL, ...) {
  run_test(read_lrm(object), networks, method, nsim, seed, leverage, penalised, sequential, h, cores, quiet, version,
           label(substitute(object), object), match.call(), ...)
}

#' @export
deepgof.default <- function(object, ...) {
  refuse("deepgof() cannot test an object of class '", class(object)[1], "'; it takes fits by glm(), MASS::polr(), ",
         "ordinal::clm() and rms::lrm(), or a formula with a data frame")
}

# What print() shows as the data: the name of the object if it has one, and the formula
short <- function(formula) {
  text <- paste(trimws(deparse(formula)), collapse = " ")
  if (nchar(text) > 60) paste0(substr(text, 1, 57), "...") else text
}

label <- function(name, object) {
  text <- tryCatch(short(stats::formula(object)), error = function(e) class(object)[1])
  if (is.name(name)) paste0(name, " (", text, ")") else text
}

# ---------------------------------------------------------------- the test
run_test <- function(input, networks, method, nsim, seed, leverage, penalised, sequential, h, cores, quiet, version, data_name, call, ...) {
  if (...length()) refuse("unused argument: ", paste(names(list(...)), collapse = ", "))
  flag <- function(x) isTRUE(x) || identical(x, FALSE)
  number <- function(x, least, most = Inf) whole(x) && length(x) == 1 && x >= least && x <= most
  networks <- match.arg(networks, c("five", "one"))
  asked <- length(method) == 1
  method <- match.arg(method, c("draws", "refit"))
  model <- get_model(version)
  if (method == "draws" && !model$draws) {
    if (asked) refuse("the networks of version '", model$version, "' read the response, so every simulated response needs a new fit: ",
                      "use method = \"refit\"")
    method <- "refit"
  }
  if (is.null(nsim)) nsim <- if (method == "draws") 999 else 199
  if (!number(nsim, 19, 1e6)) refuse("`nsim` must be a whole number, at least 19")
  if (!is.null(seed) && !number(seed, 0, .Machine$integer.max)) refuse("`seed` must be a whole number between 0 and ", .Machine$integer.max)
  if (is.null(leverage)) leverage <- model$leverage
  if (!flag(leverage)) refuse("`leverage` must be TRUE, FALSE or NULL")
  if (leverage && !model$bayes) refuse("the networks of version '", model$version, "' use no score statistics, so `leverage` has no meaning for them")
  if (!is.null(penalised) && !flag(penalised)) refuse("`penalised` must be TRUE, FALSE or NULL")
  if (!flag(sequential)) refuse("`sequential` must be TRUE or FALSE")
  if (sequential && method == "draws") refuse("early stopping is for method = \"refit\"; draws are all scored at the same time")
  if (sequential && !number(h, 1, nsim)) refuse("`h` must be a whole number between 1 and `nsim`")
  if (!number(cores, 1, 1024)) refuse("`cores` must be a whole number, at least 1")
  if (!flag(quiet)) refuse("`quiet` must be TRUE or FALSE")

  d <- prepare(input, model, penalised)
  each <- nrow(d$seen) / (ncol(d$seen) + d$K - 1)
  if (method == "draws" && model$bayes && !leverage && each < few_rows)
    d$notes <- c(d$notes, paste0("only ", signif(each, 2), " rows for each parameter, so the test can reject a right model a little too often; ",
                                 "leverage = TRUE is more cautious"))
  if (!quiet) for (m in d$notes) message("deepgof: ", m)
  outside <- training_range(d, model)
  if (length(outside)) warn_range(outside, model)

  if (is.null(seed)) seed <- sample.int(.Machine$integer.max, 1)
  index <- if (networks == "five") seq_len(model$networks) else 1L
  r <- dg_run(model$ptr, index, d$seen, d$basis$B, d$offset, d$y, d$group, d$ridge, leverage, method == "refit", nsim, seed,
              if (sequential) h else 0, cores)
  observed <- r$scores[1]
  if (!is.finite(observed)) refuse("the networks returned no score for this fit")

  score <- r$scores[-1]
  score[!is.finite(score)] <- NA
  used <- sum(!is.na(score))
  if (used == 0) refuse("not one of ", length(score), " simulated responses could be fitted, so there is no p-value")
  above <- sum(score >= observed - tie, na.rm = TRUE)
  p <- if (r$stopped) above / used else (above + 1) / (used + 1)

  drawn <- if (method == "refit") sum(r$draws) else length(score)
  redrawn <- drawn - length(score)
  lost <- (drawn - used) / drawn
  if (lost > 0.1)
    warning(round(100 * lost), "% of the simulated responses could not be fitted, because a category was empty or the covariates ",
            "separated the categories; the data are sparse for this model, and the p-value is less reliable", call. = FALSE)

  call[[1]] <- as.name("deepgof")
  columns <- colnames(d$seen)
  factors <- named_factors(r$factors, columns)
  # the estimates in the units of the user
  cuts <- r$psi[seq_len(d$K - 1)]
  b <- r$psi[-seq_len(d$K - 1)]
  slopes <- drop(d$basis$map %*% b) / d$spread
  cutpoints <- cuts - sum(d$basis$shift * b) + sum(slopes * d$centre)
  between <- function(levels) paste(levels[-length(levels)], levels[-1], sep = "|")
  structure(list(
    statistic = c(score = observed), parameter = c(nsim = used), p.value = p,
    alternative = "the model does not describe the data",
    method = paste0("Goodness-of-fit test with pretrained networks (", if (networks == "five") "five networks" else "one network", ")"),
    data.name = data_name,
    observed = observed, scores = score, simulation = method, nsim = nsim, used = used, failed = length(score) - used, redrawn = redrawn,
    places = place_table(r, factors, used, model$average_exp), largest = if (length(r$place)) r$largest, factors = factors,
    networks = networks, version = model$version, version_note = model$note, seed = seed, leverage = leverage, penalised = d$ridge > 0,
    sequential = sequential, h = if (sequential) h, stopped = r$stopped,
    rows = nrow(d$seen), columns = columns, levels = d$levels, merged = if (length(d$names) < d$K) d$names,
    cutpoints = stats::setNames(cutpoints, between(d$levels)),
    slopes = stats::setNames(slopes, columns), loglik = r$loglik,
    notes = d$notes, outside = outside,
    # from here on with merged categories; the cut points that are left lie between two groups
    data = list(seen = d$seen, centre = d$centre, spread = d$spread, offset = d$offset, y = d$group[d$y], ridge = d$ridge,
                psi = c(cuts[diff(d$group) > 0], b), cuts = between(d$names)),
    call = call), class = c("deepgof", "htest"))
}

# scores closer than this count as equal, also in the compiled code
tie <- 1e-12

# with fewer rows for each parameter there is a note on the leverage factor
few_rows <- 15

# standard deviation of the prior distribution for the slopes of the standardised covariates in a penalised fit
prior_sd <- 5

# Last checks of the data, the scaling of the covariates, and the fit of the model with its comparison to the user's fit.
# `seen` holds the columns that the networks see, and `basis` those that the model is fitted with and that are taken out of every
# proposal. At present both come from the model matrix, but nothing below relies on it.
prepare <- function(input, model, penalised = NULL) {
  K <- length(input$levels)
  if (K < 2) refuse("the response has only one category")
  if (K > 100) refuse("the response has ", K, " categories, and deepgof() takes at most 100; merge neighbouring categories: if the ",
                      "proportional-odds model holds, it also holds after merging")
  s <- standardised(input$X)
  n <- nrow(s$Z); p <- ncol(s$Z)
  offset <- input$offset
  if (any(!is.finite(offset))) refuse("the offset has missing or infinite values")
  if (!p) refuse("the model has no covariates that vary")
  if (length(s$dropped))
    input$notes <- c(input$notes, paste("columns that add nothing to the others left out:", paste(s$dropped, collapse = ", ")))
  if (p > most_columns) refuse("the model has ", p, " covariate columns, and deepgof() takes at most ", most_columns,
                               "; the networks were trained with at most ", max(model$columns$columns))
  if (n * p > 1e6) refuse("the data are too large for the networks: ", count(n, "row"), " and ", count(p, "covariate column"))
  if (n <= p + K) refuse("there are too few rows for a model with ", count(p, "covariate column"))
  if (K == 2 && !length(offset) && nrow(unique(s$Z)) == p + 1)
    refuse("the model has a parameter for every combination of covariate values, so no response could contradict it")

  group <- merged_categories(tabulate(input$y, K), max(model$categories))
  names <- merged_names(input$levels, group)
  if (length(names) < K)
    input$notes <- c(input$notes, paste0("the networks read ", length(names), " categories, so the ", K, " categories were merged after the fit: ",
                                         paste(names, collapse = ", ")))

  if (!isTRUE(penalised)) {
    basis <- fit_basis(s$Z)
    fit <- dg_fit(basis$B, input$y, K, offset = offset)
    if (fit$status == 0) {
      gap <- fit$loglik - input$loglik
      if (!is.na(gap) && abs(gap) > 0.01 + 1e-6 * abs(fit$loglik))
        refuse("this is not the maximum likelihood fit of the model: its log-likelihood is ", format(input$loglik, digits = 7),
               ", and the maximum is ", format(fit$loglik, digits = 7), "; either the fitting stopped too early, or the model was not ",
               "fitted by maximum likelihood")
    } else {
      why <- "the maximum likelihood estimates do not exist or cannot be computed, often because the covariates separate the categories"
      if (!is.null(penalised)) refuse(why, "; penalised = TRUE tests the model with a penalised fit")
    }
  }
  ridge <- 0
  if (isTRUE(penalised) || fit$status != 0) {
    ridge <- 1 / prior_sd^2
    basis <- fit_basis(s$Z, penalised = TRUE)
    if (dg_fit(basis$B, input$y, K, offset = offset, ridge = ridge)$status != 0)
      refuse("the penalised fit cannot be computed; a category may be very rare")
    input$notes <- c(input$notes, paste0("penalised fit: normal prior distributions with standard deviation ", prior_sd,
                                         " for the slopes of the standardised covariates", if (is.null(penalised)) paste0("; ", why)))
  }
  list(seen = s$Z, centre = s$centre, spread = s$spread, offset = offset, basis = basis, ridge = ridge, y = input$y, K = K,
       levels = input$levels, group = group, names = names, odd = input$odd, notes = input$notes)
}

# In which way the data are too far from those that the networks were trained on
training_range <- function(d, model) {
  n <- nrow(d$seen); p <- ncol(d$seen)
  share <- tabulate(d$group[d$y], length(d$names)) / n
  out <- character()
  if (n < min(model$warn_rows) || n > max(model$warn_rows))
    out <- c(out, paste0(count(n, "row"), ", trained with ", min(model$rows), " to ", max(model$rows)))
  if (p > columns_at(model$warn_columns, n))
    out <- c(out, paste0(count(p, "covariate column"), ", trained with at most ", columns_at(model$columns, n), " at this number of rows"))
  # the observed share of a category varies around the expected one, so the limit is two points lower
  if (min(share) < model$least_share - 0.02 - 1e-9)
    out <- c(out, paste0("category '", d$names[which.min(share)], "' has only ", signif(100 * min(share), 2), "% of the rows"))
  if (!model$main_only) return(out)
  if (length(d$odd)) out <- c(out, paste0("not only main effects: ", paste(d$odd, collapse = ", ")))
  if (p > 1) {
    r <- abs(stats::cor(d$seen))
    r[!upper.tri(r)] <- 0
    if (max(r) > 0.98) {
      at <- which(r == max(r), arr.ind = TRUE)[1, ]
      out <- c(out, paste0("columns ", colnames(r)[at[1]], " and ", colnames(r)[at[2]], " are almost the same (correlation ",
                           format(stats::cor(d$seen[, at[1]], d$seen[, at[2]]), digits = 3), ")"))
    }
  }
  out
}

warn_range <- function(outside, model) {
  text <- paste0("these data are outside the range the networks were trained on:\n", paste0("  - ", outside, collapse = "\n"),
                 "\nThe p-value still comes from simulated responses of your model, but the power is unknown here.")
  warning(structure(class = c("deepgof_range", "warning", "condition"), list(message = text, call = NULL)))
}
