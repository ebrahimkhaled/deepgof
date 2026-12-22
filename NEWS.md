# deepgof 0.1.0

* `deepgof()` tests the fit of a binary logistic regression model or of a proportional-odds model. It takes fits by `glm()`,
  `MASS::polr()`, `ordinal::clm()` and `rms::lrm()`, or a formula with a data frame.
* The p-value comes from responses simulated from the fitted model. With `method = "draws"` (the default) they are all scored at
  the fit of the observed response. With `method = "refit"` the model is fitted again to each of them, and
  `sequential = TRUE` stops early as in the test of Besag and Clifford.
* The residuals of the observed response are multiplied by the root of one minus the leverage if this setting is stored with the networks.
  The argument `leverage` switches it on or off.
* One weighted average goes over the Bayes factors of all five networks, with the weights of the training.
* The element `places` of the result has a Bayes factor, a p-value, an adjusted p-value and a share for every covariate column, every pair
  of columns and the whole row, and for every triple of columns if the networks know them. `print()`, `summary()` and
  `plot(type = "places")` show them, and `print()` says what to look at next.
* `misfit_shape()` estimates what the model misses at one of these places, and has a plot method.
* If there are no maximum likelihood estimates, because the covariates separate the categories, the test uses a penalised fit and says so. See
  the argument `penalised`.
* Offsets are part of the linear predictor. Weights are counts. Grouped binomial responses become one row per trial, up to 20,000 rows.
* A response with more than five categories is merged to five groups of similar size after the fit.
* Models with more than 15 covariate columns give a warning, and those with more than 30 are refused.
* `deepgof_versions()` lists the networks in the package with their training range and checksum.
