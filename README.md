<!-- README.md is made from README.Rmd, with the package installed: Rscript -e "knitr::knit('README.Rmd')" -->



# deepgof

An R package with DeepGOF-2, a goodness-of-fit test for fitted binary logistic models and proportional-odds models. It says whether the
model describes the data, where it fails, and what is missing.

The test uses neural networks that were trained on simulated data sets with wrong models. They read the covariates and the
fitted model, and propose functions that the model may have missed. The test measures how well these functions go with the
residuals, as Bayes factors, and averages them to one score. The p-value comes from responses that are simulated from your own model.
The weights of the networks are fixed and come with the package.

Everything runs in compiled code. No Python and no deep learning software is needed.

## Example


``` r
library(deepgof)

liver <- subset(survival::pbc, !is.na(stage))
liver$stage <- factor(liver$stage, ordered = TRUE)

fit <- MASS::polr(stage ~ age + bili, data = liver)
test <- deepgof(fit, seed = 1)
test
#> 
#> 	Goodness-of-fit test with pretrained networks
#> 
#> data:     fit (stage ~ age + bili)
#> model:    proportional-odds model with 4 categories, 412 rows, 2
#>           covariate columns
#> method:   999 responses drawn from the fitted model, five networks,
#>           seed 1
#> result:   score 12.09, p-value 0.001
#> 
#> Where a misfit is most likely:
#>  place          share p.adjusted
#>  age : bili     0.570      0.001
#>  bili           0.430      0.001
#>  all covariates 0.000           
#> 
#> At the 5% level the model does not describe the data. Look next at
#> misfit_shape() with place = "age : bili": an interaction of age and bili
#> may be missing, or the effect of one of them may be curved.
```

The model does not fit. Both places with a small p-value have to do with bilirubin: one is its interaction with age, the other its own effect.
Start with the simpler one. This is what the misfit looks like for bilirubin alone:


``` r
plot(misfit_shape(test, "bili"))
```

![Estimated misfit against bilirubin, with one line for each of the three cut points](man/figures/README-misfit-1.png)

The effect of bilirubin levels off, so a logarithm may do:


``` r
deepgof(stage ~ age + log(bili), data = liver, seed = 1)$p.value
#> [1] 0.144
```

`summary()` shows the Bayes factors and adjusted p-values of all covariates and their pairs. There are also methods for `plot()` and
`as.data.frame()`. The vignette goes through this example and others.

## Error rate and power

The networks were tested on 76,458 simulated data sets that had no part in the training, with 100 to 800 rows, up to 15 covariate columns and
six kinds of misfit. The table compares the test with the best of the published tests in each group, at the 5% level. Fourteen published tests were
tried for logistic models (Hosmer-Lemeshow, unweighted sum of squares, McCullagh, Stukel, GiViTI, projection, Stute-Zhu, generalized residual
prediction, BAGofT, SPARK, three versions of the global test, and the test of Yang, Genest and Neslehova of 2026) and five for proportional-odds
models (score test for proportional odds, Brant, Lipsitz, ordinal Hosmer-Lemeshow, and again the test of Yang, Genest and Neslehova).

| Covariates | Model | Type I error rate | Power | Best published test |
|---|---|---:|---:|---:|
| simulated, basic family | logistic | 0.045 | 0.54 | 0.23 |
| | proportional odds | 0.057 | 0.51 | 0.20 |
| simulated, broad family | logistic | 0.046 | 0.51 | 0.25 |
| | proportional odds | 0.048 | 0.49 | 0.20 |
| public data sets kept out of training | logistic | 0.050 | 0.46 | 0.31 |
| | proportional odds | 0.055 | 0.50 | 0.25 |
| 20 textbook data sets | logistic | 0.056 | 0.45 | 0.33 |
| | proportional odds | 0.055 | 0.49 | 0.27 |

The power is size-adjusted and averaged over the kinds of misfit. Some published tests did better at a single task: the score test for proportional
odds when slopes differ between the cut points (by 0.06 with the textbook data, by nothing elsewhere), the test of Yang, Genest and Neslehova for a
wrong link in proportional-odds models (by 0.08 with the textbook data, by at most 0.01 elsewhere), and the test of the unweighted sum of squares
for a Cauchy link in logistic models. For wrong links in logistic models as a whole the test was about as good as the best published test, and the
score test of Stukel was better when some responses were recorded in the wrong category. With fewer than 15 rows for each parameter the error rate was 6% to 7%,
and 7.5% if the covariates had no effect; `leverage = TRUE` keeps it below 5%.

For logistic models the gain in power grows with the number of covariate columns. With a single column there was none, and the score test of Stukel
or the sum of squares test does as well. At equal strength of the misfit it was 0.09 with two or three columns, 0.19 with four to seven, and
0.21 with eight or more. For proportional-odds models it was at least 0.21 for every number of columns.

## Models

`deepgof()` takes fits by `glm()`, `MASS::polr()`, `ordinal::clm()` and `rms::lrm()`, or a formula with a data frame.

* Interactions, polynomials, splines and offsets are fine.
* Weights are read as counts, and grouped binomial data (`cbind(y, m - y) ~ x`) become one row per trial.
* A response with more than five categories is merged to five groups after the fit.
* If the covariates separate the categories, so that there are no maximum likelihood estimates, the test uses a penalised fit and says so.
* Models with another link, scale effects, nominal effects, more than 30 covariate columns or a penalty of their own are refused.

## Reading the result

A small p-value says that the model does not describe the data. A large p-value says that the networks found nothing. For the
question where the model fails, use the adjusted p-values of the places. Their shares say where a misfit is most likely, given that
there is one.

The networks were trained on data sets with 100 to 800 rows, up to 15 covariate columns (at most 8 with 100 rows and 12 with 200 rows) and two to five categories. The
test also runs somewhat outside this range, and it gives a warning when the data are far from it. The help page `?deepgof` has the
details.

In our simulations the type I error rate was close to the nominal one. By default the simulated responses are scored at the fit of
the data, which is fast. With `method = "refit"` the model is fitted again to each of them, as in the usual parametric bootstrap.

## Time

A test with five networks and 999 simulated responses takes about 0.1 seconds for 200 rows and 5 columns, and one to
two seconds for 800 rows and 15 columns, on one core of a desktop computer. With 199 refits it takes about 30 to 60 times as long.

## Installation

The package is not on CRAN yet. It can be installed from GitHub, with a C++ compiler:

```r
# install.packages("remotes")
remotes::install_github("ebrahimkhaled/deepgof")
```

## Reference

Ebrahim, E. K. (2027). A Pretrained Goodness-of-Fit Test for Logistic and Ordinal Regression. Manuscript.

The programs, networks and results of the study behind the test are at <https://github.com/ebrahimkhaled/deepgof2>.

The licence is GPL-3.
