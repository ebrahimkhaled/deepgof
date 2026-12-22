<!-- Before submission: make the repository public (the links in DESCRIPTION must work), run win-builder (devel and release), write the
     results below, and build the tarball again. -->

# deepgof 0.1.0

This is a new package. It tests the fit of binary logistic and proportional-odds models. The test statistic is computed by
neural networks with fixed weights, and the p-value comes from responses simulated from the fitted model.

## Test environments

- Windows 11 x64, R 4.4.1, local
- GitHub Actions: macOS and Windows with the release of R, Ubuntu with the release, the development version and the last old release

## R CMD check results

0 errors | 0 warnings | 1 note

- New submission.

On my computer there is a second note, "unable to verify current time". The time server that the check asks does not answer.

## Notes for the reviewers

- Words in DESCRIPTION that a spell checker may not know are the names of the authors cited: Besag, Gonzalez Manteiga, Presedo
  Quindimil, Ravanbakhsh, Stute, Westfall.
- The files in `inst/extdata` hold the weights of the networks. The test cannot run without them.
- The tests take about half a minute and the examples less than a second. Longer comparisons with stored results are skipped on CRAN.
- The compiled code uses one thread unless the user asks for more. A few tests use two threads. The examples and the vignette use
  one.

## Reverse dependencies

None.
