# MS&E 226: Netflix Availability Prediction (PART 2)

## Branch & Project Overview
This branch contains Part 2 of our project. It takes the prediction model selected in Part 1, evaluates it once on the untouched 20% holdout set, and then uses logistic regression to study which title characteristics are associated with Netflix availability.

This project predicts the probability that a movie or TV show is available on Netflix using title characteristics, audience ratings, and popularity information.

Our stakeholder is a streaming guide service, such as JustWatch, that could use these predictions to help prospective Netflix subscribers estimate how much of their watchlist may be available.

The dataset reflects historical streaming availability through 2021 & 2022, not Netflix's current catalog.
Part 1 (data cleaning, the 80/20 split, exploration, and model selection) is on the main branch.

## Files
'Part2_holdout_analysis.ipynb' : The full Part 2 analysis (all sections below)
final_netflix_model.pkl	The saved Part 1 model: classification tree on Feature Set 3 (max_depth=8, min_samples_leaf=100), fit on all 11,906 development titles
requirements.txt	Python package versions
How to run
Open Part2_holdout_analysis.ipynb in Google Colab.
Upload these three files to /content (the Colab Files panel):
explore_80.csv: development data (11,906 titles), created in Part 1
holdout_20.csv: holdout data (2,977 titles), created in Part 1
final_netflix_model.pkl: from this branch
Run the cells in order. Each section depends on variables created by earlier cells.

The bootstrap cell (Section 3c) takes a few minutes.

What each section does

Setup. Loads the development and holdout data, splits off the outcome (Netflix: 1 = available, 0 = not), and checks that both files have the same 28 genre indicators.

Section 2: Prediction on the holdout. Loads the saved Part 1 pipeline and confirms it is the selected tree trained on all development data. It predicts the holdout without refitting anything, and reports log loss, misclassification, precision, and recall next to the Part 1 cross-validation results and a baseline that predicts the development Netflix share (37.7%) for every title.

Section 3(a): Logistic regression on development data. Fits an unpenalized logistic regression with a specification fixed before the holdout was used:

Predictors: release year (per decade), runtime (per 10 min), IMDb rating, Rotten Tomatoes (per 10 points), log2(1 + IMDb votes) (one unit = votes double), content type, age rating, and genre indicators
Reference groups: movie (content type), "all" (age rating), and not that genre (each genre)
Missing values: handled as in Part 1, using development-data medians
Genres with fewer than 100 development titles (Adult, Film-Noir, News, Talk-Show, Game-Show) are excluded to avoid unstable estimates

Section 3(b): Same model on the holdout. Refits the identical specification on the holdout, reusing the development-learned imputation. It compares odds ratios, confidence intervals, and significance between the two samples.

Section 3(c): Bootstrap confidence intervals. Draws 500 bootstrap samples of the development data, re-learns the imputation medians in each, refits the model, and takes the middle 95% of each coefficient's estimates. It then compares these intervals with the standard regression-output intervals and plots both for every coefficient.

Section 3(d): Multiple testing. Applies Bonferroni and Benjamini-Hochberg corrections to the 36 development p-values from 3(a).

Outputs

Running the notebook writes these files:

File	Contents
part2_section2_holdout_metrics.csv	Holdout metrics for the tree and the baseline
part2_section3b_dev_vs_holdout.csv	Development vs. holdout odds ratios, CIs, and significance
part2_section3c_bootstrap_ci.csv	Standard vs. bootstrap CIs for every coefficient
part2_section3d_multiple_testing.csv	Raw, Bonferroni, and BH-adjusted p-values
Key results
Holdout prediction: log loss 0.560 (Part 1 CV: 0.565) vs. 0.671 for the baseline; misclassification 31.3% vs. 39.5%. The holdout results match cross-validation, so there is no sign of overfitting.
Strongest associations: each decade newer multiplies the odds of being on Netflix by 2.3, each 10 Rotten Tomatoes points by 1.35, and TV shows have 1.33 times the odds of comparable movies. Release year and Rotten Tomatoes replicate in the holdout and survive both multiple-testing corrections.
Bootstrap: intervals closely match the standard ones (median width ratio 1.01), and no coefficient changes significance.
Multiple testing: 20 of 36 predictors are significant at α = 0.05; 18 remain under Benjamini-Hochberg and 7 under Bonferroni.
Settings
Random seed: 226
Significance threshold: α = 0.05
Bootstrap: 500 resamples, percentile intervals
Classification threshold: 0.5
Limitations
The outcome is historical. Availability comes from sources collected in 2021 and July 2022, combined without recording which date applies to each title, so there is no single reference date. Results describe a past catalog, not Netflix today.
Results are associations, not causes. For example, IMDb popularity may be a result of being on Netflix rather than a cause.
Post-selection inference. The regression specification was informed by Part 1 exploration of the same development data, so development p-values may be optimistic. The holdout refit in 3(b) gives an independent check.

## Reproducing Our Analysis

1. Download original datasets using the links provided above.
2. Open notebooks in Google Colab.
3. Run `Final_Copy_of_TV_Shows_&_Movies_Streaming_Data.ipynb` to generate the cleaned dataset
4. Run 'Holdout_Data.ipynb to reproduce the 80/20 split.
5. Run `prepping_models_-parts_a-through-d_of_prediction.ipynb` using the development/exploration dataset (`explore_80.csv`).
6. This last notebook evaluates models using five-fold stratified cross-validation and selects the configuration with the lowest mean validation log loss.

The 20% holdout dataset is reserved for evaluation in Part 2 and is not used for model selection.

## Models and Features

We evaluate three algorithms:

- L1-regularized logistic regression
- Classification tree
- Random forest

Each algorithm uses two feature sets:

**Set 1:** Runtime, content type, age rating, 28 genre indicators, and runtime/genre missingness indicators.

**Set 2:** All Set 1 predictors, plus IMDb rating, Rotten Tomatoes score, and IMDb vote count.

**Set 2:** All Set 2 predictors, plus release year.

The selected model is a classification tree using Set 3, with maximum depth 8 and minimum leaf size 100. The classification threshold is 0.5.

## Reproducibility

- Random seed: `226`
- Cross-validation: five-fold stratified cross-validation
- Primary evaluation metric: Mean validation log loss
- Development data: 11,906 titles
- Holdout: 20% of the full dataset, excluded from Part 1 model selection
- Package versions: See `requirements.txt`

All data-dependent preprocessing, including missing-value imputation and categorical encoding, is fitted on training data within each cross-validation fold.

## Notes and Limitations

The model estimates historical Netflix availability and should not be used as a definitive source for current streaming availability. Missing metadata, differences in title coverage, and changes to streaming catalogs may affect prediction reliability.
