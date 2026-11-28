# MS&E 226: Netflix Availability Prediction (PART 2)

## Branch & Project Overview
This branch contains Part 2 of our project. It takes the prediction model selected in Part 1, evaluates it once on the untouched 20% holdout set, and then uses logistic regression to study which title characteristics are associated with Netflix availability.

This project predicts the probability that a movie or TV show is available on Netflix using title characteristics, audience ratings, and popularity information.

Our stakeholder is a streaming guide service, such as JustWatch, that could use these predictions to help prospective Netflix subscribers estimate how much of their watchlist may be available.

The dataset reflects historical streaming availability through 2021 & 2022, not Netflix's current catalog.
Part 1 (data cleaning, the 80/20 split, exploration, and model selection) is on the main branch.

## Files
'Part2_holdout_analysis.ipynb' : The full Part 2 analysis (all sections below)
'final_netflix_model.pkl':	The saved Part 1 model: classification tree on Feature Set 3 (max_depth=8, min_samples_leaf=100), fit on all 11,906 development titles
'requirements.txt'	Python package versions (same as Part 1)

## How to run
- Open Part2_holdout_analysis.ipynb in Google Colab.
- Upload these three files to /content (the Colab Files panel):
  1. explore_80.csv: development data (11,906 titles), created in Part 1
  2. holdout_20.csv: holdout data (2,977 titles), created in Part 1
  3. final_netflix_model.pkl: from this branch
Run the cells in order. Each section depends on variables created by earlier cells.

## Limitations
The outcome is historical. Availability comes from sources collected in 2021 and 2022, combined without recording which date applies to each title, so there is no single reference date. Results describe a past catalog, not Netflix today.
Results are associations, not causes. For example, IMDb popularity may be a result of being on Netflix rather than a cause.
Post-selection inference. The regression specification was informed by Part 1 exploration of the same development data, so development p-values may be optimistic. The holdout refit in 3(b) gives an independent check.
