# Liver Disease Prediction

This Python project uses the Indian Liver Patient Dataset to explore how the choice of classifier and input features affects liver disease prediction. [View the dataset at UCI](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset)

## Which combination performed best?

**Logistic regression with features selected by random forest** had the highest average accuracy across five folds: **72.56%**. The choice of features mattered even with the classifier held fixed. Logistic regression scored 70.67% with the ANOVA selector and 71.70% with recursive feature elimination.

![Accuracy for each classifier across three feature-selection methods](visualizations/4_model_accuracy_comparison.png)

## What did the model get wrong?

On the final split, the model correctly classified **91 of 117 records (77.8%)**. Most of its errors were false positives.

- **Positive records:** It found 84 of 87 and missed 3.
- **Negative records:** It correctly identified 7 of 30 and flagged the other 23 as positive.

![Confusion matrix showing 7 true negatives, 23 false positives, 3 false negatives, and 84 true positives](visualizations/7_confusion_matrix_final.png)

## How reliable are those scores?

The scores may be optimistic. The script uses the full dataset to fill missing values, scale the features, and select features before cross-validation. It also chooses the winning combination before setting aside the final 20%, so those records influenced model selection.

An independent evaluation would reserve the test records at the start and fit each preprocessing and feature-selection step using only the training records in each fold.

## How were the nine combinations compared?

1. **Prepare the data.** Encode the gender field, fill missing albumin/globulin ratios with their mean, and standardize the inputs.
2. **Select features three ways.** Rank features with an ANOVA F-test, remove them recursively, or select them by random-forest importance.
3. **Compare classifiers.** Run logistic regression, random forest, and XGBoost with each feature set. Record accuracy, precision, recall, and ROC AUC using five-fold stratified cross-validation.
4. **Inspect errors.** Choose the combination with the highest mean accuracy, then generate a classification report and confusion matrix for the final split.

[Browse all seven plots](visualizations/)

## How do I run it?

The project was tested with Python 3.12. From the repository folder:

1. Create an environment with `python -m venv .venv`.
2. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.
3. Install the dependencies and run the script.

```sh
python -m pip install -r requirements.txt
python liver_disease_prediction.py
```

The script downloads the dataset from UCI. To use a local CSV instead, download it once and pass its path with `--data`. [Download the UCI CSV](https://archive.ics.uci.edu/static/public/225/data.csv)

```sh
python liver_disease_prediction.py --data path/to/data.csv
```

Scores appear in the terminal. Each plot opens in a window and is saved to `visualizations/`. Close the window to continue, or set `MPLBACKEND=Agg` before running to save all seven plots without opening windows. Rerunning replaces the saved plots.

## Copyright

Copyright © 2026 Saurav Singh. All rights reserved. This notice covers original project contributions. The dataset retains its own attribution and terms.
