"""
Decision Trees: CART, Checked Against Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - gini
from collections import Counter
def gini(y):
    # TODO: 1 - sum(p_k^2); 0.0 for an empty array.]
    if len(y) == 0:
        return 0.0
    s = Counter(y)
    n = len(y)
    p = [val/n for i,val in s.items()]
    return 1 - sum(i**2 for i in p)

# Step 2 - best_split
def best_split(X, y):
    # TODO: exhaustive search over features and midpoint thresholds; return (feature, threshold, gain).
    n, n_features = X.shape

    best_feature = None
    best_threshold = None
    best_gain = 0.0

    if n <= 1 or gini(y) == 0:
        return (None, None, 0.0)
    parent = gini(y)

    for j in range(n_features):
        col = X[:,j]
        distinct_val = np.unique(col)
        if len(distinct_val) <=1 :
            continue
        thresholds = (distinct_val[:-1] + distinct_val[1:]) / 2
        for threshold in thresholds:
            left_mask = col <= threshold
            right_mask = ~left_mask
            n_left = np.sum(left_mask)
            n_right = n - n_left

            if n_left == 0 or n_right ==0:
                continue

            left_gini = gini(y[left_mask])
            right_gini = gini(y[right_mask])
            weighted_child_gini = (n_left * left_gini + n_right * right_gini) / n
            gain = float(parent - weighted_child_gini)

            if gain > best_gain:
                best_gain = gain
                best_feature = j
                best_threshold = float(threshold)

        if best_feature is None:
            return (None, None, 0.0)

    return (best_feature, best_threshold, best_gain)

# Step 3 - grow_tree (not yet solved)
# TODO: implement

# Step 4 - predict_tree (not yet solved)
# TODO: implement

# Step 5 - fit_sklearn_tree (not yet solved)
# TODO: implement

# Step 6 - sklearn_splits (not yet solved)
# TODO: implement

# Step 7 - compare_trees (not yet solved)
# TODO: implement

# Step 8 - moons_data (not yet solved)
# TODO: implement

# Step 9 - overfit_vs_regularized (not yet solved)
# TODO: implement

# Step 10 - rotation_sensitivity (not yet solved)
# TODO: implement

# Step 11 - regression_tree (not yet solved)
# TODO: implement

# Step 12 - tree_rules (not yet solved)
# TODO: implement

# Step 13 - save_and_reload_tree (not yet solved)
# TODO: implement

# Step 14 - predict_species (not yet solved)
# TODO: implement

