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

# Step 3 - grow_tree
def grow_tree(X, y, max_depth=2, min_samples_leaf=1, depth=0):
    # TODO: recursive CART with nested dicts; leaves hold the majority class.
    
    n, n_features = X.shape

    classes, counts = np.unique(y, return_counts=True)
    # np.unique sorts classes ascending, so np.argmax selects the smallest class on ties
    majority_class = int(classes[np.argmax(counts)])

    if len(classes) == 1 or depth >= max_depth:
        return {"leaf": True, "value": majority_class, "n": int(n)}

    if min_samples_leaf == 1:
        best_feature, best_threshold, best_gain = best_split(X, y)
    else:
        parent_gini = gini(y)
        best_feature = None
        best_threshold = None
        best_gain = 0.0

        for j in range(n_features):
            col = X[:, j]
            distinct_vals = np.unique(col)
            if len(distinct_vals) <= 1:
                continue

            thresholds = (distinct_vals[:-1] + distinct_vals[1:]) / 2.0

            for threshold in thresholds:
                left_mask = col <= threshold
                n_left = int(np.sum(left_mask))
                n_right = n - n_left

                if n_left < min_samples_leaf or n_right < min_samples_leaf:
                    continue

                left_gini = gini(y[left_mask])
                right_gini = gini(y[~left_mask])
                weighted_child_gini = (n_left * left_gini + n_right * right_gini) / n
                gain = float(parent_gini - weighted_child_gini)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = j
                    best_threshold = float(threshold)

    if best_feature is None or best_gain <= 0.0:
        return {"leaf": True, "value": majority_class, "n": int(n)}

    left_mask = X[:, best_feature] <= best_threshold
    left_subtree = grow_tree(
        X[left_mask],
        y[left_mask],
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        depth=depth + 1,
    )
    right_subtree = grow_tree(
        X[~left_mask],
        y[~left_mask],
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        depth=depth + 1,
    )

    return {
        "leaf": False,
        "feature": best_feature,
        "threshold": best_threshold,
        "n": int(n),
        "left": left_subtree,
        "right": right_subtree,
    }

# Step 4 - predict_tree
def predict_tree(tree, X):
    # TODO: walk the dict tree per row; return an int array of leaf values.
    
    pred = []
    for row in X:
        node = tree
        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        pred.append(node["value"])
    return np.array(pred, dtype=int)

# Step 5 - fit_sklearn_tree
from sklearn.tree import DecisionTreeClassifier
def fit_sklearn_tree(X, y, max_depth=2, min_samples_leaf=1, random_state=42):
    # TODO: fit and return DecisionTreeClassifier(max_depth, min_samples_leaf, random_state).
    s = DecisionTreeClassifier(criterion="gini",max_depth=max_depth,min_samples_leaf=min_samples_leaf,random_state=random_state)
    s.fit(X,y)
    return s

# Step 6 - sklearn_splits
def sklearn_splits(clf):
    # TODO: [(feature, threshold)] for internal nodes in node-index order, thresholds rounded to 3 decimals.
    tree = clf.tree_
    splits = []
    for i in range(tree.node_count):
        if tree.children_left[i] != -1:
            splits.append((int(tree.feature[i]), round(float(tree.threshold[i]), 3)))
    return splits

# Step 7 - compare_trees
def compare_trees(X, y, max_depth=2):
    # TODO: {'same_splits': bool, 'agreement': float, 'my_splits': [(feature, threshold), ...]}.
    mine = grow_tree(X, y, max_depth = max_depth, min_samples_leaf=1)
    sk_clf = fit_sklearn_tree(X, y, max_depth=max_depth, min_samples_leaf=1)
    my_splits = []
    def collect(node):
        if node["leaf"]:
            return
        my_splits.append((int(node["feature"]), round(node["threshold"], 3)))
        collect(node["left"])
        collect(node["right"])
    
    collect(mine)
    sk_splits = sklearn_splits(sk_clf)

    my_preds = predict_tree(mine, X)
    sk_preds = sk_clf.predict(X)
    agreement = float(np.mean(my_preds == sk_preds))

    return {
        "same_splits": my_splits == sk_splits,
        "agreement": agreement,
        "my_splits": my_splits,
    }

# Step 8 - moons_data
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

def moons_data(n_samples=300, noise=0.25, random_state=42, test_size=0.3):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

# Step 9 - overfit_vs_regularized
from sklearn.metrics import accuracy_score
def overfit_vs_regularized(X_train, X_test, y_train, y_test, min_samples_leaf=5):
    # TODO: {'free': {...}, 'regularized': {...}} with train_acc, test_acc, leaves for each.
    free_clf = fit_sklearn_tree(X_train, y_train, max_depth=None, min_samples_leaf=1)
    reg_clf = fit_sklearn_tree(X_train, y_train, max_depth=None, min_samples_leaf=min_samples_leaf)

    def summarize(clf):
        return {
            "train_acc": float(accuracy_score(y_train, clf.predict(X_train))),
            "test_acc": float(accuracy_score(y_test, clf.predict(X_test))),
            "leaves": int(clf.get_n_leaves()),
        }

    return {
        "free": summarize(free_clf),
        "regularized": summarize(reg_clf),
    }

# Step 10 - rotation_sensitivity
import numpy as np
def rotation_sensitivity(X_train, X_test, y_train, y_test, degrees=45.0, min_samples_leaf=5):
    # TODO: rotate the features, refit, compare test accuracies; return original_acc, rotated_acc, drop.
    theta = np.radians(degrees)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    R = np.array([
        [cos_t, -sin_t],
        [sin_t,  cos_t]
    ])

    X_train_rot = X_train @ R.T
    X_test_rot = X_test @ R.T

    clf_orig = fit_sklearn_tree(X_train, y_train, max_depth=None, min_samples_leaf=min_samples_leaf)
    clf_rot = fit_sklearn_tree(X_train_rot, y_train, max_depth=None, min_samples_leaf=min_samples_leaf)

    original_acc = float(clf_orig.score(X_test, y_test))
    rotated_acc = float(clf_rot.score(X_test_rot, y_test))
    drop = round(original_acc - rotated_acc, 4)

    return {
        "original_acc": original_acc,
        "rotated_acc": rotated_acc,
        "drop": drop,
    }

# Step 11 - regression_tree
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor

def regression_tree(X, y, max_depth=2, random_state=42):
    model = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    model.fit(X, y)
    preds = model.predict(X)
    return {
        "model": model,
        "n_distinct_predictions": int(len(np.unique(preds))),
        "train_mse": float(mean_squared_error(y, preds)),
    }

# Step 12 - tree_rules
import sklearn
def tree_rules(clf, feature_names):
    # TODO: sklearn.tree.export_text with the given feature names.
    return sklearn.tree.export_text(clf, feature_names=feature_names)

# Step 13 - save_and_reload_tree (not yet solved)
# TODO: implement

# Step 14 - predict_species (not yet solved)
# TODO: implement

