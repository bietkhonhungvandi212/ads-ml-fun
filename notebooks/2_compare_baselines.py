# 2. Compare logistic-regression preprocessing choices

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ads_ml.data import load_avazu_sample, time_split
from ads_ml.evaluation.metrics import calibration_ratio, log_loss, normalized_entropy
from ads_ml.features.preprocessing import make_preprocess
from ads_ml.models.baseline_lr import build_model, coefficient_summary, train_and_report


def print_coefficient_summary(name, model, n=10):
    coefficients = coefficient_summary(model).round(4)
    print(f"\\n{name}: largest positive coefficients")
    print(coefficients.head(n))
    print(f"{name}: largest negative coefficients")
    print(coefficients.tail(n).sort_values("coefficient"))


def target_encode_fit(df, y, categorical, alpha):
    global_ctr = float(y.mean())
    stats = {}
    for column in categorical:
        grouped = pd.DataFrame({"value": df[column], "target": y}).groupby("value")["target"]
        counts = grouped.count()
        means = grouped.mean()
        stats[column] = (counts * means + alpha * global_ctr) / (counts + alpha)
    return global_ctr, stats


def target_encode_transform(df, categorical, global_ctr, stats):
    encoded = pd.DataFrame(index=df.index)
    for column in categorical:
        encoded[column] = df[column].map(stats[column]).fillna(global_ctr)
    return encoded


def target_encode_oof(train_df, categorical, alpha, n_splits=5, seed=42):
    y = train_df["click"]
    oof = pd.DataFrame(index=train_df.index, columns=categorical, dtype=float)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, holdout_idx in splitter.split(train_df, y):
        global_ctr, stats = target_encode_fit(
            train_df.iloc[fit_idx], y.iloc[fit_idx], categorical, alpha
        )
        oof.iloc[holdout_idx] = target_encode_transform(
            train_df.iloc[holdout_idx], categorical, global_ctr, stats
        ).to_numpy()
    return oof


def target_encode_features(df, numeric, categorical, global_ctr, stats, scaler=None):
    encoded = target_encode_transform(df, categorical, global_ctr, stats)
    features = pd.concat([df[numeric].astype(float), encoded], axis=1)
    if scaler is not None:
        features.loc[:, :] = scaler.transform(features)
    return features


def target_encoded_report(model, train_features, valid_features, train_df, valid_df):
    train_p = model.predict_proba(train_features)[:, 1]
    valid_p = model.predict_proba(valid_features)[:, 1]
    train_ctr = float(train_df["click"].mean())

    def metrics(y, probabilities):
        return {
            "log_loss": log_loss(y, probabilities),
            "ne": normalized_entropy(y, probabilities, train_ctr),
            "calibration_ratio": calibration_ratio(y, probabilities),
            "auc": roc_auc_score(y, probabilities),
        }

    return {"train": metrics(train_df["click"], train_p),
            "valid": metrics(valid_df["click"], valid_p)}


# A fixed-rate sample from every chunk represents all ten days.
df = load_avazu_sample(fraction=0.001, chunksize=500_000, seed=42)
train_df, valid_df, test_df = time_split(df)
print(df.shape)
for name, part in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
    print(name, len(part), round(part["click"].mean(), 4))

one_hot_model = build_model(make_preprocess(train_df))
one_hot_report = train_and_report(one_hot_model, train_df, valid_df)
print("one-hot", one_hot_report)

high_cardinality = ["device_ip", "device_id", "device_model", "site_id", "site_domain", "app_id"]
hash_model = build_model(make_preprocess(
    train_df, high_cardinality=high_cardinality, n_features=2**16
))
hash_report = train_and_report(hash_model, train_df, valid_df)
print("hashed", hash_report)

categorical = train_df.drop(columns=["click", "id"], errors="ignore").select_dtypes(
    exclude="number"
).columns.tolist()
numeric = train_df.drop(columns=["click", "id"], errors="ignore").select_dtypes(
    include="number"
).columns.tolist()

# Reuse these exact five folds for each alpha; only smoothing changes.
alphas = [1, 10, 100]
target_encoded_results = {}
target_encoded_models = {}
for alpha in alphas:
    train_oof = target_encode_oof(train_df, categorical, alpha, n_splits=5, seed=42)
    full_ctr, full_stats = target_encode_fit(train_df, train_df["click"], categorical, alpha)
    valid_encoded = target_encode_transform(valid_df, categorical, full_ctr, full_stats)
    train_features = pd.concat([train_df[numeric].astype(float), train_oof], axis=1)
    valid_features = pd.concat([valid_df[numeric].astype(float), valid_encoded], axis=1)
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    valid_features = scaler.transform(valid_features)
    model = LogisticRegression(max_iter=1000, solver="lbfgs")
    model.fit(train_features, train_df["click"])
    target_encoded_models[alpha] = (model, scaler, full_ctr, full_stats)
    target_encoded_results[alpha] = target_encoded_report(
        model, train_features, valid_features, train_df, valid_df
    )

print("target-encoded validation results")
for alpha, report in target_encoded_results.items():
    print(alpha, report["valid"])
best_alpha = min(
    target_encoded_results, key=lambda alpha: target_encoded_results[alpha]["valid"]["log_loss"]
)
print("best alpha:", best_alpha)

print_coefficient_summary("one-hot", one_hot_model)
print_coefficient_summary("hashed", hash_model)

# Evaluate the selected alpha on the untouched test day only after validation selection.
selected_model, selected_scaler, selected_ctr, selected_stats = target_encoded_models[best_alpha]
selected_train = target_encode_features(
    train_df, numeric, categorical, selected_ctr, selected_stats, selected_scaler
)
selected_valid = target_encode_features(
    valid_df, numeric, categorical, selected_ctr, selected_stats, selected_scaler
)
selected_test = target_encode_features(
    test_df, numeric, categorical, selected_ctr, selected_stats, selected_scaler
)
# Keep the model trained on leakage-safe OOF encodings. Validation/test use full-train
# statistics, which matches the serving-time encoder without target leakage.
print("selected target-encoded", target_encoded_report(
    selected_model, selected_train, selected_valid, train_df, valid_df
))
test_p = selected_model.predict_proba(selected_test)[:, 1]
print("selected target-encoded test", {
    "log_loss": log_loss(test_df["click"], test_p),
    "ne": normalized_entropy(test_df["click"], test_p, selected_ctr),
    "calibration_ratio": calibration_ratio(test_df["click"], test_p),
    "auc": roc_auc_score(test_df["click"], test_p),
})
