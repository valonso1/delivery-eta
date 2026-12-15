"""Time-based split, a tuned Gamma GLM, a negative binomial GLM and XGBoost for delivery days."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from evaluate import load_orders, score

TRAIN_END = "2018-01-01"  # train: purchases before this date
TEST_END = "2018-08-01"  # test: purchases from TRAIN_END up to this date (later ones are censored)

NUMERIC = ["n_items", "n_sellers", "total_price", "total_freight", "total_weight_g", "total_volume_cm3"]
CATEGORICAL = ["customer_state", "seller_state", "purchase_dow", "purchase_month", "same_state"]
REGIONS = ["customer_region", "seller_region"]
FEATURES = NUMERIC + CATEGORICAL + REGIONS
TARGET = "delivery_days"

NB_REFERENCE = ["SP", "SP", 1.0, 1.0, False]  # dropped level per categorical feature (NB only)
GLM_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # L2 penalty grid for the Gamma GLM


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[df[TARGET] > 0]
    train = df[df["purchase_ts"] < TRAIN_END].sort_values("purchase_ts")
    test = df[(df["purchase_ts"] >= TRAIN_END) & (df["purchase_ts"] < TEST_END)]
    return train, test


def build_features(categorical: list[str], drop=None) -> ColumnTransformer:
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    encoder = OneHotEncoder(handle_unknown="ignore", drop=drop, sparse_output=False)
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", encoder, categorical)])


def tune_glm(train: pd.DataFrame) -> GridSearchCV:
    """Gamma GLM (states + regions) with the L2 penalty chosen by time-ordered CV on MAE."""
    pipeline = make_pipeline(build_features(CATEGORICAL + REGIONS), GammaRegressor(max_iter=1000))
    search = GridSearchCV(
        pipeline,
        param_grid={"gammaregressor__alpha": GLM_ALPHAS},
        cv=TimeSeriesSplit(n_splits=4),  # each fold validates on later orders than it trains on
        scoring="neg_mean_absolute_error",
    )
    return search.fit(train[FEATURES], train[TARGET])


def fit_negbin(train: pd.DataFrame):
    """NB2 GLM (states only), Var(y) = mu + alpha * mu^2, alpha from the Cameron-Trivedi regression."""
    features = build_features(CATEGORICAL, drop=NB_REFERENCE)
    X = sm.add_constant(features.fit_transform(train[FEATURES]), has_constant="add")
    y = np.round(train[TARGET]).to_numpy()  # delivery days as a count

    poisson = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    mu = poisson.mu
    alpha = sm.OLS(((y - mu) ** 2 - y) / mu, mu).fit().params[0]

    negbin = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
    return features, negbin, alpha


def build_xgb():
    """Gradient-boosted trees with the same Gamma deviance and log link as the GLM."""
    model = XGBRegressor(
        objective="reg:gamma",
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=0,
        n_jobs=-1,
    )
    return make_pipeline(build_features(CATEGORICAL + REGIONS), model)


def main() -> None:
    df = load_orders()
    train, test = split(df)
    print(f"train: {len(train):,} orders   test: {len(test):,} orders")

    for c in CATEGORICAL + REGIONS:
        unseen = test.loc[~test[c].isin(train[c].unique()), c]
        print(f"{c}: {'none' if unseen.empty else unseen.value_counts().to_dict()}")

    search = tune_glm(train)
    cv_mae = pd.Series(-search.cv_results_["mean_test_score"], index=GLM_ALPHAS, name="cv_mae")
    print("\nGamma GLM, cross-validated MAE by L2 penalty:")
    print(cv_mae.round(3))
    print(f"best alpha: {search.best_params_['gammaregressor__alpha']}")
    glm = search.best_estimator_

    nb_features, negbin, nb_alpha = fit_negbin(train)
    print(f"\nnegative binomial dispersion alpha: {nb_alpha:.3f}")

    xgb = build_xgb().fit(train[FEATURES], train[TARGET])

    X_test_nb = sm.add_constant(nb_features.transform(test[FEATURES]), has_constant="add")
    actual = test[TARGET]
    predictions = {
        "platform_estimate": test["estimated_days"],
        "train_average": pd.Series(train[TARGET].mean(), index=test.index),
        "gamma_glm": pd.Series(glm.predict(test[FEATURES]), index=test.index),
        "negbin_glm": pd.Series(negbin.predict(X_test_nb), index=test.index),
        "xgboost": pd.Series(xgb.predict(test[FEATURES]), index=test.index),
    }
    results = pd.DataFrame({name: score(actual, pred) for name, pred in predictions.items()}).T
    print()
    print(results.round(3))

#   Section for variable importance... for Gamma and NB only, xgboost uses some Shapley kind of thing...


    names = glm[:-1].get_feature_names_out()  # everything in the pipeline except the mode
    gamma_coefs = pd.Series(glm[-1].coef_, index=names)

    importance_df_gm = pd.DataFrame({'Feature': names,
                              'Importance': gamma_coefs
                             }).sort_values(by='Importance', ascending=False)

    
    with pd.option_context('display.max_rows', None,):
        print("importance in Gamma", importance_df_gm)

    nb_names = ["const", *nb_features.get_feature_names_out()]
    print(negbin.summary(xname=nb_names))

    train_bias = {
        "gamma_glm": (glm.predict(train[FEATURES]) - train[TARGET]).mean(),
        "xgboost": (xgb.predict(train[FEATURES]) - train[TARGET]).mean(),
    }
    print(pd.Series(train_bias).round(3))

if __name__ == "__main__":
    main()