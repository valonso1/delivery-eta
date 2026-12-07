"""Time-based split, a Gamma GLM and a negative binomial GLM for delivery days."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from evaluate import load_orders, score

TRAIN_END = "2018-01-01"  # train: purchases before this date
TEST_END = "2018-08-01"  # test: purchases from TRAIN_END up to this date (later ones are censored)

NUMERIC = ["n_items", "n_sellers", "total_price", "total_freight", "total_weight_g", "total_volume_cm3"]
CATEGORICAL = ["customer_state", "seller_state", "purchase_dow", "purchase_month", "same_state"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "delivery_days"


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[df[TARGET] > 0]
    train = df[df["purchase_ts"] < TRAIN_END]
    test = df[(df["purchase_ts"] >= TRAIN_END) & (df["purchase_ts"] < TEST_END)]
    return train, test


def build_features(drop: str | None = None) -> ColumnTransformer:
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    categorical = OneHotEncoder(handle_unknown="ignore", drop=drop, sparse_output=False)
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def build_glm():
    return make_pipeline(build_features(), GammaRegressor(alpha=1e-4, max_iter=1000))


def fit_negbin(train: pd.DataFrame):
    """NB2 GLM, Var(y) = mu + alpha * mu^2, with alpha from the Cameron-Trivedi regression."""
    NB_REFERENCE = ["SP", "SP", 1.0, 1.0, False]  # dropped level per categorical feature
    features = build_features(drop=NB_REFERENCE) # drop one level per category: model has an intercept
    X = sm.add_constant(features.fit_transform(train[FEATURES]), has_constant="add")
    y = np.round(train[TARGET]).to_numpy()  # delivery days as a count

    poisson = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    mu = poisson.mu
    alpha = sm.OLS(((y - mu) ** 2 - y) / mu, mu).fit().params[0]

    negbin = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
    return features, negbin, alpha


def main() -> None:
    df = load_orders()
    train, test = split(df)
    print(f"train: {len(train):,} orders   test: {len(test):,} orders")

    train_sorted = train.sort_values("purchase_ts")
    search = GridSearchCV(
    build_glm(),
    param_grid={"gammaregressor__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0]},
    cv=TimeSeriesSplit(n_splits=4),
    scoring="neg_mean_absolute_error",
    )
    search.fit(train_sorted[FEATURES], train_sorted[TARGET])
    print(search.best_params_, -search.best_score_)
    
    # OLD VERSION with essentially no L2 -->> glm = build_glm().fit(train[FEATURES], train[TARGET])

    nb_features, negbin, alpha = fit_negbin(train)
    print(f"negative binomial alpha: {alpha:.3f}\n")

    X_test_nb = sm.add_constant(nb_features.transform(test[FEATURES]), has_constant="add")
    actual = test[TARGET]
    predictions = {
        "platform_estimate": test["estimated_days"],
        "train_average": pd.Series(train[TARGET].mean(), index=test.index),
        "gamma_glm": pd.Series(search.predict(test[FEATURES]), index=test.index),
        "negbin_glm": pd.Series(negbin.predict(X_test_nb), index=test.index),
    }
    results = pd.DataFrame({name: score(actual, pred) for name, pred in predictions.items()}).T
    print(results.round(3))

    #importance in both models, dropped for Gamma now after adding the Alpha L2 search grid

    #names = glm[:-1].get_feature_names_out()  # everything in the pipeline except the mode
    #gamma_coefs = pd.Series(glm[-1].coef_, index=names)

    #importance_df_gm = pd.DataFrame({'Feature': names,
    #                          'Importance': gamma_coefs
    #                         }).sort_values(by='Importance', ascending=False)

    
    #with pd.option_context('display.max_rows', None,):
    #    print("importance in Gamma", importance_df_gm)

    # for NB

    for c in CATEGORICAL:
        unseen = test.loc[~test[c].isin(train[c].unique()), c]
        if unseen.empty:
            print(f"{c}: none")
        else:
            print(f"{c}: {unseen.value_counts().to_dict()}")

    nb_names = ["const", *nb_features.get_feature_names_out()]
    print(negbin.summary(xname=nb_names))
    



if __name__ == "__main__":
    main()