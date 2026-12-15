"""Promise dates from quantiles, state-level bias, and permutation importance."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

from evaluate import load_orders, score
from train import (CATEGORICAL, FEATURES, REGIONS, TARGET, build_features, build_xgb,
                   fit_negbin, split, tune_glm)

QUANTILES = [0.5, 0.7, 0.8, 0.9, 0.95]

REGION_OF = {
    "AC": "North", "AP": "North", "AM": "North", "PA": "North", "RO": "North", "RR": "North", "TO": "North",
    "AL": "Northeast", "BA": "Northeast", "CE": "Northeast", "MA": "Northeast", "PB": "Northeast",
    "PE": "Northeast", "PI": "Northeast", "RN": "Northeast", "SE": "Northeast",
    "DF": "Center-West", "GO": "Center-West", "MT": "Center-West", "MS": "Center-West",
    "ES": "Southeast", "MG": "Southeast", "RJ": "Southeast", "SP": "Southeast",
    "PR": "South", "RS": "South", "SC": "South",
}


def shrink_to_region(negbin, nb_features, train, test, X_test, z_crit=1.96):
    """Set state effects that don't differ significantly from their region's order-weighted
    average (training fit) to that average; unseen states get their region's average."""
    names = ["const", *nb_features.get_feature_names_out()]
    beta = pd.Series(negbin.params, index=names)
    cov = pd.DataFrame(negbin.cov_params(), index=names, columns=names)
    beta_new = beta.copy()
    eta_extra = np.zeros(len(test))
    rows = []
    for col in ["customer_state", "seller_state"]:
        prefix = f"cat__{col}_"
        counts = train[col].value_counts()
        for region in sorted(set(REGION_OF.values())):
            states = [s for s in counts.index if REGION_OF[s] == region]
            if not states:
                continue
            w = counts[states] / counts[states].sum()
            a_mean = pd.Series(0.0, index=names)
            for s in states:
                if prefix + s in names:  # the reference (SP) has beta = 0, so it adds nothing
                    a_mean[prefix + s] = w[s]
            region_mean = a_mean @ beta
            for s in states:
                if prefix + s not in names:  # reference level: left unchanged
                    continue
                a = -a_mean.copy()
                a[prefix + s] += 1.0
                contrast = a @ beta
                z = contrast / np.sqrt(a @ cov @ a)
                to_region = abs(z) < z_crit
                if to_region:
                    beta_new[prefix + s] = region_mean
                rows.append({"feature": col, "state": s, "region": region, "n_train": counts[s],
                             "contrast": contrast, "z": z, "set_to_region": to_region})
            unseen = (~test[col].isin(counts.index)) & (test[col].map(REGION_OF) == region)
            eta_extra[unseen.to_numpy()] += region_mean
    eta = X_test @ beta_new.to_numpy() + eta_extra
    return np.exp(eta), pd.DataFrame(rows)

def negbin_quantiles(negbin, nb_alpha: float, X, taus: list[float]) -> dict[float, np.ndarray]:
    """Quantiles of the fitted NB2 distribution: r = 1/alpha, p = r / (r + mu)."""
    mu = negbin.predict(X)
    r = 1.0 / nb_alpha
    p = r / (r + mu)
    return {tau: nbinom.ppf(tau, r, p) for tau in taus}


def build_xgb_quantile(taus: list[float]):
    """XGBoost minimizing the pinball loss for several quantiles at once."""
    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=np.array(taus),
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


def promise_table(actual: pd.Series, preds: dict[float, pd.Series]) -> pd.DataFrame:
    rows = {
        tau: {
            "mean_promise_days": pred.mean(),
            "late_share": (actual > pred).mean(),
            "mae_days": (pred - actual).abs().mean(),
        }
        for tau, pred in preds.items()
    }
    return pd.DataFrame(rows).T.rename_axis("tau")


def state_bias(actual: pd.Series, preds: dict[str, pd.Series], state: pd.Series) -> pd.DataFrame:
    """Test-period bias, actual-to-expected ratio and z-score by customer state."""
    out = []
    for name, pred in preds.items():
        g = pd.DataFrame({"state": state, "err": pred - actual, "y": actual, "yhat": pred}).groupby("state")
        s = pd.DataFrame({
            "n": g.size(),
            "bias": g["err"].mean(),
            "a_to_e": g["y"].sum() / g["yhat"].sum(),
            "z": g["err"].mean() / (g["err"].std() / np.sqrt(g.size())),
        })
        s["model"] = name  
        out.append(s)
    return pd.concat(out).reset_index()


def main() -> None:
    df = load_orders()
    train, test = split(df)
    actual = test[TARGET]
    print(f"train: {len(train):,} orders   test: {len(test):,} orders\n")

    # 1. Promise dates: quantile predictions vs the platform's promise
    platform = test["estimated_days"]
    print(f"platform: mean promise {platform.mean():.2f} days, late share {(actual > platform).mean():.3f}\n")

    nb_features, negbin, nb_alpha = fit_negbin(train)
    X_test_nb = sm.add_constant(nb_features.transform(test[FEATURES]), has_constant="add")
    nb_q = negbin_quantiles(negbin, nb_alpha, X_test_nb, QUANTILES)
    nb_table = promise_table(actual, {t: pd.Series(v, index=test.index) for t, v in nb_q.items()})
    print("Negative binomial quantiles:")
    print(nb_table.round(3), "\n")

    xgb_q = build_xgb_quantile(QUANTILES).fit(train[FEATURES], train[TARGET])
    q_pred = xgb_q.predict(test[FEATURES])
    xgb_table = promise_table(actual, {t: pd.Series(q_pred[:, j], index=test.index)
                                       for j, t in enumerate(QUANTILES)})
    print("XGBoost quantile regression:")
    print(xgb_table.round(3))
    crossing = (np.diff(q_pred, axis=1) < 0).any(axis=1).mean()
    print(f"share of orders with crossing quantiles: {crossing:.3%}\n")

    blanket = pd.Series(platform.mean(), index=test.index)
    for name, q in {"platform": platform,
                    "blanket_23.84": blanket,
                    "negbin_q90": pd.Series(nb_q[0.9], index=test.index)}.items():
        err = q - actual
        late = actual > q
        print(f"{name}: RMSE {np.sqrt((err ** 2).mean()):.3f}, bias {err.mean():.3f}, "
              f"error sd {err.std():.3f}, MAE {err.abs().mean():.3f}, "
              f"late share {late.mean():.3f}, mean days late when late {(actual - q)[late].mean():.2f}")

    # 2. State-level bias of the mean models
    glm = tune_glm(train).best_estimator_
    xgb = build_xgb().fit(train[FEATURES], train[TARGET])
    mean_preds = {
        "gamma_glm": pd.Series(glm.predict(test[FEATURES]), index=test.index),
        "negbin_glm": pd.Series(negbin.predict(X_test_nb), index=test.index),
        "xgboost": pd.Series(xgb.predict(test[FEATURES]), index=test.index),
    }
    sb = state_bias(actual, mean_preds, test["customer_state"])
    print("Bias by customer state (days, prediction minus actual):")
    bias_wide = sb.pivot(index="state", columns="model", values="bias")
    bias_wide.insert(0, "n", sb.groupby("state")["n"].first())
    print(bias_wide.sort_values("n", ascending=False).round(2), "\n")
    print("States with |z| > 2 (bias unlikely to be noise):")
    print(sb.assign(flag=sb["z"].abs() > 2).groupby("model")["flag"].sum(), "\n")

    # 3. Permutation importance on the test set (increase in MAE when a feature is shuffled)
    for name, model in [("gamma_glm", glm), ("xgboost", xgb)]:
        pi = permutation_importance(model, test[FEATURES], actual, scoring="neg_mean_absolute_error",
                                    n_repeats=3, random_state=0, n_jobs=-1)
        imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
        print(f"Permutation importance, {name} (MAE increase in days):")
        print(imp.round(3), "\n")

     # 4. NB with each state tested against its region's average
    mu_region, contrasts = shrink_to_region(negbin, nb_features, train, test, X_test_nb)
    print("State vs. region contrasts (training fit):")
    print(contrasts.round(3).to_string(index=False), "\n")
    print(f"states set to their region's average: {contrasts['set_to_region'].sum()} of {len(contrasts)}\n")

    compare = {"negbin_glm": mean_preds["negbin_glm"],
               "negbin_region": pd.Series(mu_region, index=test.index)}
    sb2 = state_bias(actual, compare, test["customer_state"])
    r = 1.0 / nb_alpha
    for name, pred in compare.items():
        s = score(actual, pred)
        sb_m = sb2[sb2["model"] == name]
        w_abs = (sb_m["n"] * sb_m["bias"].abs()).sum() / sb_m["n"].sum()
        q90 = nbinom.ppf(0.9, r, r / (r + pred.to_numpy()))
        print(f"{name}: MAE {s['mae_days']:.3f}, bias {s['bias_days']:.3f}, "
              f"weighted |state bias| {w_abs:.3f}, tau=0.9 promise {q90.mean():.2f} days, "
              f"late {(actual.to_numpy() > q90).mean():.3f}")

if __name__ == "__main__":
    main()

