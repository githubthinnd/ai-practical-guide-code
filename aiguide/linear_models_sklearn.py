"""Compare the from-scratch linear models with scikit-learn (pinned in pyproject.toml).

scikit-learn parameterizes the penalties differently from the chapter:
  Ridge:  ||y - Xw||^2 + alpha ||w||^2             -> alpha = lam
  Lasso:  (1/(2n)) ||y - Xw||^2 + alpha ||w||_1      -> alpha = lam / n
  LogisticRegression: L2-regularized by default (C=1.0); use penalty=None for plain MLE.
"""
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge

X_REG = np.array([[1.0], [2.0], [3.0], [4.0]])
Y_REG = np.array([2.0, 3.0, 5.0, 6.0])
X_CLF = np.arange(6, dtype=float).reshape(-1, 1)
Y_CLF = np.array([0, 0, 1, 0, 1, 1])


def sklearn_results() -> dict[str, list[float]]:
    n = len(Y_REG)
    out = {}
    for name, model in [
        ("ols", LinearRegression()),
        ("ridge", Ridge(alpha=1.0)),
        ("lasso", Lasso(alpha=2.0 / n, tol=1e-12, max_iter=100_000)),
    ]:
        model.fit(X_REG, Y_REG)
        out[name] = [float(model.intercept_), float(model.coef_[0])]
    clf = LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000).fit(X_CLF, Y_CLF)
    out["logistic"] = [float(clf.intercept_[0]), float(clf.coef_[0, 0])]
    return out


if __name__ == "__main__":
    for key, value in sklearn_results().items():
        print(f"{key:9s} intercept={value[0]:.6f} slope={value[1]:.6f}")
