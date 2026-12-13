"""Compare the vectorised objective and threshold optimisation with the
original loop implementations, which are kept here as the reference."""

import numpy as np
import pytest
import xgboost as xgb

import models.xgbord as xgbord_module
from models.xgbord import XGBORD, make_custom_obj


def loop_custom_obj(Q, thresholds, class_weights):
    def logat_obj(preds, dtrain):
        y = dtrain.get_label().astype(int)

        grad = np.zeros(len(y))
        hess = np.zeros(len(y))
        for i, y_i in enumerate(y):
            for q in range(y_i):
                grad[i] -= 1.0 / (1 + np.exp(preds[i] - thresholds[q]))
                hess[i] += np.exp(preds[i] - thresholds[q]) / (
                    (1 + np.exp(preds[i] - thresholds[q])) ** 2
                )
            for q in range(y_i, Q - 1):
                grad[i] += 1.0 / (1 + np.exp(thresholds[q] - preds[i]))
                hess[i] += np.exp(thresholds[q] - preds[i]) / (
                    (1 + np.exp(thresholds[q] - preds[i])) ** 2
                )
            grad[i] *= class_weights[y_i]
            hess[i] *= class_weights[y_i]

        return grad, hess

    return logat_obj


class LoopXGBORD(XGBORD):
    """XGBORD with the original loop implementation of optimize_thresholds."""

    def optimize_thresholds(self, X, y):
        if self.lbfgs_optimizer:
            from scipy.optimize import minimize

            projections = self.booster.predict(xgb.DMatrix(X))
            y_int = y.astype(int)
            n_thresholds = self._n_classes - 1

            def objective_and_grad(thresholds):
                loss = 0.0
                grad = np.zeros(n_thresholds)

                for i, y_i in enumerate(y_int):
                    f_i = projections[i]
                    for q in range(n_thresholds):
                        if q < y_i:
                            z = f_i - thresholds[q]
                            sig = 1.0 / (1.0 + np.exp(-z))
                            loss -= np.log(sig + 1e-15)
                            grad[q] += sig - 1
                        else:
                            z = thresholds[q] - f_i
                            sig = 1.0 / (1.0 + np.exp(-z))
                            loss -= np.log(sig + 1e-15)
                            grad[q] -= sig - 1

                return loss, grad

            result = minimize(
                objective_and_grad,
                x0=self.thresholds.copy(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 100, "ftol": 1e-12, "gtol": 1e-8},
            )
            self.thresholds = result.x
        else:
            if self.optimize_thresholds_learning_rate == "same":
                ot_learning_rate = self.learning_rate
            else:
                ot_learning_rate = self.optimize_thresholds_learning_rate

            projections = self.booster.predict(xgb.DMatrix(X))
            for i, y_i in enumerate(y.astype(int)):
                for q in range(y_i):
                    thresholds_q_grad = 1.0 / (
                        1.0 + np.exp(projections[i] - self.thresholds[q])
                    )
                    self.thresholds[q] = self.thresholds[q] - (
                        ot_learning_rate * thresholds_q_grad
                    )
                for q in range(y_i, self._n_classes - 1):
                    thresholds_q_grad = -1.0 / (
                        1.0 + np.exp(self.thresholds[q] - projections[i])
                    )
                    self.thresholds[q] = self.thresholds[q] - (
                        ot_learning_rate * thresholds_q_grad
                    )
        return self


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n, n_classes = 400, 5
    X = rng.normal(size=(n, 4))
    latent = 1.5 * X[:, 0] - X[:, 1] + 0.7 * rng.normal(size=n)
    y = np.digitize(latent, np.quantile(latent, np.linspace(0, 1, n_classes + 1)[1:-1]))
    assert len(np.unique(y)) == n_classes
    return X, y


@pytest.mark.parametrize("n_classes", [2, 3, 7])
@pytest.mark.parametrize("weighted", [False, True])
def test_objective_matches_loop_implementation(n_classes, weighted):
    rng = np.random.default_rng(n_classes)
    n = 200
    y = rng.integers(0, n_classes, size=n)
    preds = rng.normal(scale=3.0, size=n).astype(np.float32)
    thresholds = np.sort(rng.normal(size=n_classes - 1))
    class_weights = rng.uniform(0.5, 2.0, n_classes) if weighted else np.ones(n_classes)
    dtrain = xgb.DMatrix(rng.normal(size=(n, 2)), label=y)

    grad, hess = make_custom_obj(n_classes, thresholds, class_weights)(preds, dtrain)
    grad_ref, hess_ref = loop_custom_obj(n_classes, thresholds, class_weights)(
        preds, dtrain
    )

    assert grad.shape == hess.shape == (n,)
    np.testing.assert_allclose(grad, grad_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(hess, hess_ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("lbfgs", [False, True])
@pytest.mark.parametrize("method", ["none", "opt_thresh", "lat_med"])
def test_seeded_fit_matches_loop_implementation(method, lbfgs, data, monkeypatch):
    X, y = data
    params = dict(
        n_estimators=15,
        max_depth=3,
        thresholds_method=method,
        lbfgs_optimizer=lbfgs,
        balanced_class_weights=True,
        random_state=0,
    )
    new = XGBORD(**params).fit(X, y)

    monkeypatch.setattr(xgbord_module, "make_custom_obj", loop_custom_obj)
    reference = LoopXGBORD(**params).fit(X, y)

    np.testing.assert_allclose(new.thresholds, reference.thresholds, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(new.predict(X), reference.predict(X))
    np.testing.assert_allclose(
        new.booster.predict(xgb.DMatrix(X)),
        reference.booster.predict(xgb.DMatrix(X)),
        rtol=0,
        atol=1e-6,
    )
