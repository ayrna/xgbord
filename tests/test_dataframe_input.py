import numpy as np
import pandas as pd
import pytest

from models.xgbord import XGBORD

METHODS = ["none", "opt_thresh", "inp_med", "inp_mean", "lat_med"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n, n_classes = 300, 4
    X = rng.normal(size=(n, 3))
    latent = X[:, 0] + 0.5 * rng.normal(size=n)
    y = np.digitize(latent, np.quantile(latent, [0.25, 0.5, 0.75]))
    assert len(np.unique(y)) == n_classes
    return X, y


def _fit(method, X, y):
    return XGBORD(
        n_estimators=10, thresholds_method=method, random_state=0
    ).fit(X, y)


@pytest.mark.parametrize("method", METHODS)
def test_dataframe_matches_ndarray(method, data):
    X, y = data
    expected = _fit(method, X, y)
    model = _fit(method, pd.DataFrame(X, columns=["a", "b", "c"]), y)
    np.testing.assert_allclose(model.thresholds, expected.thresholds)
    np.testing.assert_array_equal(
        model.predict(pd.DataFrame(X, columns=["a", "b", "c"])), expected.predict(X)
    )


@pytest.mark.parametrize("method", METHODS)
def test_dataframe_and_series_with_shuffled_index(method, data):
    X, y = data
    index = np.random.default_rng(1).permutation(len(y)) + 100
    X_df = pd.DataFrame(X, columns=["a", "b", "c"], index=index)
    model = _fit(method, X_df, pd.Series(y, index=index))
    expected = _fit(method, X, y)
    np.testing.assert_allclose(model.thresholds, expected.thresholds)
    np.testing.assert_array_equal(model.predict(X_df), expected.predict(X))


@pytest.mark.parametrize("method", ["inp_med", "inp_mean"])
def test_dataframe_with_column_named_y_is_not_modified(method, data):
    X, y = data
    X_df = pd.DataFrame(X, columns=["y", "b", "c"])
    before = X_df.copy()
    _fit(method, X_df, y)
    pd.testing.assert_frame_equal(X_df, before)
