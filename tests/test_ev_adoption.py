import numpy as np
import pytest
from transport_market.analysis.ev_adoption import EVAdoptionModel

@pytest.fixture
def sample_ev_data():
    years = np.array([2015, 2016, 2017, 2018, 2019, 2020])
    # Roughly following a logistic curve
    shares = np.array([0.01, 0.02, 0.04, 0.07, 0.12, 0.18])
    return years, shares

def test_fit_logistic(sample_ev_data):
    years, shares = sample_ev_data
    model = EVAdoptionModel()
    model.fit_model(years, shares, model_type='logistic')

    assert model.params is not None
    assert len(model.params) == 3 # L, k, t0

    # Check predictions
    pred = model.predict(np.array([2021]))
    assert pred[0] > shares[-1] # Should be increasing

def test_fit_bass(sample_ev_data):
    years, shares = sample_ev_data
    model = EVAdoptionModel()
    model.fit_model(years, shares, model_type='bass')

    assert model.params is not None
    assert len(model.params) == 3 # p, q, M

    # Check predictions
    pred = model.predict(np.array([2021]))
    assert pred[0] > shares[-1] # Should be increasing

def test_predict_without_fit():
    model = EVAdoptionModel()
    with pytest.raises(ValueError):
        model.predict(np.array([2021]))
