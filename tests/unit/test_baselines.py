from ads_ml.models.baselines import ConstantCTR
from ads_ml.evaluation.metrics import log_loss, normalized_entropy, calibration_ratio


def test_constant_ctr_matches_training_rate():
    train = [1, 0, 0, 0]
    predictor = ConstantCTR().fit(train)
    p = predictor.predict_proba([None] * 4)[:, 1]
    assert p.tolist() == [0.25] * 4
    assert normalized_entropy([1, 0, 0, 0], p, 0.25) == 1.0
    assert calibration_ratio([1, 0, 0, 0], p) == 1.0
    assert log_loss([1, 0, 0, 0], p) > 0
