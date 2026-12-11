"""Validation and identity for trusted local model artifacts."""
from hashlib import sha256
from io import BytesIO
from uuid import uuid4

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from shared.features import FEATURE_NAMES, transform_features
from shared.inference_contracts import REGION

LEGACY_SHA = '5778f1e42163c0ba6941dc7629f244ac50552d65e4ef84fa658687ffec7adadc'
COMPARATIVE_SHA = 'd71210cfa4efda3f9e91cab7d75a1e3091113fb245d7b9c738d9eeb391e31797'
THRESHOLD_METHOD = '95th percentile of reference training scores'
# These representative inputs catch unusable pipelines at startup. A passing
# smoke inference does not validate the complete supported input domain.
SMOKE_FEATURES = transform_features([3, 5.35], [0, 30.63])


def artifact_identity(*parts):
    digest = sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, 'big'))
        digest.update(part)
    return {'model_fingerprint': digest.hexdigest(), 'load_id': uuid4().hex}


def validate_calibration(scores, threshold, count):
    scores = np.asarray(scores, dtype=float)
    if (scores.shape != (count,) or not np.isfinite(scores).all()
            or np.any(np.diff(scores) < 0)
            or isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not np.isclose(np.quantile(scores, .95), threshold, rtol=0, atol=1e-12)):
        raise ValueError('Invalid reference calibration')


def load_forest(path, *, version, dataset, reference_count, holdout_count=753):
    # Read and fingerprint the same bytes that are deserialized. Only trusted local bundles are supported.
    raw = path.read_bytes()
    bundle = joblib.load(BytesIO(raw))
    model, scaler = bundle['model'], bundle['scaler']
    meta = bundle['metadata']
    expected = {
        'model_type': 'IsolationForest', 'model_version': version, 'reference_region': REGION,
        'training_data_sha256': dataset, 'features': FEATURE_NAMES, 'train_count': reference_count,
        'validation_count': holdout_count, 'threshold_method': THRESHOLD_METHOD,
        'score_direction': 'higher_is_more_unusual',
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError('Unexpected Isolation Forest metadata')
    if any(not isinstance(meta.get(key), str) or not meta[key] for key in ('trained_utc', 'measurement_caution')):
        raise ValueError('Missing Isolation Forest metadata')
    if not isinstance(model, IsolationForest) or not isinstance(scaler, StandardScaler):
        raise ValueError('Invalid Isolation Forest pipeline')
    check_is_fitted(scaler, ['mean_', 'var_', 'scale_', 'n_features_in_'])
    check_is_fitted(model, ['estimators_', 'offset_', 'n_features_in_'])
    if (scaler.n_features_in_ != 2 or model.n_features_in_ != 2 or not model.estimators_
            or not scaler.with_mean or not scaler.with_std
            or any(np.shape(p) != (2,) or not np.isfinite(p).all()
                   for p in (scaler.mean_, scaler.var_, scaler.scale_))
            or np.any(scaler.scale_ <= 0) or np.any(scaler.var_ < 0) or not np.isfinite(model.offset_)):
        raise ValueError('Invalid Isolation Forest fitted parameters')
    for estimator in model.estimators_:
        tree = estimator.tree_
        if any(not np.isfinite(p).all() for p in (tree.threshold, tree.value, tree.impurity)):
            raise ValueError('Nonfinite Isolation Forest tree')
    validate_calibration(bundle['reference_scores_sorted'], meta['threshold'], reference_count)
    transformed = scaler.transform(SMOKE_FEATURES)
    scores = model.score_samples(transformed)
    if (transformed.shape != SMOKE_FEATURES.shape or scores.shape != (len(SMOKE_FEATURES),)
            or not np.isfinite(transformed).all() or not np.isfinite(scores).all()):
        raise ValueError('Isolation Forest smoke inference failed')
    return {**bundle, 'metadata': {**meta, **artifact_identity(raw)}}
