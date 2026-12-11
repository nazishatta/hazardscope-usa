"""Request and response contracts shared by FastAPI and Streamlit."""
from datetime import datetime, timedelta
from math import isclose
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

REGION = 'california_bbox'
ORDERING = 'depth rows, magnitude columns; flattened row-major'


class RequestModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class EarthquakeRequest(RequestModel):
    magnitude: float = Field(ge=-2, le=10)
    depth_km: float = Field(ge=-20, le=750)
    reference_region: Literal['california_bbox']
    event_id: str | None = Field(default=None, max_length=100)


class SurfaceRequest(RequestModel):
    magnitude_min: float = Field(default=3.0, ge=-2, le=10)
    magnitude_max: float = Field(default=7.0, ge=-2, le=10)
    depth_min: float = Field(default=0.0, ge=-20, le=750)
    depth_max: float = Field(default=40.0, ge=-20, le=750)
    resolution: int = Field(default=35, ge=5, le=60)
    reference_region: Literal['california_bbox'] = REGION

    @model_validator(mode='after')
    def bounds(self):
        if self.magnitude_min >= self.magnitude_max or self.depth_min >= self.depth_max:
            raise ValueError('Minimum must be smaller than maximum')
        return self


Fingerprint = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
Percentile = Annotated[FiniteFloat, Field(ge=0, le=100)]
FeaturePair = Annotated[list[FiniteFloat], Field(min_length=2, max_length=2)]
SquaredError = Annotated[FiniteFloat, Field(ge=0)]
SquaredErrors = Annotated[list[SquaredError], Field(min_length=2, max_length=2)]
LAYERS = (2, 8, 1, 8, 2)


def validate_reconstruction_mse(score: float, errors: list[float]) -> None:
    # Inference reduces two float32 values. Allow one relative float32 epsilon
    # and half a subnormal step for rounding at zero during division by two.
    precision = np.finfo(np.float32)
    mean = errors[0] / 2 + errors[1] / 2
    if not isclose(score, mean, rel_tol=float(precision.eps),
                   abs_tol=float(precision.smallest_subnormal) / 2):
        raise ValueError('Reconstruction MSE does not match the mean squared feature errors')


class ModelIdentity(BaseModel):
    model_config = ConfigDict(strict=True)
    model_version: Annotated[str, Field(min_length=1)]
    model_fingerprint: Fingerprint
    threshold: FiniteFloat


class ActiveModel(ModelIdentity):
    load_id: Annotated[str, Field(pattern=r'^[0-9a-f]{32}$')]


class LegacyModel(ActiveModel):
    reference_region: Literal['california_bbox']
    trained_utc: str
    training_data_sha256: Fingerprint
    features: list[str]
    threshold_method: str


class ComparativeModels(BaseModel):
    model_config = ConfigDict(strict=True)
    status: Literal['ready']
    reference_region: Literal['california_bbox']
    isolation_forest: ActiveModel
    autoencoder: ActiveModel


class NoveltyResult(ModelIdentity):
    model_config = ConfigDict(strict=True, extra='forbid')
    anomaly_score: FiniteFloat
    reference_score_percentile: Percentile
    classification: Literal['unusual_in_reference', 'within_reference_range']

    @model_validator(mode='after')
    def classification_matches_score(self):
        if (self.classification == 'unusual_in_reference') != (self.anomaly_score >= self.threshold):
            raise ValueError('Classification does not match score and threshold')
        return self


class PredictionResponse(NoveltyResult):
    event_id: str | None
    reference_region: Literal['california_bbox']
    magnitude: FiniteFloat
    depth_km: FiniteFloat
    score_direction: Literal['higher_is_more_unusual']
    threshold_method: str
    interpretation_caution: str
    observed_or_hypothetical: Literal['observed_record_not_verified_by_api', 'hypothetical_input']


    @model_validator(mode='after')
    def validate_event_origin(self):
        kind = 'observed_record_not_verified_by_api' if self.event_id else 'hypothetical_input'
        if self.observed_or_hypothetical != kind:
            raise ValueError('Response event provenance is inconsistent')
        return self


class AutoencoderPrediction(NoveltyResult):
    anomaly_score: SquaredError
    latent_1: FiniteFloat
    reconstructed_magnitude: FiniteFloat
    reconstructed_log_depth: FiniteFloat
    standardized_squared_errors: SquaredErrors

    @model_validator(mode='after')
    def validate_mse(self):
        validate_reconstruction_mse(self.anomaly_score, self.standardized_squared_errors)
        return self


class EventEcho(EarthquakeRequest):
    model_config = ConfigDict(strict=True)
    event_id: str | None


class SurfaceEcho(SurfaceRequest):
    model_config = ConfigDict(strict=True)
    magnitude_min: float
    magnitude_max: float
    depth_min: float
    depth_max: float
    resolution: int
    reference_region: Literal['california_bbox']


class InferenceResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    scope_warnings: list[str]
    caution: str


class ComparativeResponse(InferenceResponse):
    input: EventEcho
    isolation_forest: PredictionResponse
    autoencoder: AutoencoderPrediction


class ActivationResponse(InferenceResponse, ModelIdentity):
    input: EventEcho
    seed: Literal[42]
    layers: list[list[FiniteFloat]]
    weights: list[list[list[FiniteFloat]]]
    biases: list[list[FiniteFloat]]
    score: SquaredError
    reconstruction: FeaturePair
    errors: SquaredErrors

    @model_validator(mode='after')
    def validate_dimensions(self):
        if tuple(map(len, self.layers)) != LAYERS:
            raise ValueError('Unexpected activation layer widths')
        if tuple(map(len, self.biases)) != LAYERS[1:] or tuple(map(len, self.weights)) != LAYERS[1:]:
            raise ValueError('Unexpected network parameter dimensions')
        if any(len(row) != width for matrix, width in zip(self.weights, LAYERS) for row in matrix):
            raise ValueError('Unexpected network weight dimensions')
        validate_reconstruction_mse(self.score, self.errors)
        return self


class SurfaceScores(ModelIdentity):
    model_config = ConfigDict(strict=True, extra='forbid')
    scores: list[FiniteFloat]
    percentiles: list[Percentile]
    flagged: list[bool]


class AutoencoderSurfaceScores(SurfaceScores):
    scores: list[SquaredError]


class SurfaceResponse(InferenceResponse):
    input: SurfaceEcho
    generated_at_utc: str
    magnitude: list[FiniteFloat]
    depth_km: list[FiniteFloat]
    shape: Annotated[list[int], Field(min_length=2, max_length=2)]
    ordering: Literal['depth rows, magnitude columns; flattened row-major']
    isolation_forest: SurfaceScores
    autoencoder: AutoencoderSurfaceScores

    @model_validator(mode='after')
    def validate_grid(self):
        timestamp = datetime.fromisoformat(self.generated_at_utc)
        if timestamp.utcoffset() != timedelta(0):
            raise ValueError('Grid generation timestamp must be UTC')
        q = self.input
        if self.shape != [q.resolution, q.resolution]:
            raise ValueError('Unexpected grid shape')
        if (self.magnitude != np.linspace(q.magnitude_min, q.magnitude_max, q.resolution).tolist()
                or self.depth_km != np.linspace(q.depth_min, q.depth_max, q.resolution).tolist()):
            raise ValueError('Grid axes do not match the request')
        size = q.resolution ** 2
        for model in (self.isolation_forest, self.autoencoder):
            if not len(model.scores) == len(model.percentiles) == len(model.flagged) == size:
                raise ValueError('Unexpected flattened grid length')
            if any(flag != (score >= model.threshold) for score, flag in zip(model.scores, model.flagged)):
                raise ValueError('Grid flags do not match scores and threshold')
        return self


def match_model(result, expected):
    if result.model_dump(include=set(ModelIdentity.model_fields)) != expected.model_dump(
        include=set(ModelIdentity.model_fields)
    ):
        raise ValueError('Producing model does not match current metadata')


def match_event(result, payload):
    if result.model_dump(include=set(EarthquakeRequest.model_fields)) != EarthquakeRequest.model_validate(
        payload
    ).model_dump():
        raise ValueError('Response does not match submitted event')


def validate_prediction(raw, payload, model):
    result = PredictionResponse.model_validate(raw)
    match_event(result, payload)
    match_model(result, model)
    if result.threshold_method != model.threshold_method or result.reference_region != model.reference_region:
        raise ValueError('Response reference metadata does not match current metadata')
    return result.model_dump()


def validate_comparison(raw, payload, models):
    result = ComparativeResponse.model_validate(raw)
    match_event(result.input, payload)
    match_event(result.isolation_forest, payload)
    match_model(result.isolation_forest, models.isolation_forest)
    match_model(result.autoencoder, models.autoencoder)
    return result.model_dump()


def validate_activation(raw, payload, models):
    result = ActivationResponse.model_validate(raw)
    match_event(result.input, payload)
    match_model(result, models.autoencoder)
    return result.model_dump()


def validate_surface(raw, payload, models):
    result = SurfaceResponse.model_validate(raw)
    if result.input.model_dump() != SurfaceRequest.model_validate(payload).model_dump():
        raise ValueError('Response does not match submitted grid')
    match_model(result.isolation_forest, models.isolation_forest)
    match_model(result.autoencoder, models.autoencoder)
    return result.model_dump()
