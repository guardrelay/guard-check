"""Pydantic v2 contracts for Guard Check API, SSE events, reports, comparisons, and internal telemetry."""
from __future__ import annotations

from typing import Any, Literal
import re
from pydantic import BaseModel, Field, field_validator

VerdictStatus = Literal["verified", "suspected_substitution", "incomplete", "connection_error"]
DetectorStatus = Literal["pass", "fail", "warn", "info", "skip"]
ProtocolKind = Literal["auto", "anthropic_messages", "openai_chat", "openai_responses", "gemini_native"]
CheckMode = Literal["quick", "full", "visual"]
VisualTestKind = Literal["pelican", "hexagon_ball", "analog_clock", "weather_card"]

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+\[\]-]{0,159}$")
_API_KEY_ASCII_RE = re.compile(r"^[\x21-\x7e]{1,512}$")


def validate_model_name(raw: str) -> str:
    val = (raw or "").strip()
    if not val or len(val) > 160 or not _MODEL_ID_RE.match(val):
        raise ValueError("Invalid model identifier: only letters, digits, and . _ : / @ + [ ] - are allowed.")
    if ".." in val or "//" in val or val.endswith("/"):
        raise ValueError("Invalid model identifier: path traversal or empty segments are not allowed.")
    return val


def validate_api_key_ascii(raw: str) -> str:
    val = (raw or "").strip()
    if not val or len(val) > 512 or not _API_KEY_ASCII_RE.match(val):
        raise ValueError("Invalid API key: must contain only visible ASCII characters without spaces or line breaks.")
    return val


class CheckRequest(BaseModel):
    base_url: str = Field(..., min_length=4, max_length=512)
    api_key: str = Field(..., min_length=1, max_length=512)
    model: str = Field(..., min_length=1, max_length=160)
    protocol: ProtocolKind = "auto"
    mode: CheckMode = "full"
    include_long_context: bool = False
    visual_test: VisualTestKind | None = "pelican"
    visual_tests: list[VisualTestKind] | None = None
    reveal_host: bool = False
    lang: Literal["ru", "en"] = "ru"
    save_report: bool = True

    @field_validator("model")
    @classmethod
    def _v_model(cls, v: str) -> str:
        return validate_model_name(v)

    @field_validator("api_key")
    @classmethod
    def _v_api_key(cls, v: str) -> str:
        return validate_api_key_ascii(v)

    def resolved_visual_tests(self) -> list[VisualTestKind]:
        if self.visual_tests is not None:
            seen: list[VisualTestKind] = []
            for v in self.visual_tests:
                if v not in seen:
                    seen.append(v)
            return seen[:4]
        if self.visual_test is not None:
            return [self.visual_test]
        return []


class VisualRequest(BaseModel):
    base_url: str = Field(..., min_length=4, max_length=512)
    api_key: str = Field(..., min_length=1, max_length=512)
    model: str = Field(..., min_length=1, max_length=160)
    protocol: ProtocolKind = "auto"
    test_kind: VisualTestKind = "pelican"
    reveal_host: bool = False
    lang: Literal["ru", "en"] = "ru"

    @field_validator("model")
    @classmethod
    def _v_model(cls, v: str) -> str:
        return validate_model_name(v)

    @field_validator("api_key")
    @classmethod
    def _v_api_key(cls, v: str) -> str:
        return validate_api_key_ascii(v)


class DiscoverModelsRequest(BaseModel):
    base_url: str = Field(..., min_length=4, max_length=512)
    api_key: str = Field(..., min_length=1, max_length=512)
    protocol: ProtocolKind = "auto"

    @field_validator("api_key")
    @classmethod
    def _v_api_key(cls, v: str) -> str:
        return validate_api_key_ascii(v)


class EstimateRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=160)
    mode: CheckMode = "full"
    include_long_context: bool = False
    visual_test: VisualTestKind | None = "pelican"
    visual_tests: list[VisualTestKind] | None = None

    @field_validator("model")
    @classmethod
    def _v_model(cls, v: str) -> str:
        return validate_model_name(v)


class PauseRequest(BaseModel):
    paused: bool


class DetectorResult(BaseModel):
    id: str
    layer: int = Field(..., ge=1, le=6)
    name_ru: str
    name_en: str
    status: DetectorStatus
    weight: float = 0.0
    score: float | None = None
    summary_ru: str
    summary_en: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class LayerSummary(BaseModel):
    layer: int = Field(..., ge=1, le=6)
    key: str
    title_ru: str
    title_en: str
    status: DetectorStatus
    score: float | None = None
    weight: float = 0.0
    detectors: list[DetectorResult] = Field(default_factory=list)


class CandidateMatch(BaseModel):
    model: str
    family: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    hellinger_distance: float | None = None
    tokenizer_match: bool | None = None


class StreamMetrics(BaseModel):
    ttft_ms: float | None = None
    total_ms: float | None = None
    tokens_per_sec: float | None = None
    chunk_count: int = 0
    median_gap_ms: float | None = None
    p95_gap_ms: float | None = None
    burstiness: float | None = None
    buffered_suspected: bool = False
    chunk_series_ms: list[float] = Field(default_factory=list)


class VisualArtifact(BaseModel):
    test_kind: VisualTestKind
    render_mode: Literal["svg", "sandbox_html"]
    title_ru: str
    title_en: str
    svg_data_uri: str | None = None
    raw_svg_sanitized: str | None = None
    sandbox_url: str | None = None
    prompt_used: str = ""
    latency_ms: float | None = None
    auto_audit: dict[str, Any] = Field(default_factory=dict)


class CheckReport(BaseModel):
    report_id: str
    created_at_utc: str
    status: VerdictStatus
    confidence: float = Field(..., ge=0.0, le=100.0)
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    requested_model: str
    canonical_model: str
    detected_family: str
    claimed_family: str
    model_echo: str | None = None
    protocol_used: str
    mode: CheckMode
    host_revealed: bool = False
    target_host_display: str | None = None
    target_host_hash: str
    headline_ru: str
    headline_en: str
    verdict_reason_ru: str
    verdict_reason_en: str
    info_notices: list[dict[str, str]] = Field(default_factory=list)
    layers: list[LayerSummary] = Field(default_factory=list)
    candidate_ranking: list[CandidateMatch] = Field(default_factory=list)
    stream_metrics: StreamMetrics = Field(default_factory=StreamMetrics)
    visual_artifacts: list[VisualArtifact] = Field(default_factory=list)
    usage_totals: dict[str, Any] = Field(default_factory=dict)
    estimated_cost_usd: float = 0.0
    duration_sec: float = 0.0
    lang: Literal["ru", "en"] = "ru"


class CompareReportResponse(BaseModel):
    report_a: CheckReport
    report_b: CheckReport
    layer_deltas: list[dict[str, Any]]
    metric_deltas: dict[str, Any]
