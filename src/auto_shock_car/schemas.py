"""Pydantic v2 schemas for catalogs, graphs, CAR labels, and model evaluation."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FirmGroup = Literal["OEM", "TIER1", "TIER2", "BENCHMARK"]
SplitName = Literal["train", "val", "test"]
EdgeType = Literal[
    "SUPPLIES", "CUSTOMER_OF", "OWNED_BY", "HQ_IN", "EXPOSED_TO", "DEPENDS_ON_ROUTE", "SUBJECT_TO_POLICY"
]
FailureMode = Literal[
    "natural_disaster_plant_fire",
    "geopolitical_trade_logistics",
    "labor_port_supplier_distress",
]


class TickerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    ticker: str
    name: str
    group: FirmGroup
    exchange: str
    currency: str
    calendar: str
    hq_country: str | None = None
    market_benchmark: str
    sector_benchmark: str | None = None
    listing_start: date | None = None
    post_spac_start_date: date | None = None

    @field_validator("sector_benchmark", "hq_country", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value

    @field_validator("listing_start", "post_spac_start_date", mode="before")
    @classmethod
    def _empty_date(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value

    @property
    def is_firm(self) -> bool:
        return self.group != "BENCHMARK"

    @property
    def operating_start(self) -> date | None:
        return self.post_spac_start_date or self.listing_start


class ShockRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    shock_id: str
    event_date: date
    event_timestamp_utc: datetime
    name: str
    failure_mode: FailureMode
    primary_shocked_node: str
    primary_shocked_country: str
    split: SplitName
    overlap_flag: bool
    overlap_with: str = ""
    source_citation: str
    source_url: str
    notes: str = ""

    @field_validator("overlap_flag", mode="before")
    @classmethod
    def _parse_bool(cls, value: object) -> object:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "y"}:
                return True
            if lowered in {"0", "false", "no", "n", ""}:
                return False
        return value

    @field_validator("event_timestamp_utc", mode="before")
    @classmethod
    def _parse_ts(cls, value: object) -> object:
        if isinstance(value, str) and value.endswith("Z"):
            return value.replace("Z", "+00:00")
        return value

    @model_validator(mode="after")
    def _utc_aware(self) -> ShockRecord:
        ts = self.event_timestamp_utc
        if ts.tzinfo is None:
            raise ValueError(f"{self.shock_id} event_timestamp_utc must be timezone-aware UTC")
        return self


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source: str
    target: str
    edge_type: EdgeType
    evidence_date: date
    source_url: str
    citation: str
    confidence: float = Field(ge=0.0, le=1.0)
    # Optional point-in-time exposure attributes. Missing means unknown, never zero-filled
    # as evidence. Values must come from sources dated strictly before the shock.
    supplier_share: float | None = Field(default=None, ge=0.0, le=1.0)
    exposure_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    substitutability: float | None = Field(default=None, ge=0.0, le=1.0)
    inventory_buffer_days: float | None = Field(default=None, ge=0.0)
    capacity_share: float | None = Field(default=None, ge=0.0, le=1.0)
    sign: int = Field(default=-1, ge=-1, le=1)

    @model_validator(mode="after")
    def _hq_points_at_country(self) -> GraphEdge:
        if self.edge_type == "HQ_IN" and len(self.target) > 3:
            raise ValueError("HQ_IN edges must point from a firm to a country code")
        return self


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    node_id: str
    node_type: Literal["firm", "private_firm", "facility", "country", "material", "route", "policy", "exposure"]
    name: str
    ticker: str | None = None
    country: str | None = None


class GraphSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shock_id: str
    event_date: date
    shocked_nodes: list[str]
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class CarObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shock_id: str
    ticker: str
    group: FirmGroup
    split: SplitName
    calendar: str
    currency: str
    day0: date
    holiday_delayed: bool
    overlap_flag: bool
    market_benchmark: str
    sector_benchmark: str
    sector_fallback: bool
    n_estimation: int
    alpha: float
    beta_market: float
    beta_sector: float
    car_0_1: float
    car_0_5: float
    car_0_20: float
    scar_0_20: float | None = None
    scar_0_5: float | None = None
    placebo_car_m20_m15: float | None = None
    placebo_car_m10_m5: float | None = None
    pre_event_volatility: float | None = None
    pre_event_mean_abs_return: float | None = None
    pre_event_log_price: float | None = None
    estimation_r2: float | None = None
    factor_model: str = "market_sector"
    estimation_start: int = -120
    estimation_end: int = -10


class ModelEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    split: str
    shock_id: str | None = None
    target: str
    n: int
    mae: float
    rmse: float
    spearman: float | None = None
    sign_accuracy: float | None = None
    downside_topk_precision: float | None = None
    downside_mae: float | None = None
    pinball_loss: float | None = None


ImpactType = Literal[
    "production_cut",
    "plant_downtime",
    "parts_shortage",
    "cost_impact",
    "no_material_impact",
]


class EdgarFilingRef(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    ticker: str
    cik: str
    form_type: str
    accession_number: str
    filing_date: date
    report_date: date | None = None
    filing_url: str

    @field_validator("cik", mode="before")
    @classmethod
    def _pad_cik(cls, value: object) -> object:
        if value is None or value == "":
            return value
        digits = "".join(ch for ch in str(value) if ch.isdigit())
        return digits.zfill(10) if digits else value

    @field_validator("report_date", mode="before")
    @classmethod
    def _empty_report_date(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value


class QuantitativeHints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lost_units: list[str] = Field(default_factory=list)
    downtime: list[str] = Field(default_factory=list)
    dollar_impact: list[str] = Field(default_factory=list)


class EdgarShockCandidate(BaseModel):
    """Exogenous t0 trigger extracted from an 8-K or 6-K."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    filing: EdgarFilingRef
    matched_keywords: list[str]
    failure_mode: FailureMode
    candidate_event_date: date
    verbatim_quote: str
    source_section: str


class OperationalImpactReceipt(BaseModel):
    """Retrospective operational outcome from a 10-Q, 10-K, 20-F, or 6-K.

    8-K and 6-K Exhibit 99 earnings or press-release text is also parsed for
    these receipts. The fixed ``evaluation_ground_truth`` role keeps realized
    production, downtime, and cost outcomes out of pre-event model features.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    filing: EdgarFilingRef
    impact_type: ImpactType
    verbatim_quote: str
    quantitative_hints: QuantitativeHints = Field(default_factory=QuantitativeHints)
    role: Literal["evaluation_ground_truth"] = "evaluation_ground_truth"

    @model_validator(mode="after")
    def _ground_truth_only(self) -> OperationalImpactReceipt:
        if self.role != "evaluation_ground_truth":
            raise ValueError("OperationalImpactReceipt.role must be evaluation_ground_truth")
        return self
