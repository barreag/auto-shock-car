"""SEC EDGAR filing reader and supply-shock insight collector."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Protocol
from urllib.parse import urlencode

import pandas as pd
import requests

from auto_shock_car.catalog import firm_tickers
from auto_shock_car.paths import edgar_cache_dir
from auto_shock_car.schemas import (
    EdgarFilingRef,
    EdgarShockCandidate,
    FailureMode,
    ImpactType,
    OperationalImpactReceipt,
    QuantitativeHints,
)

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

TRIGGER_FORMS = ("8-K", "8-K/A", "6-K", "6-K/A")
IMPACT_FORMS = ("10-Q", "10-Q/A", "10-K", "10-K/A", "20-F", "20-F/A")

SHOCK_KEYWORDS: dict[str, FailureMode] = {
    "plant fire": "natural_disaster_plant_fire",
    "force majeure": "natural_disaster_plant_fire",
    "unscheduled downtime": "natural_disaster_plant_fire",
    "plant halt": "natural_disaster_plant_fire",
    "supplier disruption": "geopolitical_trade_logistics",
    "export control": "geopolitical_trade_logistics",
    "parts shortage": "geopolitical_trade_logistics",
    "semiconductor shortage": "geopolitical_trade_logistics",
    "work stoppage": "labor_port_supplier_distress",
    "production cut": "labor_port_supplier_distress",
}

IMPACT_KEYWORDS: dict[str, ImpactType] = {
    "production cut": "production_cut",
    "production reduction": "production_cut",
    "reduced production": "production_cut",
    "unscheduled downtime": "plant_downtime",
    "plant halt": "plant_downtime",
    "plant downtime": "plant_downtime",
    "parts shortage": "parts_shortage",
    "semiconductor shortage": "parts_shortage",
    "supplier disruption": "parts_shortage",
    "cost impact": "cost_impact",
    "no material impact": "no_material_impact",
}

UNITS_RE = re.compile(
    r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:units|vehicles|cars|trucks)\b",
    re.IGNORECASE,
)
DOWNTIME_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:days?|weeks?)\b",
    re.IGNORECASE,
)
DOLLAR_RE = re.compile(
    r"\$\s*\d+(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|m|bn|b)?\b",
    re.IGNORECASE,
)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
SECTION_RE = re.compile(
    r"(Item\s+\d+\.\d+|Item\s+\d+|Management.?s Discussion|Risk Factors)",
    re.IGNORECASE,
)

SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article"}


class EdgarError(RuntimeError):
    """Raised when EDGAR access or parsing fails."""


class UserAgentError(EdgarError):
    """Raised when the SEC User-Agent is missing."""


def resolve_user_agent(explicit: str | None = None) -> str:
    value = (explicit if explicit is not None else os.environ.get("SEC_EDGAR_USER_AGENT", "")).strip()
    if not value:
        raise UserAgentError(
            "SEC EDGAR requires a declared User-Agent. Set SEC_EDGAR_USER_AGENT "
            "or pass --user-agent, for example 'auto-shock-car research contact@example.com'."
        )
    return value


class RateLimiter:
    """Stay at or below five requests per second."""

    def __init__(self, max_per_second: float = 5.0) -> None:
        self.min_interval = 1.0 / max_per_second
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        delay = self.min_interval - (now - self._last)
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered in SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if lowered in BLOCK_TAGS:
            self._parts.append("\n")
        if lowered in {"td", "th"}:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if lowered in BLOCK_TAGS or lowered == "table":
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{2,}", "\n", raw)
        return raw.strip()


def html_to_text(html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


def split_sentences(text: str) -> list[str]:
    chunks = [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]
    if not chunks and text.strip():
        return [text.strip()]
    return chunks


def detect_section(text: str, quote: str) -> str:
    idx = text.lower().find(quote[:40].lower()) if quote else -1
    window = text[max(0, idx - 400) : idx + 40] if idx >= 0 else text[:400]
    matches = SECTION_RE.findall(window)
    if matches:
        return matches[-1]
    return "body"


def extract_quantitative_hints(text: str) -> QuantitativeHints:
    return QuantitativeHints(
        lost_units=UNITS_RE.findall(text),
        downtime=DOWNTIME_RE.findall(text),
        dollar_impact=DOLLAR_RE.findall(text),
    )


def _normalize_form(form_type: str) -> str:
    return form_type.strip().upper()


def is_trigger_form(form_type: str) -> bool:
    return _normalize_form(form_type) in TRIGGER_FORMS


def is_impact_form(form_type: str) -> bool:
    return _normalize_form(form_type) in IMPACT_FORMS


class InsightExtractor(Protocol):
    """Pluggable extractor. The deterministic implementation is the default."""

    def extract(
        self,
        text: str,
        filing: EdgarFilingRef,
    ) -> tuple[list[EdgarShockCandidate], list[OperationalImpactReceipt]]:
        ...


class DeterministicInsightExtractor:
    """Keyword and regex extractor with no model or network dependency."""

    def extract(
        self,
        text: str,
        filing: EdgarFilingRef,
    ) -> tuple[list[EdgarShockCandidate], list[OperationalImpactReceipt]]:
        sentences = split_sentences(text)
        candidates: list[EdgarShockCandidate] = []
        receipts: list[OperationalImpactReceipt] = []
        form = _normalize_form(filing.form_type)

        if is_trigger_form(form):
            for sentence in sentences:
                matched = [kw for kw in SHOCK_KEYWORDS if kw in sentence.lower()]
                if not matched:
                    continue
                failure_mode = SHOCK_KEYWORDS[matched[0]]
                candidates.append(
                    EdgarShockCandidate(
                        filing=filing,
                        matched_keywords=matched,
                        failure_mode=failure_mode,
                        candidate_event_date=filing.report_date or filing.filing_date,
                        verbatim_quote=sentence,
                        source_section=detect_section(text, sentence),
                    )
                )

        if is_impact_form(form):
            for sentence in sentences:
                matched = [kw for kw in IMPACT_KEYWORDS if kw in sentence.lower()]
                if not matched:
                    continue
                receipts.append(
                    OperationalImpactReceipt(
                        filing=filing,
                        impact_type=IMPACT_KEYWORDS[matched[0]],
                        verbatim_quote=sentence,
                        quantitative_hints=extract_quantitative_hints(sentence),
                        role="evaluation_ground_truth",
                    )
                )
        return candidates, receipts


def assert_receipts_are_evaluation_only(receipts: Iterable[OperationalImpactReceipt]) -> None:
    for receipt in receipts:
        if receipt.role != "evaluation_ground_truth":
            raise ValueError("Operational receipts cannot be used as pre-event model features")


def filing_document_url(cik: str, accession_number: str, document: str) -> str:
    cik_nolead = str(int(cik))
    accession = accession_number.replace("-", "")
    return SEC_ARCHIVES_URL.format(cik=cik_nolead, accession=accession, document=document)


def us_filing_tickers(data_dir: Path | str | None = None) -> list[str]:
    root = str(data_dir) if data_dir is not None else None
    tickers = []
    for row in firm_tickers(root):
        if row.calendar == "US" and "." not in row.ticker:
            tickers.append(row.ticker)
    return tickers


class EdgarClient:
    def __init__(
        self,
        *,
        user_agent: str | None = None,
        cache_root: Path | None = None,
        data_dir: Path | None = None,
        offline: bool = False,
        session: requests.Session | None = None,
        max_per_second: float = 5.0,
        retries: int = 4,
        timeout_s: float = 30.0,
    ) -> None:
        self.offline = offline
        self.user_agent = None if offline and not (user_agent or os.environ.get("SEC_EDGAR_USER_AGENT")) else resolve_user_agent(user_agent)
        if not offline:
            self.user_agent = resolve_user_agent(user_agent)
        self.cache_root = cache_root or edgar_cache_dir(data_dir)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.session = session or requests.Session()
        self.limiter = RateLimiter(max_per_second=max_per_second)
        self.retries = retries
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        if not self.user_agent:
            raise UserAgentError("SEC EDGAR User-Agent is blank")
        return {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json, text/html, text/plain, */*",
        }

    def _cache_path(self, key: str, suffix: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        folder = self.cache_root / suffix.strip(".")
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{digest}.{suffix.lstrip('.')}"

    def _read_cache(self, path: Path) -> bytes | None:
        if path.exists():
            return path.read_bytes()
        return None

    def get_bytes(self, url: str, *, cache_suffix: str = "bin") -> bytes:
        path = self._cache_path(url, cache_suffix)
        cached = self._read_cache(path)
        if cached is not None:
            return cached
        if self.offline:
            raise EdgarError(f"Offline mode: no cached EDGAR response for {url}")
        last_error: Exception | None = None
        for attempt in range(self.retries):
            self.limiter.wait()
            try:
                response = self.session.get(url, headers=self._headers(), timeout=self.timeout_s)
                if response.status_code in {429, 503}:
                    raise EdgarError(f"EDGAR HTTP {response.status_code} for {url}")
                response.raise_for_status()
                path.write_bytes(response.content)
                return response.content
            except (requests.RequestException, EdgarError) as exc:
                last_error = exc
                time.sleep(0.4 * (2**attempt))
        raise EdgarError(f"EDGAR request failed after {self.retries} attempts: {last_error}")

    def get_json(self, url: str) -> Any:
        payload = self.get_bytes(url, cache_suffix="json")
        return json.loads(payload.decode("utf-8"))

    def get_text(self, url: str) -> str:
        payload = self.get_bytes(url, cache_suffix="html")
        return payload.decode("utf-8", errors="replace")

    def company_tickers(self) -> dict[str, dict[str, Any]]:
        raw = self.get_json(SEC_TICKERS_URL)
        mapping: dict[str, dict[str, Any]] = {}
        rows = raw.values() if isinstance(raw, dict) else raw
        for row in rows:
            ticker = str(row.get("ticker", "")).upper()
            if not ticker:
                continue
            mapping[ticker] = {
                "cik": str(row.get("cik_str", "")).zfill(10),
                "title": row.get("title", ""),
            }
        return mapping

    def cik_for_ticker(self, ticker: str) -> str:
        mapping = self.company_tickers()
        key = ticker.upper()
        if key not in mapping:
            raise EdgarError(f"No CIK mapping for ticker {ticker}")
        return mapping[key]["cik"]

    def submissions(self, cik: str) -> dict[str, Any]:
        padded = str(cik).zfill(10)
        return self.get_json(SEC_SUBMISSIONS_URL.format(cik=padded))

    def search_index(
        self,
        query: str,
        *,
        forms: Iterable[str] | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> dict[str, Any]:
        params: dict[str, str] = {"q": query}
        if forms:
            params["forms"] = ",".join(forms)
        if start and end:
            params["dateRange"] = "custom"
            params["startdt"] = start.isoformat()
            params["enddt"] = end.isoformat()
        url = f"{SEC_SEARCH_URL}?{urlencode(params)}"
        return self.get_json(url)

    def list_filings(
        self,
        ticker: str,
        *,
        forms: Iterable[str],
        start: date | None = None,
        end: date | None = None,
        cik: str | None = None,
        max_filings: int = 25,
    ) -> list[EdgarFilingRef]:
        resolved_cik = cik or self.cik_for_ticker(ticker)
        payload = self.submissions(resolved_cik)
        recent = (payload.get("filings") or {}).get("recent") or {}
        forms_wanted = {_normalize_form(form) for form in forms}
        refs: list[EdgarFilingRef] = []
        accessions = recent.get("accessionNumber") or []
        for idx, accession in enumerate(accessions):
            form = str((recent.get("form") or [""])[idx])
            if _normalize_form(form) not in forms_wanted:
                continue
            filing_date = date.fromisoformat(str(recent["filingDate"][idx]))
            if start and filing_date < start:
                continue
            if end and filing_date > end:
                continue
            report_raw = (recent.get("reportDate") or [""])[idx]
            report_date = date.fromisoformat(report_raw) if report_raw else None
            document = str((recent.get("primaryDocument") or [""])[idx])
            refs.append(
                EdgarFilingRef(
                    ticker=ticker.upper(),
                    cik=resolved_cik,
                    form_type=form,
                    accession_number=str(accession),
                    filing_date=filing_date,
                    report_date=report_date,
                    filing_url=filing_document_url(resolved_cik, str(accession), document),
                )
            )
            if len(refs) >= max_filings:
                break
        return refs


def parse_filing_text(
    raw: str,
    filing: EdgarFilingRef,
    extractor: InsightExtractor | None = None,
) -> tuple[list[EdgarShockCandidate], list[OperationalImpactReceipt]]:
    text = html_to_text(raw) if "<" in raw and ">" in raw else raw
    engine = extractor or DeterministicInsightExtractor()
    candidates, receipts = engine.extract(text, filing)
    assert_receipts_are_evaluation_only(receipts)
    return candidates, receipts


def parse_filing_path(
    path: Path,
    filing: EdgarFilingRef,
    extractor: InsightExtractor | None = None,
) -> tuple[list[EdgarShockCandidate], list[OperationalImpactReceipt]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return parse_filing_text(raw, filing, extractor=extractor)


def collect_insights(
    client: EdgarClient,
    *,
    tickers: list[str],
    start: date | None = None,
    end: date | None = None,
    include_triggers: bool = True,
    include_impacts: bool = True,
    max_filings: int = 15,
    extractor: InsightExtractor | None = None,
    keyword_search: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    forms: list[str] = []
    if include_triggers:
        forms.extend(["8-K", "6-K"])
    if include_impacts:
        forms.extend(["10-Q", "10-K", "20-F"])
    candidates: list[EdgarShockCandidate] = []
    receipts: list[OperationalImpactReceipt] = []
    filings: list[EdgarFilingRef] = []

    if keyword_search:
        query = " OR ".join(f'"{kw}"' for kw in list(SHOCK_KEYWORDS)[:6])
        client.search_index(query, forms=forms, start=start, end=end)

    for ticker in tickers:
        refs = client.list_filings(
            ticker,
            forms=forms,
            start=start,
            end=end,
            max_filings=max_filings,
        )
        for ref in refs:
            filings.append(ref)
            html = client.get_text(ref.filing_url)
            found_candidates, found_receipts = parse_filing_text(html, ref, extractor=extractor)
            candidates.extend(found_candidates)
            receipts.extend(found_receipts)

    return {
        "filings": [row.model_dump(mode="json") for row in filings],
        "shock_candidates": [row.model_dump(mode="json") for row in candidates],
        "impact_receipts": [row.model_dump(mode="json") for row in receipts],
    }


def write_insight_outputs(payload: dict[str, list[dict[str, Any]]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        rows = []
        for item in payload.get("shock_candidates", []):
            rows.append({"record_type": "shock_candidate", **_flatten(item)})
        for item in payload.get("impact_receipts", []):
            rows.append({"record_type": "impact_receipt", **_flatten(item)})
        pd.DataFrame(rows).to_csv(out, index=False)
        return
    out.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _flatten(item: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in item.items():
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                flat[f"{key}_{nested_key}"] = (
                    json.dumps(nested_value) if isinstance(nested_value, (list, dict)) else nested_value
                )
        elif isinstance(value, list):
            flat[key] = "|".join(str(v) for v in value)
        else:
            flat[key] = value
    return flat


def default_search_window() -> tuple[date, date]:
    return date(2011, 1, 1), date.today()


def parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d").date()
