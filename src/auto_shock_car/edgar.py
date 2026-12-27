"""SEC EDGAR filing reader and supply-shock insight collector.

SEC Fair Access rejects placeholder User-Agents such as addresses at
``noreply.github.com`` with HTTP 403. Set ``SEC_EDGAR_USER_AGENT`` to a
declared application name plus a real contact email.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol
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
SEC_INDEX_JSON_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/index.json"

TRIGGER_FORMS = ("8-K", "8-K/A", "6-K", "6-K/A")
IMPACT_FORMS = ("10-Q", "10-Q/A", "10-K", "10-K/A", "20-F", "20-F/A", "6-K", "6-K/A")
EXHIBIT_FORMS = ("8-K", "8-K/A", "6-K", "6-K/A")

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
    "production disruption": "production_cut",
    "drop in automobile production": "production_cut",
    "relocate production": "production_cut",
    "unscheduled downtime": "plant_downtime",
    "plant halt": "plant_downtime",
    "plant downtime": "plant_downtime",
    "supplier fire": "plant_downtime",
    "parts shortage": "parts_shortage",
    "semiconductor shortage": "parts_shortage",
    "supplier disruption": "parts_shortage",
    "key supplier": "parts_shortage",
    "cost impact": "cost_impact",
    "no material impact": "no_material_impact",
}

IMPACT_PATTERNS: tuple[tuple[re.Pattern[str], ImpactType, str], ...] = (
    (
        re.compile(r"restart(?:ing)?(?:\s+\w+){0,6}\s+production", re.IGNORECASE),
        "production_cut",
        "restarting production",
    ),
    (
        re.compile(r"drop in (?:automobile |vehicle )?production", re.IGNORECASE),
        "production_cut",
        "drop in automobile production",
    ),
    (re.compile(r"relocat(?:e|ing) production", re.IGNORECASE), "production_cut", "relocate production"),
)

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
    if "noreply.github.com" in value.lower():
        raise UserAgentError(
            "SEC EDGAR Fair Access rejects noreply.github.com User-Agents with HTTP 403. "
            "Set SEC_EDGAR_USER_AGENT to a real contact email, for example "
            "'auto-shock-car research contact@example.com'."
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


def is_exhibit_form(form_type: str) -> bool:
    return _normalize_form(form_type) in EXHIBIT_FORMS


def _event_term_hit(sentence: str, event_terms: list[str] | None) -> bool:
    if not event_terms:
        return True
    lowered = sentence.lower()
    return any(term.lower() in lowered for term in event_terms if term.strip())


def match_impact_sentence(sentence: str) -> tuple[list[str], ImpactType] | None:
    lowered = sentence.lower()
    matched = [kw for kw in IMPACT_KEYWORDS if kw in lowered]
    impact_type: ImpactType | None = IMPACT_KEYWORDS[matched[0]] if matched else None
    for pattern, patterned_type, label in IMPACT_PATTERNS:
        if pattern.search(sentence):
            if label not in matched:
                matched.append(label)
            if impact_type is None:
                impact_type = patterned_type
    if not matched or impact_type is None:
        return None
    return matched, impact_type


class InsightExtractor(Protocol):
    """Pluggable extractor. The deterministic implementation is the default."""

    def extract(
        self,
        text: str,
        filing: EdgarFilingRef,
    ) -> tuple[list[EdgarShockCandidate], list[OperationalImpactReceipt]]: ...


class DeterministicInsightExtractor:
    """Keyword and regex extractor with no model or network dependency.

    ``event_terms`` optionally restricts matches to sentences that mention at
    least one event-specific token such as ``Renesas``, ``Noto``, or ``Ukraine``.
    """

    def __init__(self, event_terms: list[str] | None = None) -> None:
        self.event_terms = event_terms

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
                if not _event_term_hit(sentence, self.event_terms):
                    continue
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
            receipts.extend(self.extract_impact_receipts(text, filing))
        return candidates, receipts

    def extract_impact_receipts(
        self,
        text: str,
        filing: EdgarFilingRef,
    ) -> list[OperationalImpactReceipt]:
        receipts: list[OperationalImpactReceipt] = []
        for sentence in split_sentences(text):
            if not _event_term_hit(sentence, self.event_terms):
                continue
            matched = match_impact_sentence(sentence)
            if matched is None:
                continue
            matched_keywords, _ = matched
            impact_types = {IMPACT_KEYWORDS[keyword] for keyword in matched_keywords if keyword in IMPACT_KEYWORDS}
            for pattern, patterned_type, _label in IMPACT_PATTERNS:
                if pattern.search(sentence):
                    impact_types.add(patterned_type)
            for impact_type in sorted(impact_types):
                receipts.append(
                    OperationalImpactReceipt(
                        filing=filing,
                        impact_type=impact_type,
                        verbatim_quote=sentence,
                        quantitative_hints=extract_quantitative_hints(sentence),
                        role="evaluation_ground_truth",
                    )
                )
        return receipts


def assert_receipts_are_evaluation_only(receipts: Iterable[OperationalImpactReceipt]) -> None:
    for receipt in receipts:
        if receipt.role != "evaluation_ground_truth":
            raise ValueError("Operational receipts cannot be used as pre-event model features")


def filing_document_url(cik: str, accession_number: str, document: str) -> str:
    cik_nolead = str(int(cik))
    accession = accession_number.replace("-", "")
    return SEC_ARCHIVES_URL.format(cik=cik_nolead, accession=accession, document=document)


def filing_index_json_url(cik: str, accession_number: str) -> str:
    cik_nolead = str(int(cik))
    accession = accession_number.replace("-", "")
    return SEC_INDEX_JSON_URL.format(cik=cik_nolead, accession=accession)


_EXHIBIT_SKIP_SUFFIXES = (".jpg", ".jpeg", ".png", ".gif", ".pdf", ".zip", ".xml", ".xsd", ".json")
_EXHIBIT_NAME_RE = re.compile(r"(?:^|[^a-z0-9])(?:ex|exhibit)[-_]?99", re.IGNORECASE)


def is_operational_exhibit(name: str, doc_type: str = "") -> bool:
    lowered_name = name.lower()
    if lowered_name.endswith(_EXHIBIT_SKIP_SUFFIXES):
        return False
    haystack = f"{name} {doc_type}".lower()
    return bool(_EXHIBIT_NAME_RE.search(name) or "ex-99" in haystack or "exhibit 99" in haystack)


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
        self.user_agent = (
            None
            if offline and not (user_agent or os.environ.get("SEC_EDGAR_USER_AGENT"))
            else resolve_user_agent(user_agent)
        )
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
                if response.status_code == 403:
                    raise EdgarError(
                        f"EDGAR HTTP 403 for {url}. SEC Fair Access requires a declared "
                        "User-Agent with a real contact email in SEC_EDGAR_USER_AGENT."
                    )
                response.raise_for_status()
                path.write_bytes(response.content)
                metadata = {
                    "url": url,
                    "bytes": len(response.content),
                    "sha256": hashlib.sha256(response.content).hexdigest(),
                    "fetched_at_utc": datetime.now(UTC).isoformat(),
                    "status_code": response.status_code,
                }
                path.with_suffix(path.suffix + ".meta.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )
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

    def list_exhibit_urls(self, filing: EdgarFilingRef) -> list[str]:
        """Return Exhibit 99 document URLs for an 8-K or 6-K filing."""
        if not is_exhibit_form(filing.form_type):
            return []
        try:
            payload = self.get_json(filing_index_json_url(filing.cik, filing.accession_number))
        except EdgarError:
            return []
        directory = payload.get("directory") or {}
        items = directory.get("item") or []
        if isinstance(items, dict):
            items = [items]
        urls: list[str] = []
        primary_name = filing.filing_url.rsplit("/", 1)[-1]
        for item in items:
            name = str(item.get("name") or "")
            doc_type = str(item.get("type") or item.get("description") or "")
            if not name or name == primary_name:
                continue
            if not is_operational_exhibit(name, doc_type):
                continue
            urls.append(filing_document_url(filing.cik, filing.accession_number, name))
        return urls

    def filing_text_with_exhibits(self, filing: EdgarFilingRef) -> tuple[str, list[str]]:
        primary = self.get_text(filing.filing_url)
        exhibits: list[str] = []
        if is_exhibit_form(filing.form_type):
            for url in self.list_exhibit_urls(filing):
                exhibits.append(self.get_text(url))
        return primary, exhibits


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
    event_terms: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    engine = extractor or DeterministicInsightExtractor(event_terms=event_terms)
    forms: list[str] = []
    if include_triggers:
        forms.extend(["8-K", "6-K"])
    if include_impacts:
        forms.extend(["10-Q", "10-K", "20-F", "6-K"])
    forms = list(dict.fromkeys(forms))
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
            html, exhibit_htmls = client.filing_text_with_exhibits(ref)
            found_candidates, found_receipts = parse_filing_text(html, ref, extractor=engine)
            candidates.extend(found_candidates)
            receipts.extend(found_receipts)
            for exhibit_html in exhibit_htmls:
                exhibit_candidates, exhibit_receipts = parse_filing_text(exhibit_html, ref, extractor=engine)
                candidates.extend(exhibit_candidates)
                if exhibit_receipts:
                    receipts.extend(exhibit_receipts)
                    continue
                exhibit_text = (
                    html_to_text(exhibit_html) if "<" in exhibit_html and ">" in exhibit_html else exhibit_html
                )
                extract_impacts = getattr(engine, "extract_impact_receipts", None)
                if extract_impacts is None:
                    continue
                extra_receipts = extract_impacts(exhibit_text, ref)
                assert_receipts_are_evaluation_only(extra_receipts)
                receipts.extend(extra_receipts)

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


def load_seen_accessions(state_path: Path) -> set[str]:
    if not state_path.exists():
        return set()
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    return set(payload.get("seen_accessions", []))


def save_seen_accessions(state_path: Path, accessions: Iterable[str]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seen_accessions": sorted(set(accessions)),
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def filter_new_filings(filings: Iterable[EdgarFilingRef], seen_accessions: set[str]) -> list[EdgarFilingRef]:
    return [filing for filing in filings if filing.accession_number not in seen_accessions]


def evaluate_extractor_golden_set(
    cases: Iterable[dict[str, Any]],
    extractor: InsightExtractor | None = None,
) -> dict[str, float | int]:
    """Precision/recall/F1 for impact labels in a human-labeled golden set.

    Each case: text, filing (EdgarFilingRef), expected_impact_types iterable.
    """
    engine = extractor or DeterministicInsightExtractor()
    tp = fp = fn = 0
    for case in cases:
        _, receipts = parse_filing_text(str(case["text"]), case["filing"], extractor=engine)
        predicted = {receipt.impact_type for receipt in receipts}
        expected = set(case.get("expected_impact_types", []))
        tp += len(predicted & expected)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def assert_no_receipt_feature_columns(columns: Iterable[str]) -> None:
    forbidden = {
        "impact_type",
        "operational_impact",
        "lost_units",
        "downtime",
        "dollar_impact",
        "evaluation_ground_truth",
    }
    leaked = forbidden.intersection(columns)
    if leaked:
        raise ValueError(f"EDGAR ground-truth columns cannot be model features: {sorted(leaked)}")
