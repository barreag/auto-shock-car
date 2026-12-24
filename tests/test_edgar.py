from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from auto_shock_car.cli import main
from auto_shock_car.edgar import (
    DeterministicInsightExtractor,
    EdgarClient,
    UserAgentError,
    collect_insights,
    html_to_text,
    parse_filing_path,
    resolve_user_agent,
)
from auto_shock_car.schemas import EdgarFilingRef, OperationalImpactReceipt, QuantitativeHints

FIXTURES = Path(__file__).parent / "fixtures" / "edgar"
UA = "auto-shock-car-tests research@example.com"


def _filing(form_type: str, filing_date: date = date(2021, 3, 15)) -> EdgarFilingRef:
    return EdgarFilingRef(
        ticker="NLC",
        cik="1234567",
        form_type=form_type,
        accession_number="0001234567-21-000001",
        filing_date=filing_date,
        report_date=date(2021, 3, 12),
        filing_url="https://www.sec.gov/Archives/edgar/data/1234567/000123456721000001/nlc8k.htm",
    )


def test_user_agent_required(monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(UserAgentError, match="User-Agent"):
        resolve_user_agent(None)
    with pytest.raises(UserAgentError, match="User-Agent"):
        resolve_user_agent("   ")
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", UA)
    assert resolve_user_agent(None) == UA
    with pytest.raises(UserAgentError):
        EdgarClient(user_agent="", offline=False)


def test_html_cleaning_strips_scripts_styles_and_keeps_table_text():
    raw = (FIXTURES / "sample_8k_plant_fire.html").read_text(encoding="utf-8")
    text = html_to_text(raw)
    assert "window.tracker" not in text
    assert "ignore this plant fire noise" not in text
    assert "display: none" not in text
    assert "plant fire occurred at the Riverton components plant" in text
    assert "Riverton" in text
    assert "Halted" in text


def test_8k_extracts_verbatim_trigger_quotes():
    filing = _filing("8-K")
    candidates, receipts = parse_filing_path(FIXTURES / "sample_8k_plant_fire.html", filing)
    assert receipts == []
    assert candidates
    keywords = {kw for row in candidates for kw in row.matched_keywords}
    assert "plant fire" in keywords
    assert "force majeure" in keywords
    assert "plant halt" in keywords
    fire = next(row for row in candidates if "plant fire" in row.matched_keywords)
    assert "plant fire occurred at the Riverton components plant" in fire.verbatim_quote
    assert fire.candidate_event_date == date(2021, 3, 12)
    assert fire.failure_mode == "natural_disaster_plant_fire"
    assert "8.01" in fire.source_section


def test_10q_extracts_operational_receipts_and_quant_hints():
    filing = _filing("10-Q", filing_date=date(2021, 5, 6))
    candidates, receipts = parse_filing_path(FIXTURES / "sample_10q_production.html", filing)
    assert candidates == []
    assert receipts
    types = {row.impact_type for row in receipts}
    assert "production_cut" in types or "parts_shortage" in types
    assert "plant_downtime" in types
    assert "cost_impact" in types
    assert "no_material_impact" in types
    for row in receipts:
        assert row.role == "evaluation_ground_truth"
    cut = next(row for row in receipts if "12,400 units" in row.verbatim_quote)
    assert any("12,400 units" in hint for hint in cut.quantitative_hints.lost_units)
    downtime = next(row for row in receipts if "11 days" in row.verbatim_quote)
    assert any("11 days" in hint for hint in downtime.quantitative_hints.downtime)
    cost = next(row for row in receipts if "$46 million" in row.verbatim_quote)
    assert any("$46 million" in hint for hint in cost.quantitative_hints.dollar_impact)


def test_operational_receipt_role_cannot_be_overridden():
    filing = _filing("10-Q")
    with pytest.raises(ValidationError):
        OperationalImpactReceipt(
            filing=filing,
            impact_type="production_cut",
            verbatim_quote="production cut of 10 units",
            quantitative_hints=QuantitativeHints(),
            role="pre_event_feature",  # type: ignore[arg-type]
        )


def test_cache_avoids_second_network_call(tmp_path: Path):
    calls = {"n": 0}

    class DummyResponse:
        status_code = 200
        content = b'{"ok": true}'

        def raise_for_status(self) -> None:
            return None

    class DummySession:
        def get(self, url, headers=None, timeout=None):
            calls["n"] += 1
            assert headers["User-Agent"] == UA
            return DummyResponse()

    client = EdgarClient(
        user_agent=UA,
        cache_root=tmp_path / "edgar",
        offline=False,
        session=DummySession(),  # type: ignore[arg-type]
        max_per_second=100,
    )
    first = client.get_json("https://data.sec.gov/submissions/CIK0001234567.json")
    second = client.get_json("https://data.sec.gov/submissions/CIK0001234567.json")
    assert first == second == {"ok": True}
    assert calls["n"] == 1
    cached_files = list((tmp_path / "edgar").rglob("*.json"))
    assert cached_files


def test_offline_client_reads_seeded_cache(tmp_path: Path):
    cache = tmp_path / "edgar"
    live = EdgarClient(
        user_agent=UA,
        cache_root=cache,
        session=_TickerSession(),  # type: ignore[arg-type]
        max_per_second=100,
    )
    mapping = live.company_tickers()
    assert mapping["NLC"]["cik"] == "0001234567"

    offline = EdgarClient(cache_root=cache, offline=True, max_per_second=100)
    again = offline.company_tickers()
    assert again["NLC"]["cik"] == "0001234567"


class _TickerSession:
    def get(self, url, headers=None, timeout=None):
        class Resp:
            status_code = 200
            content = json.dumps(
                {"0": {"cik_str": 1234567, "ticker": "NLC", "title": "Northline Components Inc."}}
            ).encode("utf-8")

            def raise_for_status(self) -> None:
                return None

        return Resp()


def test_cli_edgar_parse(tmp_path: Path):
    out = tmp_path / "parsed.json"
    assert (
        main(
            [
                "edgar-parse",
                str(FIXTURES / "sample_8k_plant_fire.html"),
                str(FIXTURES / "sample_10q_production.html"),
                "--form-type",
                "8-K",
                "--ticker",
                "NLC",
                "--cik",
                "1234567",
                "--accession",
                "0001234567-21-000001",
                "--filing-date",
                "2021-03-15",
                "--report-date",
                "2021-03-12",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    # The second file is a 10-Q, so parse it in a second call with the matching form.
    out_q = tmp_path / "parsed_10q.json"
    assert (
        main(
            [
                "edgar-parse",
                str(FIXTURES / "sample_10q_production.html"),
                "--form-type",
                "10-Q",
                "--ticker",
                "NLC",
                "--cik",
                "1234567",
                "--accession",
                "0001234567-21-000010",
                "--filing-date",
                "2021-05-06",
                "--out",
                str(out_q),
            ]
        )
        == 0
    )
    parsed_8k = json.loads(out.read_text(encoding="utf-8"))
    parsed_10q = json.loads(out_q.read_text(encoding="utf-8"))
    assert parsed_8k["shock_candidates"]
    assert parsed_10q["impact_receipts"]
    assert all(row["role"] == "evaluation_ground_truth" for row in parsed_10q["impact_receipts"])


def test_cli_edgar_search_offline_from_cache(tmp_path: Path, data_dir: Path, monkeypatch):
    cache = tmp_path / "edgar"
    html_8k = (FIXTURES / "sample_8k_plant_fire.html").read_bytes()
    html_10q = (FIXTURES / "sample_10q_production.html").read_bytes()

    class SeedSession:
        def get(self, url, headers=None, timeout=None):
            class Resp:
                status_code = 200

                def __init__(self, content: bytes) -> None:
                    self.content = content

                def raise_for_status(self) -> None:
                    return None

            if url.endswith("company_tickers.json"):
                payload = {
                    "0": {"cik_str": 1234567, "ticker": "NLC", "title": "Northline Components Inc."},
                    "1": {"cik_str": 37996, "ticker": "F", "title": "FORD MOTOR CO"},
                }
                return Resp(json.dumps(payload).encode("utf-8"))
            if "submissions/CIK" in url:
                payload = {
                    "cik": "0000037996",
                    "filings": {
                        "recent": {
                            "accessionNumber": [
                                "0001234567-21-000001",
                                "0001234567-21-000010",
                            ],
                            "filingDate": ["2021-03-15", "2021-05-06"],
                            "reportDate": ["2021-03-12", "2021-03-31"],
                            "form": ["8-K", "10-Q"],
                            "primaryDocument": ["nlc8k.htm", "nlc10q.htm"],
                        }
                    },
                }
                return Resp(json.dumps(payload).encode("utf-8"))
            if url.endswith("nlc8k.htm"):
                return Resp(html_8k)
            if url.endswith("nlc10q.htm"):
                return Resp(html_10q)
            raise AssertionError(f"unexpected url {url}")

    seeder = EdgarClient(
        user_agent=UA,
        cache_root=cache,
        session=SeedSession(),  # type: ignore[arg-type]
        max_per_second=100,
    )
    payload = collect_insights(
        seeder,
        tickers=["F"],
        start=date(2021, 1, 1),
        end=date(2021, 12, 31),
        max_filings=10,
    )
    assert payload["shock_candidates"]
    assert payload["impact_receipts"]

    out = tmp_path / "search.json"
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    assert (
        main(
            [
                "edgar-search",
                "--offline",
                "--data-dir",
                str(data_dir),
                "--cache-dir",
                str(cache),
                "--tickers",
                "F",
                "--start",
                "2021-01-01",
                "--end",
                "2021-12-31",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["shock_candidates"]
    assert result["impact_receipts"]
    assert all(row["role"] == "evaluation_ground_truth" for row in result["impact_receipts"])


def test_deterministic_extractor_is_default_protocol():
    extractor = DeterministicInsightExtractor()
    filing = _filing("8-K")
    text = html_to_text((FIXTURES / "sample_8k_plant_fire.html").read_text(encoding="utf-8"))
    candidates, receipts = extractor.extract(text, filing)
    assert candidates
    assert receipts == []
