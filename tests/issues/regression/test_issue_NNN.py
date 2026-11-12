"""
Regression tests for strict offline mode (`use_local_storage(..., allow_network_fallback=False)`).

Verifies that when local storage is enabled with `allow_network_fallback=False`,
missing local data raises `LocalDataNotFoundError` (`NotFoundError`) with zero
outbound socket calls across `Filing.sgml()` and its callers, `full_text_submission()`,
`related_filings()`, `get_entity_submissions()`, `EntityData._load_older_filings()`,
and ticker/reference lookups, while local hits and `allow_network_fallback=True`
continue to work unchanged.

GitHub Issue: https://github.com/dgunning/edgartools/issues/NNN
"""

import gzip
import json
import pickle
import shutil
import socket
from pathlib import Path
from unittest.mock import patch

import pytest

from edgar import Attachment, Company, Filing, use_local_storage
from edgar.attachments import Attachments
from edgar.entity.submissions import get_entity_submissions, load_company_submissions_from_local
from edgar.exceptions import CompanyNotFoundError, EdgarError, NotFoundError
from edgar.reference import tickers as tickers_mod
from edgar.sgml import FilingSGML

# Capture the real live ticker lookup at import time before conftest's
# bundled_tickers_only fixture stubs it out per test.
_REAL_LIVE_CIK_LOOKUP = tickers_mod._get_live_company_cik_lookup

REPO_ROOT = Path(__file__).resolve().parents[3]
APPLE_10K_SGML = REPO_ROOT / "data" / "sgml" / "0000320193-24-000123.txt"
HISTORIC_TEXT_SGML = REPO_ROOT / "data" / "sgml" / "0000950129-95-001652.txt"
TESLA_SUBMISSIONS_JSON = REPO_ROOT / "data" / "company_submission.json"
MA_FACTS_JSON = REPO_ROOT / "tests" / "fixtures" / "entity" / "ma_facts.json"


@pytest.fixture
def block_sockets(monkeypatch):
    """Hard-block outbound network access at the socket layer and record any attempt."""
    attempts = []

    def _record_and_fail(op: str, target) -> None:
        attempts.append((op, target))
        raise AssertionError(f"Outbound socket call attempted during strict offline test: {op}({target!r})")

    def _blocked_connect(self, address):
        _record_and_fail("socket.connect", address)

    def _blocked_connect_ex(self, address):
        _record_and_fail("socket.connect_ex", address)

    def _blocked_create_connection(address, *args, **kwargs):
        _record_and_fail("socket.create_connection", address)

    def _blocked_getaddrinfo(host, port, *args, **kwargs):
        _record_and_fail("socket.getaddrinfo", (host, port))

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _blocked_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked_getaddrinfo)
    return attempts


@pytest.fixture
def strict_offline_dir(tmp_path, monkeypatch):
    """Enable strict offline local storage in an isolated empty directory."""
    monkeypatch.setenv("EDGAR_LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EDGAR_USE_LOCAL_DATA", "1")
    monkeypatch.setenv("EDGAR_ALLOW_NETWORK_FALLBACK", "0")
    use_local_storage(tmp_path, use_local=True, allow_network_fallback=False)
    yield tmp_path


def _apple_filing() -> Filing:
    return Filing(
        cik=320193,
        company="Apple Inc.",
        form="10-K",
        filing_date="2024-11-01",
        accession_no="0000320193-24-000123",
    )


class TestLocalDataNotFoundErrorContract:
    """Exception hierarchy and multiprocessing pickle contract."""

    def test_exception_inheritance_and_exports(self):
        from edgar.exceptions import LocalDataNotFoundError
        from edgar.storage import LocalDataNotFoundError as StorageLocalDataNotFoundError

        assert LocalDataNotFoundError is StorageLocalDataNotFoundError
        assert issubclass(LocalDataNotFoundError, NotFoundError)
        assert issubclass(LocalDataNotFoundError, LookupError)
        assert issubclass(LocalDataNotFoundError, EdgarError)

    def test_exception_pickle_roundtrip(self):
        from edgar.exceptions import LocalDataNotFoundError

        exc = LocalDataNotFoundError(
            accession_no="0000320193-24-000123",
            cik=320193,
            context={"filing_date": "2024-11-01"},
            suggestions=["download_filings(filing_date='2024-11-01')"],
        )
        assert "0000320193-24-000123" in str(exc)
        restored = pickle.loads(pickle.dumps(exc))  # noqa: S301
        assert type(restored) is LocalDataNotFoundError
        assert str(restored) == str(exc)
        assert restored.accession_no == "0000320193-24-000123"
        assert restored.cik == 320193
        assert restored.__dict__ == exc.__dict__


class TestStrictOfflineLocalMiss:
    """Every local-storage miss with allow_network_fallback=False raises LocalDataNotFoundError with 0 socket calls."""

    @pytest.mark.parametrize(
        "caller",
        [
            lambda f: f.sgml(),
            lambda f: f.xbrl(),
            lambda f: f.html(),
            lambda f: f.text(),
            lambda f: f.markdown(),
            lambda f: f.xml(),
            lambda f: f.parse(),
            lambda f: f.sections(),
            lambda f: f.attachments,
            lambda f: f.exhibits,
            lambda f: f.document,
            lambda f: f.primary_documents,
            lambda f: f.period_of_report,
            lambda f: f.agent,
            lambda f: f.header,
            lambda f: f.reports,
            lambda f: f.statements,
            lambda f: f.grep("Apple"),
            lambda f: f.full_text_submission(),
            lambda f: f.homepage,
            lambda f: f.home,
            lambda f: f.index_headers,
            lambda f: f.accepted_at,
            lambda f: f.filing_directory,
        ],
        ids=[
            "sgml",
            "xbrl",
            "html",
            "text",
            "markdown",
            "xml",
            "parse",
            "sections",
            "attachments",
            "exhibits",
            "document",
            "primary_documents",
            "period_of_report",
            "agent",
            "header",
            "reports",
            "statements",
            "grep",
            "full_text_submission",
            "homepage",
            "home",
            "index_headers",
            "accepted_at",
            "filing_directory",
        ],
    )
    def test_filing_methods_raise_without_network(self, strict_offline_dir, block_sockets, caller):
        from edgar.exceptions import LocalDataNotFoundError

        filing = _apple_filing()
        with pytest.raises(LocalDataNotFoundError) as exc_info:
            caller(filing)

        assert isinstance(exc_info.value, NotFoundError)
        assert "0000320193-24-000123" in str(exc_info.value)
        assert block_sockets == []

    def test_related_filings_raises_when_submissions_missing(self, strict_offline_dir, block_sockets):
        from edgar.exceptions import LocalDataNotFoundError

        filing = _apple_filing()
        with pytest.raises(LocalDataNotFoundError):
            filing.related_filings()

        assert block_sockets == []

    def test_related_filings_raises_when_accession_missing_from_local_submissions(
        self, strict_offline_dir, block_sockets
    ):
        from edgar.exceptions import LocalDataNotFoundError

        submissions_dir = strict_offline_dir / "submissions"
        submissions_dir.mkdir(parents=True)
        sub_data = json.loads(TESLA_SUBMISSIONS_JSON.read_text(encoding="utf-8"))
        sub_data["filings"]["files"] = []
        (submissions_dir / "CIK0001318605.json").write_text(json.dumps(sub_data), encoding="utf-8")

        missing_filing = Filing(
            cik=1318605,
            company="Tesla, Inc.",
            form="10-K",
            filing_date="2025-01-29",
            accession_no="0001318605-25-999999",
        )
        with pytest.raises(LocalDataNotFoundError) as exc_info:
            missing_filing.related_filings()

        assert "0001318605-25-999999" in str(exc_info.value)
        assert block_sockets == []

    def test_entity_submissions_raises_when_dir_or_file_missing(self, strict_offline_dir, block_sockets):
        from edgar.exceptions import LocalDataNotFoundError

        # 1. submissions/ directory absent
        with pytest.raises(LocalDataNotFoundError) as exc_dir:
            get_entity_submissions(320193)
        assert "320193" in str(exc_dir.value)

        with pytest.raises(LocalDataNotFoundError):
            load_company_submissions_from_local(320193)

        # 2. submissions/ directory exists, CIK file absent
        (strict_offline_dir / "submissions").mkdir(parents=True)
        with pytest.raises(LocalDataNotFoundError) as exc_file:
            get_entity_submissions(320193)
        assert "320193" in str(exc_file.value)

        with pytest.raises(LocalDataNotFoundError):
            Company("AAPL").get_filings(form="10-K")

        assert block_sockets == []

    def test_corrupted_local_submissions_raises_without_redownload(self, strict_offline_dir, block_sockets):
        from edgar.exceptions import LocalDataNotFoundError

        submissions_dir = strict_offline_dir / "submissions"
        submissions_dir.mkdir(parents=True)
        corrupted = submissions_dir / "CIK0000320193.json"
        corrupted.write_text("{corrupted json", encoding="utf-8")

        with pytest.raises(LocalDataNotFoundError) as exc_info:
            load_company_submissions_from_local(320193)

        assert exc_info.value.__cause__ is not None
        assert corrupted.exists()

        # Non-dict or truncated submissions JSON payloads also raise LocalDataNotFoundError with __cause__
        for bad_payload in (
            "[]",
            "{}",
            '{"invalid": true}',
            '{"cik": "0000320193", "addresses": {}, "filings": {"recent": {}}}',
        ):
            corrupted.write_text(bad_payload, encoding="utf-8")
            with pytest.raises(LocalDataNotFoundError) as exc_bad:
                get_entity_submissions(320193)
            assert exc_bad.value.__cause__ is not None

        assert block_sockets == []

    def test_missing_older_filings_pagination_raises_without_network(self, strict_offline_dir, block_sockets):
        from edgar.exceptions import LocalDataNotFoundError

        submissions_dir = strict_offline_dir / "submissions"
        submissions_dir.mkdir(parents=True)
        # Copy Tesla submissions JSON which references CIK0001318605-submissions-001.json
        shutil.copyfile(TESLA_SUBMISSIONS_JSON, submissions_dir / "CIK0001318605.json")

        company = Company(1318605)
        # Recent-only query (trigger_full_load=False) succeeds from CIK0001318605.json alone
        recent_10k = company.get_filings(form="10-K", trigger_full_load=False)
        assert len(recent_10k) > 0
        assert "0000950170-22-000796" in recent_10k.data["accession_number"].to_pylist()
        assert block_sockets == []

        # Full history query (default trigger_full_load=True) refuses network fetch for missing pagination file
        with pytest.raises(LocalDataNotFoundError) as exc_info:
            company.get_filings(form="10-K", trigger_full_load=True)

        assert "CIK0001318605-submissions-001.json" in str(exc_info.value)
        assert block_sockets == []

    def test_corrupted_older_filings_pagination_raises_without_network(self, strict_offline_dir, block_sockets):
        from edgar.exceptions import LocalDataNotFoundError

        submissions_dir = strict_offline_dir / "submissions"
        submissions_dir.mkdir(parents=True)
        shutil.copyfile(TESLA_SUBMISSIONS_JSON, submissions_dir / "CIK0001318605.json")
        corrupted_page = submissions_dir / "CIK0001318605-submissions-001.json"
        corrupted_page.write_text("{corrupt pagination", encoding="utf-8")

        # Default Company.get_filings() (and recent-only trigger_full_load=False) must raise
        # immediately rather than silently truncating to recent filings.
        with pytest.raises(LocalDataNotFoundError) as exc_info:
            Company(1318605).get_filings()

        assert "CIK0001318605-submissions-001.json" in str(exc_info.value)
        assert exc_info.value.__cause__ is not None

        with pytest.raises(LocalDataNotFoundError):
            Company(1318605).get_filings(trigger_full_load=False)

        for bad_page in (
            "[]",
            "{}",
            json.dumps({"accessionNumber": ["0001193125-10-012345"]}),
        ):
            corrupted_page.write_text(bad_page, encoding="utf-8")
            with pytest.raises(LocalDataNotFoundError) as exc_page:
                Company(1318605).get_filings()
            assert exc_page.value.__cause__ is not None

        # Lazy _load_older_filings() path when pagination file appears corrupted on disk after Company load
        corrupted_page.unlink()
        company = Company(1318605)
        for bad_lazy_page in ("{}", json.dumps({"accessionNumber": ["0001193125-10-012345"]})):
            corrupted_page.write_text(bad_lazy_page, encoding="utf-8")
            with pytest.raises(LocalDataNotFoundError) as exc_lazy:
                company.get_filings(trigger_full_load=True)
            assert exc_lazy.value.__cause__ is not None

        assert block_sockets == []

    def test_corrupted_local_sgml_bundle_raises_without_network(self, strict_offline_dir, block_sockets):
        day_dir = strict_offline_dir / "filings" / "20241101"
        day_dir.mkdir(parents=True)
        bad_gz = day_dir / "0000320193-24-000123.nc.gz"
        bad_gz.write_bytes(b"not-a-valid-gzip-stream")

        filing = _apple_filing()
        with pytest.raises(gzip.BadGzipFile):
            filing.sgml()
        with pytest.raises(gzip.BadGzipFile):
            filing.full_text_submission()

        bad_gz.unlink()
        bad_nc = day_dir / "0000320193-24-000123.nc"
        bad_nc.write_bytes(b"\xff\xfe\x00\x00corrupt-sgml")
        filing_nc = _apple_filing()
        with pytest.raises(ValueError):
            filing_nc.sgml()

        assert block_sockets == []

    def test_non_sgml_attachment_content_raises_without_network(self, strict_offline_dir, block_sockets):
        from edgar.exceptions import LocalDataNotFoundError

        att = Attachment(
            sequence_number="1",
            description="10-K",
            document="aapl-20240928.htm",
            ixbrl=True,
            path="/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm",
            document_type="10-K",
            size=1000,
            sgml_document=None,
        )
        with pytest.raises(LocalDataNotFoundError):
            _ = att.content

        with pytest.raises(LocalDataNotFoundError):
            att.download(strict_offline_dir)

        attachments = Attachments([att], None, [att], sgml=None)
        with pytest.raises(LocalDataNotFoundError):
            attachments.download(strict_offline_dir)

        assert block_sockets == []

    def test_ticker_and_reference_lookups_make_zero_socket_calls(
        self, strict_offline_dir, block_sockets, monkeypatch
    ):
        from edgar.exceptions import LocalDataNotFoundError

        # Restore real live lookup (undoing conftest's bundled_tickers_only stub)
        _REAL_LIVE_CIK_LOOKUP.cache_clear()
        tickers_mod.get_mutual_fund_tickers.cache_clear()
        tickers_mod.get_company_ticker_name_exchange.cache_clear()
        monkeypatch.setattr(tickers_mod, "_get_live_company_cik_lookup", _REAL_LIVE_CIK_LOOKUP)

        # Known ticker resolves from bundled parquet with 0 socket calls
        assert Company("AAPL").cik == 320193

        # Unknown ticker raises CompanyNotFoundError without probing live SEC ticker or mutual-fund JSON
        with pytest.raises(CompanyNotFoundError):
            Company("NOSUCHTICKERXYZ")

        # Direct reference endpoints without local reference/ files raise LocalDataNotFoundError
        with pytest.raises(LocalDataNotFoundError) as exc_mf_missing:
            tickers_mod.get_mutual_fund_tickers()
        assert "not found" in str(exc_mf_missing.value)
        assert exc_mf_missing.value.__cause__ is None

        with pytest.raises(LocalDataNotFoundError) as exc_ex_missing:
            tickers_mod.get_company_ticker_name_exchange()
        assert "not found" in str(exc_ex_missing.value)
        assert exc_ex_missing.value.__cause__ is None

        # Corrupted local company_tickers.json raises LocalDataNotFoundError (including via find_company_cik)
        ref_dir = strict_offline_dir / "reference"
        ref_dir.mkdir(parents=True)
        corrupt_company = ref_dir / "company_tickers.json"
        for bad_ct in ("{corrupt", json.dumps({"0": {"bad": 1}})):
            corrupt_company.write_text(bad_ct, encoding="utf-8")
            with pytest.raises(LocalDataNotFoundError) as exc_ct:
                tickers_mod.load_tickers_from_local()
            assert "Corrupted reference file company_tickers.json" in str(exc_ct.value)
            assert exc_ct.value.__cause__ is not None

            with pytest.raises(LocalDataNotFoundError) as exc_ct_lookup:
                Company("NOSUCHTICKERXYZ")
            assert "Corrupted reference file company_tickers.json" in str(exc_ct_lookup.value)
            assert exc_ct_lookup.value.__cause__ is not None
        corrupt_company.unlink()

        # Corrupted local company_tickers_exchange.json raises LocalDataNotFoundError with __cause__
        corrupt_exchange = ref_dir / "company_tickers_exchange.json"
        for bad_ex in (
            "{corrupt",
            json.dumps({"fields": None, "data": None}),
            json.dumps({"fields": ["cik", "name"], "data": [[1, "A"]]}),
        ):
            corrupt_exchange.write_text(bad_ex, encoding="utf-8")
            with pytest.raises(LocalDataNotFoundError) as exc_ex:
                tickers_mod.get_company_ticker_name_exchange()
            assert "Corrupted reference file company_tickers_exchange.json" in str(exc_ex.value)
            assert exc_ex.value.__cause__ is not None
        corrupt_exchange.unlink()

        # Corrupted local company_tickers_mf.json raises LocalDataNotFoundError directly and via find_cik
        corrupt_mf = ref_dir / "company_tickers_mf.json"
        for bad_mf in ("{corrupt", json.dumps({"data": None}), json.dumps({"data": [[1, "S1"]]})):
            corrupt_mf.write_text(bad_mf, encoding="utf-8")
            with pytest.raises(LocalDataNotFoundError) as exc_mf:
                tickers_mod.get_mutual_fund_tickers()
            assert "Corrupted reference file company_tickers_mf.json" in str(exc_mf.value)
            assert exc_mf.value.__cause__ is not None

            with pytest.raises(LocalDataNotFoundError) as exc_mf_lookup:
                Company("NOSUCHTICKERXYZ")
            assert "Corrupted reference file company_tickers_mf.json" in str(exc_mf_lookup.value)
            assert exc_mf_lookup.value.__cause__ is not None

        assert block_sockets == []


class TestStrictOfflineLocalHitGroundTruth:
    """Real SEC filing fixtures served locally with allow_network_fallback=False and sockets hard-blocked."""

    def test_apple_fy2024_10k_local_bundle_ground_truth(self, strict_offline_dir, block_sockets):
        # Apple Inc. Form 10-K for FY ended September 28, 2024, filed November 1, 2024
        # SEC accession: 0000320193-24-000123 (CIK 0000320193)
        day_dir = strict_offline_dir / "filings" / "20241101"
        day_dir.mkdir(parents=True)
        shutil.copyfile(APPLE_10K_SGML, day_dir / "0000320193-24-000123.nc")

        filing = _apple_filing()

        assert filing.period_of_report == "2024-09-28"
        assert len(filing.attachments) == 102
        assert filing.document.document == "aapl-20240928.htm"
        assert len(filing.primary_documents) == 1
        # Secondary XML fallback on an HTML 10-K must not touch filing.homepage
        assert filing.xml() is None

        raw_submission = filing.full_text_submission()
        assert "ACCESSION NUMBER:\t\t0000320193-24-000123" in raw_submission

        html = filing.html()
        assert html is not None
        assert "Apple Inc." in html

        xbrl = filing.xbrl()
        assert xbrl is not None
        income_df = xbrl.statements.income_statement().to_dataframe()
        net_sales_rows = income_df[
            (income_df["concept"] == "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax")
            & (income_df["label"] == "Net sales")
        ]
        assert len(net_sales_rows) == 1
        fy2024_cols = [c for c in income_df.columns if str(c).startswith("2024-09-28")]
        assert len(fy2024_cols) == 1
        # Consolidated Statements of Operations: FY2024 total net sales = $391,035 million
        assert float(net_sales_rows.iloc[0][fy2024_cols[0]]) == 391_035_000_000.0

        assert block_sockets == []

    def test_historic_plain_text_local_bundle_skips_homepage_fallback(self, strict_offline_dir, block_sockets):
        # COMMON SENSE TRUST Form 24F-2NT filed 1995-12-28, accession 0000950129-95-001652
        day_dir = strict_offline_dir / "filings" / "19951228"
        day_dir.mkdir(parents=True)
        shutil.copyfile(HISTORIC_TEXT_SGML, day_dir / "0000950129-95-001652.nc")

        filing = Filing(
            cik=810271,
            company="COMMON SENSE TRUST",
            form="24F-2NT",
            filing_date="1995-12-28",
            accession_no="0000950129-95-001652",
        )
        # Historic <FILENAME>-less filing has no HTML primary; must return None without hitting homepage
        assert filing.html() is None
        text = filing.text()
        assert "Common Sense Trust - Growth Fund" in text
        md = filing.markdown()
        assert "Common Sense Trust - Growth Fund" in md
        assert block_sockets == []

    def test_secondary_xml_and_empty_sgml_fallbacks_gated_offline(self, strict_offline_dir, block_sockets):
        # Synthetic XML-only 13F-HR SGML stored locally (13F-HR is not in XML_FILING_FORMS)
        raw_sgml = (
            "<SEC-DOCUMENT>0000000001-24-000001.txt : 20240214\n"
            "<SEC-HEADER>0000000001-24-000001.hdr.sgml : 20240214\n"
            "<ACCEPTANCE-DATETIME>20240214120000\n"
            "ACCESSION NUMBER:\t\t0000000001-24-000001\n"
            "CONFORMED SUBMISSION TYPE:\t13F-HR\n"
            "PUBLIC DOCUMENT COUNT:\t\t1\n"
            "CONFORMED PERIOD OF REPORT:\t20231231\n"
            "FILED AS OF DATE:\t\t20240214\n"
            "FILER:\n"
            "\tCOMPANY DATA:\n"
            "\t\tCOMPANY CONFORMED NAME:\t\tTEST MANAGER LP\n"
            "\t\tCENTRAL INDEX KEY:\t\t0000000001\n"
            "</SEC-HEADER>\n"
            "<DOCUMENT>\n"
            "<TYPE>13F-HR\n"
            "<SEQUENCE>1\n"
            "<FILENAME>primary_doc.xml\n"
            "<TEXT>\n"
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?><edgarSubmission><headerData/></edgarSubmission>\n"
            "</TEXT>\n"
            "</DOCUMENT>\n"
            "</SEC-DOCUMENT>\n"
        )
        day_dir = strict_offline_dir / "filings" / "20240214"
        day_dir.mkdir(parents=True)
        (day_dir / "0000000001-24-000001.nc").write_text(raw_sgml, encoding="utf-8")

        filing = Filing(
            cik=1,
            company="TEST MANAGER LP",
            form="13F-HR",
            filing_date="2024-02-14",
            accession_no="0000000001-24-000001",
        )
        assert filing.html() is None
        assert filing.text() is not None
        assert block_sockets == []

    def test_local_submissions_and_related_filings_with_pagination(self, strict_offline_dir, block_sockets):
        submissions_dir = strict_offline_dir / "submissions"
        submissions_dir.mkdir(parents=True)
        sub_data = json.loads(TESLA_SUBMISSIONS_JSON.read_text(encoding="utf-8"))
        recent = sub_data["filings"]["recent"]
        # Build a valid single-row pagination file matching recent's column keys
        older_page = {key: [vals[-1]] for key, vals in recent.items() if isinstance(vals, list) and vals}
        older_page["accessionNumber"] = ["0001193125-10-012345"]
        (submissions_dir / "CIK0001318605.json").write_text(json.dumps(sub_data), encoding="utf-8")
        (submissions_dir / "CIK0001318605-submissions-001.json").write_text(
            json.dumps(older_page), encoding="utf-8"
        )

        company = Company(1318605)
        assert company.name == "Tesla, Inc."
        all_filings = company.get_filings(trigger_full_load=True)
        assert "0001193125-10-012345" in all_filings.data["accession_number"].to_pylist()

        tesla_10k = Filing(
            cik=1318605,
            company="Tesla, Inc.",
            form="10-K",
            filing_date="2022-02-07",
            accession_no="0000950170-22-000796",
        )
        related = tesla_10k.related_filings()
        assert related is not None
        assert len(related) > 1
        assert "0000950170-22-000796" in related.data["accession_number"].to_pylist()
        assert block_sockets == []

    def test_local_reference_files_resolve_offline(self, strict_offline_dir, block_sockets):
        ref_dir = strict_offline_dir / "reference"
        ref_dir.mkdir(parents=True)
        (ref_dir / "company_tickers.json").write_text(
            json.dumps({"0": {"cik_str": 9999999, "ticker": "NEWCO", "title": "New Co Inc"}}),
            encoding="utf-8",
        )
        (ref_dir / "company_tickers_mf.json").write_text(
            json.dumps(
                {
                    "fields": ["cik", "seriesId", "classId", "ticker"],
                    "data": [[36405, "S000002839", "C000007825", "VFINX"]],
                }
            ),
            encoding="utf-8",
        )
        (ref_dir / "company_tickers_exchange.json").write_text(
            json.dumps(
                {
                    "fields": ["cik", "name", "ticker", "exchange"],
                    "data": [[320193, "Apple Inc.", "AAPL", "Nasdaq"]],
                }
            ),
            encoding="utf-8",
        )
        tickers_mod.get_mutual_fund_tickers.cache_clear()
        tickers_mod.get_company_ticker_name_exchange.cache_clear()

        assert tickers_mod.find_cik("NEWCO") == 9999999
        assert tickers_mod.find_cik("VFINX") == 36405
        exchange_df = tickers_mod.get_company_ticker_name_exchange()
        assert exchange_df.iloc[0]["ticker"] == "AAPL"
        assert exchange_df.iloc[0]["exchange"] == "Nasdaq"
        assert block_sockets == []

    def test_company_get_facts_statements_work_offline_without_submissions(self, strict_offline_dir, block_sockets):
        from edgar.entity.entity_facts import clear_company_facts_cache

        clear_company_facts_cache()
        facts_dir = strict_offline_dir / "companyfacts"
        facts_dir.mkdir(parents=True)
        shutil.copyfile(MA_FACTS_JSON, facts_dir / "CIK0001141391.json")

        # submissions/ is intentionally absent (e.g. download_edgar_data(facts=True, submissions=False))
        company = Company("MA")
        facts = company.get_facts()
        assert facts is not None
        income_stmt = facts.income_statement()
        assert income_stmt is not None
        assert block_sockets == []


class TestNetworkFallbackEnabledUnchanged:
    """When allow_network_fallback=True, local misses still delegate to network fetchers."""

    def test_fallback_true_delegates_on_local_miss(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EDGAR_LOCAL_DATA_DIR", str(tmp_path))
        use_local_storage(tmp_path, use_local=True, allow_network_fallback=True)

        filing = _apple_filing()
        sentinel_sgml = FilingSGML.from_source(HISTORIC_TEXT_SGML)

        with patch.object(FilingSGML, "from_filing", return_value=sentinel_sgml) as mock_from_filing:
            assert filing.sgml() is sentinel_sgml
            mock_from_filing.assert_called_once_with(filing)

        with patch("edgar._filings.download_file", return_value="<SEC-DOCUMENT>mock</SEC-DOCUMENT>") as mock_dl:
            assert filing.full_text_submission() == "<SEC-DOCUMENT>mock</SEC-DOCUMENT>"
            mock_dl.assert_called_once()

        sub_data = json.loads(TESLA_SUBMISSIONS_JSON.read_text(encoding="utf-8"))
        sub_data["filings"]["files"] = []
        with patch(
            "edgar.entity.submissions.download_entity_submissions_from_sec",
            return_value=sub_data,
        ) as mock_sub_dl:
            entity_data = get_entity_submissions(1318605)
            assert entity_data is not None
            assert entity_data.name == "Tesla, Inc."
            mock_sub_dl.assert_called_once_with(1318605)

        # Corrupted local pagination file with allow_network_fallback=True stays queued for SEC recovery
        submissions_dir = tmp_path / "submissions"
        submissions_dir.mkdir(parents=True)
        shutil.copyfile(TESLA_SUBMISSIONS_JSON, submissions_dir / "CIK0001318605.json")
        orig_recent_len = len(
            json.loads(TESLA_SUBMISSIONS_JSON.read_text(encoding="utf-8"))["filings"]["recent"]["accessionNumber"]
        )
        for bad_page in ("{corrupt", "{}", json.dumps({"accessionNumber": ["0001193125-10-012345"]})):
            (submissions_dir / "CIK0001318605-submissions-001.json").write_text(bad_page, encoding="utf-8")
            loaded = load_company_submissions_from_local(1318605)
            assert loaded is not None
            assert len(loaded["filings"]["recent"]["accessionNumber"]) == orig_recent_len
            assert len(loaded["filings"]["files"]) == 1
            assert loaded["filings"]["files"][0]["name"] == "CIK0001318605-submissions-001.json"
