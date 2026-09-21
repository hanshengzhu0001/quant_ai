"""Point-in-time evidence collection with immutable raw snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import date, datetime, time, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quant_ai.provenance import write_json_atomic

PARSER_VERSION = "evidence-builder-v2"


def earnings_exhibit_links(payload: bytes) -> list[str]:
    """Recognize exhibit labels as well as conventional exhibit filenames."""
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.href = None
            self.parts = []
            self.links = set()

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                self.href = dict(attrs).get("href")
                self.parts = []

        def handle_data(self, data):
            if self.href:
                self.parts.append(data)

        def handle_endtag(self, tag):
            if tag == "a" and self.href:
                label = " ".join(self.parts)
                if self.href.lower().endswith((".htm", ".html")) and (
                    re.search(r"(?:ex(?:hibit)?[-_]?99|ex99)", self.href, re.I)
                    or re.search(
                        r"\b99\.[12]\b|earnings release|press release|CFO commentary", label, re.I
                    )
                ):
                    self.links.add(self.href)
                self.href = None

    parser = Links()
    parser.feed(payload.decode("utf-8"))
    return sorted(parser.links)


SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
FRED_OBSERVATIONS = "https://api.stlouisfed.org/fred/series/observations"
UPDATED_PATTERN = re.compile(
    r"\b(?:last\s+)?updated\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s+(20\d{2})\b",
    re.I,
)
MONTHS = {
    month: index
    for index, month in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ),
        start=1,
    )
}


class EvidenceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    entity_id: str
    modality: Literal["market", "fundamentals", "macro", "regulatory", "news"]
    fact: str
    event_time: datetime | None = None
    published_at: datetime
    available_at: datetime
    fetched_at: datetime
    source: str
    source_url: str
    vendor_record_id: str
    payload_sha256: str
    raw_path: str
    parser_version: str = PARSER_VERSION
    value: float | None = None
    unit: str | None = None

    @model_validator(mode="after")
    def validate_times(self):
        for field in ("published_at", "available_at", "fetched_at"):
            if getattr(self, field).utcoffset() is None:
                raise ValueError(f"{field} must include a timezone")
        if self.available_at < self.published_at:
            raise ValueError("available_at precedes published_at")
        return self


class EvidenceBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    ticker: str
    decision_time: datetime
    generated_at: datetime
    records: list[EvidenceRecord]
    rejected: list[dict[str, str]] = Field(default_factory=list)
    filing_discovery_complete: bool = False

    @model_validator(mode="after")
    def enforce_cutoff_and_unique_ids(self):
        if self.decision_time.utcoffset() is None:
            raise ValueError("decision_time must include a timezone")
        ids = [record.evidence_id for record in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate evidence IDs")
        late = [r.evidence_id for r in self.records if r.available_at > self.decision_time]
        if late:
            raise ValueError(f"post-cutoff evidence: {late}")
        return self


class DocumentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    modality: Literal["fundamentals", "regulatory", "news"]
    title: str
    source: str
    url: str
    published_at: datetime
    available_at: datetime | None = None

    @field_validator("published_at", "available_at")
    @classmethod
    def timestamp_has_timezone(cls, value: datetime | None):
        if value is not None and value.utcoffset() is None:
            raise ValueError("document timestamps must include a timezone")
        return value


class BuildConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    cik: str
    decision_time: datetime
    sec_forms: list[str] = Field(default_factory=lambda: ["10-K", "10-Q"])
    fred_series: list[str] = Field(default_factory=list)
    documents: list[DocumentConfig] = Field(default_factory=list)
    discover_earnings: bool = True

    @field_validator("cik")
    @classmethod
    def valid_cik(cls, value: str) -> str:
        digits = value.strip()
        if not digits.isdigit() or len(digits) > 10:
            raise ValueError("CIK must contain at most 10 digits")
        return digits.zfill(10)

    @field_validator("decision_time")
    @classmethod
    def decision_has_timezone(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("decision_time must include a timezone")
        return value


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs):
        if tag.lower() in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag: str):
        if tag.lower() in {"script", "style"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data: str):
        if not self.hidden:
            self.parts.append(data)


def html_to_text(payload: bytes) -> str:
    parser = _TextExtractor()
    parser.feed(payload.decode("utf-8", errors="replace"))
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def page_update_after_cutoff(text: str, cutoff: datetime) -> date | None:
    """Return a declared page-update date later than the decision cutoff."""
    for match in UPDATED_PATTERN.finditer(text):
        updated = date(int(match.group(3)), MONTHS[match.group(1).lower()], int(match.group(2)))
        if updated > cutoff.date():
            return updated
    return None


def _safe_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    safe_query = [
        (key, "<redacted>" if key.lower() == "api_key" else value) for key, value in query
    ]
    return urllib.parse.urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urllib.parse.urlencode(safe_query),
            parsed.fragment,
        )
    )


class RawCache:
    def __init__(self, root: Path):
        self.root = root

    def fetch(
        self, url: str, *, headers: dict[str, str] | None = None
    ) -> tuple[bytes, dict[str, str]]:
        key = hashlib.sha256(url.encode()).hexdigest()
        payload_path = self.root / f"{key}.bin"
        metadata_path = self.root / f"{key}.json"
        if payload_path.exists() and metadata_path.exists():
            return payload_path.read_bytes(), json.loads(metadata_path.read_text())

        request = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        fetched_at = datetime.now(timezone.utc).isoformat()
        digest = hashlib.sha256(payload).hexdigest()
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = payload_path.with_suffix(".bin.tmp")
        temporary.write_bytes(payload)
        temporary.replace(payload_path)
        metadata = {
            "source_url": _safe_url(url),
            "fetched_at": fetched_at,
            "payload_sha256": digest,
            "raw_path": str(payload_path),
        }
        write_json_atomic(metadata_path, metadata)
        return payload, metadata


def _parse_sec_acceptance(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def select_sec_filings(
    submissions: dict[str, Any], cutoff: datetime, forms: set[str]
) -> list[dict[str, str]]:
    recent = (submissions.get("filings") or {}).get("recent") or {}
    keys = ("accessionNumber", "filingDate", "acceptanceDateTime", "form", "primaryDocument")
    rows = [
        dict(zip(keys, values, strict=True))
        for values in zip(*(recent.get(k, []) for k in keys), strict=True)
    ]
    selected: dict[str, dict[str, str]] = {}
    for row in sorted(rows, key=lambda item: item["acceptanceDateTime"], reverse=True):
        if row["form"] not in forms or not row["acceptanceDateTime"]:
            continue
        available = _parse_sec_acceptance(row["acceptanceDateTime"])
        if available <= cutoff and row["form"] not in selected:
            selected[row["form"]] = row
    return list(selected.values())


def discover_sec_filings(
    submissions: dict[str, Any],
    cache: RawCache,
    headers: dict[str, str],
    cutoff: datetime,
    forms: set[str],
) -> list[dict[str, str]]:
    """Merge recent and historical submission shards before selecting each form.

    Item 2.02 8-Ks are earnings announcements; other 8-Ks cannot substitute for them.
    Shards are read in full because a historical cutoff may predate the recent window.
    """
    tables = [(submissions.get("filings") or {}).get("recent") or {}]
    for shard in (submissions.get("filings") or {}).get("files", []):
        if shard.get("filingFrom", "0001-01-01") > cutoff.date().isoformat():
            continue
        payload, _ = cache.fetch(
            "https://data.sec.gov/submissions/" + shard["name"], headers=headers
        )
        tables.append(json.loads(payload))
    keys = ("accessionNumber", "filingDate", "acceptanceDateTime", "form", "primaryDocument")
    merged = {key: [] for key in keys}
    for table in tables:
        for i, form in enumerate(table.get("form", [])):
            if form == "8-K" and "2.02" not in table.get("items", [""] * len(table["form"]))[i]:
                continue
            for key in keys:
                merged[key].append(table[key][i])
    return select_sec_filings({"filings": {"recent": merged}}, cutoff, forms)


def parse_fred_observations(
    payload: dict[str, Any], *, series_id: str, cutoff: datetime, metadata: dict[str, str]
) -> list[EvidenceRecord]:
    records: list[EvidenceRecord] = []
    for row in payload.get("observations", []):
        if row.get("value") in {None, "."}:
            continue
        realtime = date.fromisoformat(row["realtime_start"])
        available = datetime.combine(realtime, time.max, tzinfo=timezone.utc)
        if available > cutoff:
            continue
        observation_date = date.fromisoformat(row["date"])
        record_id = f"fred.{series_id}.{observation_date.isoformat()}.{realtime.isoformat()}"
        records.append(
            EvidenceRecord(
                evidence_id=record_id,
                entity_id=series_id,
                modality="macro",
                fact=f"{series_id} observation for {observation_date.isoformat()}",
                event_time=datetime.combine(observation_date, time.min, tzinfo=timezone.utc),
                published_at=available,
                available_at=available,
                fetched_at=datetime.fromisoformat(metadata["fetched_at"]),
                source="FRED/ALFRED",
                source_url=metadata["source_url"],
                vendor_record_id=record_id,
                payload_sha256=metadata["payload_sha256"],
                raw_path=metadata["raw_path"],
                value=float(row["value"]),
                unit=None,
            )
        )
    return records


def build_evidence(
    config: BuildConfig,
    *,
    storage: Path,
    sec_user_agent: str,
    fred_api_key: str | None,
    discovery_cache: RawCache | None = None,
) -> Path:
    generated_at = datetime.now(timezone.utc)
    run_id = generated_at.strftime("%Y%m%dT%H%M%S%fZ")
    output = (
        storage
        / "artifacts"
        / "evidence"
        / f"{config.decision_time.date()}_{config.ticker}_{run_id}"
    )
    cache = RawCache(storage / "data" / "raw")
    records: list[EvidenceRecord] = []
    rejected: list[dict[str, str]] = []

    sec_headers = {"User-Agent": sec_user_agent}
    submissions_url = SEC_SUBMISSIONS.format(cik=config.cik)
    discovery_cache = discovery_cache or RawCache(
        storage / "data" / "raw" / "sec_discovery" / run_id
    )
    payload, metadata = discovery_cache.fetch(submissions_url, headers=sec_headers)
    submissions = json.loads(payload)
    forms = set(config.sec_forms) | ({"8-K"} if config.discover_earnings else set())
    filings = discover_sec_filings(
        submissions, discovery_cache, sec_headers, config.decision_time, forms
    )
    numeric_cik = str(int(config.cik))
    for filing in filings:
        accepted = _parse_sec_acceptance(filing["acceptanceDateTime"])
        accession = filing["accessionNumber"].replace("-", "")
        document_url = SEC_ARCHIVES.format(
            cik=numeric_cik, accession=accession, document=filing["primaryDocument"]
        )
        document, document_meta = cache.fetch(document_url, headers=sec_headers)
        text = html_to_text(document)
        if filing["form"] == "8-K":
            # Read earnings exhibits referenced by the accepted filing, not live newsroom pages.
            exhibits = earnings_exhibit_links(document)
            for link in exhibits:
                url = urllib.parse.urljoin(document_url, link)
                if not url.startswith(document_url.rsplit("/", 1)[0] + "/"):
                    continue
                exhibit, exhibit_meta = cache.fetch(url, headers=sec_headers)
                records.append(
                    EvidenceRecord(
                        evidence_id=f"sec.{config.ticker}.earnings.{accession}.{Path(link).name}",
                        entity_id=config.ticker,
                        modality="news",
                        fact=html_to_text(exhibit),
                        published_at=accepted,
                        available_at=accepted,
                        fetched_at=datetime.fromisoformat(exhibit_meta["fetched_at"]),
                        source="SEC EDGAR earnings exhibit",
                        source_url=url,
                        vendor_record_id=f"earnings.{accession}.{Path(link).name}",
                        payload_sha256=exhibit_meta["payload_sha256"],
                        raw_path=exhibit_meta["raw_path"],
                    )
                )
        evidence_id = f"sec.{config.ticker}.{filing['form'].lower()}.{filing['accessionNumber']}"
        records.append(
            EvidenceRecord(
                evidence_id=evidence_id,
                entity_id=config.ticker,
                modality="fundamentals",
                fact=text,
                event_time=None,
                published_at=accepted,
                available_at=accepted,
                fetched_at=datetime.fromisoformat(document_meta["fetched_at"]),
                source="SEC EDGAR",
                source_url=document_meta["source_url"],
                vendor_record_id=filing["accessionNumber"],
                payload_sha256=document_meta["payload_sha256"],
                raw_path=document_meta["raw_path"],
            )
        )

    if config.fred_series and not fred_api_key:
        rejected.append({"source": "FRED/ALFRED", "reason": "FRED_API_KEY is missing"})
    for series_id in config.fred_series if fred_api_key else []:
        # Query the prior calendar-day vintage so daily-only ALFRED timestamps
        # cannot accidentally admit a release published after the decision time.
        vintage_date = config.decision_time.date() - timedelta(days=1)
        query = urllib.parse.urlencode(
            {
                "series_id": series_id,
                "api_key": fred_api_key,
                "file_type": "json",
                "vintage_dates": vintage_date.isoformat(),
                "observation_end": config.decision_time.date().isoformat(),
                "sort_order": "desc",
                "limit": 24,
            }
        )
        payload, fred_meta = cache.fetch(f"{FRED_OBSERVATIONS}?{query}")
        records.extend(
            parse_fred_observations(
                json.loads(payload),
                series_id=series_id,
                cutoff=config.decision_time,
                metadata=fred_meta,
            )
        )

    for document in config.documents:
        available = document.available_at or document.published_at
        if available > config.decision_time:
            rejected.append({"source": document.id, "reason": "available after decision_time"})
            continue
        payload, document_meta = cache.fetch(document.url)
        document_text = html_to_text(payload)
        if len(document_text) < 200:
            rejected.append(
                {
                    "source": document.id,
                    "reason": "downloaded page did not contain enough extractable text",
                }
            )
            continue
        late_update = page_update_after_cutoff(document_text, config.decision_time)
        if late_update:
            rejected.append(
                {
                    "source": document.id,
                    "reason": f"live page declares a post-cutoff update on {late_update}",
                }
            )
            continue
        records.append(
            EvidenceRecord(
                evidence_id=f"document.{document.id}",
                entity_id=config.ticker,
                modality=document.modality,
                fact=f"{document.title}\n\n{document_text}",
                published_at=document.published_at,
                available_at=available,
                fetched_at=datetime.fromisoformat(document_meta["fetched_at"]),
                source=document.source,
                source_url=document_meta["source_url"],
                vendor_record_id=document.id,
                payload_sha256=document_meta["payload_sha256"],
                raw_path=document_meta["raw_path"],
            )
        )

    bundle = EvidenceBundle(
        ticker=config.ticker,
        decision_time=config.decision_time,
        generated_at=generated_at,
        records=records,
        rejected=rejected,
        filing_discovery_complete=True,
    )
    write_json_atomic(output / "evidence.json", bundle.model_dump(mode="json"))
    return output


def load_build_config(path: Path) -> BuildConfig:
    return BuildConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build point-in-time multimodal evidence")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    args = parser.parse_args()
    sec_user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not sec_user_agent or "@" not in sec_user_agent:
        raise SystemExit("SEC_USER_AGENT must identify your app and email address")
    output = build_evidence(
        load_build_config(args.config),
        storage=args.storage,
        sec_user_agent=sec_user_agent,
        fred_api_key=os.getenv("FRED_API_KEY"),
    )
    print(f"Evidence artifact: {output}")


if __name__ == "__main__":
    main()
