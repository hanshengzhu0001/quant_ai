"""Point-in-time evidence boundary; no network or GPU required."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, model_validator


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    ticker: str
    text: str
    source_url: str
    published_at: datetime
    available_at: datetime

    @model_validator(mode="after")
    def validate_times(self):
        for value in (self.published_at, self.available_at):
            if value.utcoffset() is None:
                raise ValueError("evidence timestamps must have timezones")
        if self.available_at < self.published_at:
            raise ValueError("available_at precedes publication")
        return self


def select_evidence(records: list[Evidence], cutoff: datetime) -> list[Evidence]:
    """Exclude information unavailable at the decision instant."""
    if cutoff.utcoffset() is None:
        raise ValueError("cutoff must have a timezone")
    identifiers = [record.evidence_id for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate evidence IDs")
    return sorted(
        (record for record in records if record.available_at <= cutoff),
        key=lambda record: (record.available_at, record.evidence_id),
    )
