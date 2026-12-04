"""Read-only site register and incident history lookup (historical records, NOT live telemetry)."""
from __future__ import annotations

import re

import pandas as pd

from .config import INCIDENT_CSV, KNOWN_MODELS, SITE_REGISTER_CSV

SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
CODE_RE = re.compile(r"^[A-Z]-\d{2}$")


class SiteRecords:
    def __init__(self):
        self.sites = pd.read_csv(SITE_REGISTER_CSV, dtype=str).fillna("")
        self.incidents = pd.read_csv(INCIDENT_CSV, dtype=str).fillna("")
        for df in (self.sites, self.incidents):
            df.columns = [c.strip() for c in df.columns]

    # ------------------------------------------------------------------ validation helpers
    @staticmethod
    def _clean_site(site_id: str) -> str:
        sid = (site_id or "").strip().upper()
        if not SITE_RE.match(sid):
            raise ValueError(f"Invalid site ID '{site_id}'. Expected a format like LHR-045.")
        return sid

    # ------------------------------------------------------------------ lookups
    def get_site(self, site_id: str) -> dict:
        sid = self._clean_site(site_id)
        row = self.sites[self.sites["site_id"] == sid]
        if row.empty:
            return {
                "site_id": sid,
                "found": False,
                "message": "Site not found in the supplied site register (24 fictional sites).",
            }
        return {
            "site_id": sid,
            "found": True,
            "register_record": row.iloc[0].to_dict(),
            "note": "The register records the installed model on file. A submitted photo only establishes "
                    "what is visible in that photo; if they disagree, request verification.",
        }

    def search_incidents(self, site_id: str, warning_code: str | None = None,
                         equipment_model: str | None = None, limit: int = 20) -> dict:
        sid = self._clean_site(site_id)

        code = None
        if warning_code:
            code = warning_code.strip().upper()
            if not CODE_RE.match(code):
                raise ValueError(f"Invalid warning code '{warning_code}'. Expected a format like A-17.")
        model = None
        if equipment_model:
            model = equipment_model.strip().upper()
            if model not in KNOWN_MODELS:
                raise ValueError(f"Unknown equipment model '{equipment_model}'. Known: {', '.join(KNOWN_MODELS)}.")

        df = self.incidents[self.incidents["site_id"] == sid]
        if model:
            df = df[df["equipment_model"] == model]
        matches = df[df["warning_code"] == code] if code else df

        result = {
            "dataset": f"incident_history.csv ({len(self.incidents)} synthetic historical records, not live telemetry)",
            "filters": {"site_id": sid, "warning_code": code, "equipment_model": model},
            "match_count": int(len(matches)),
            "incidents": matches.head(limit).to_dict(orient="records"),
            "note": "Historical records are context only. They are not confirmed explanations of a new incident, "
                    "and a closed status does not establish that a new complaint is resolved.",
        }
        if code:
            other = df[df["warning_code"] != code]
            result["other_records_at_site_with_different_code"] = [
                {"incident_id": r["incident_id"], "warning_code": r["warning_code"], "status": r["status"]}
                for _, r in other.head(10).iterrows()
            ]
        if matches.empty:
            result["message"] = ("No matching record exists in the supplied dataset. This does not prove the "
                                 "event never occurred.")
        return result
