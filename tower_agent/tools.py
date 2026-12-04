"""LangChain tools. All are read-only; every tool validates its inputs and returns text (errors included),
so a bad argument never crashes the agent loop."""
from __future__ import annotations

import json

from langchain_core.tools import tool

from .artifacts import ArtifactError, ArtifactStore, ImageAnalyzer
from .knowledge import KnowledgeBase, format_hits, normalize_model
from .records import SiteRecords


class RuntimeSettings:
    """Mutable settings shared between the UI and the tools (e.g. retrieval mode)."""
    mode: str = "advanced"          # "advanced" | "basic"


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def build_tools(kb: KnowledgeBase, records: SiteRecords, store: ArtifactStore,
                analyzer: ImageAnalyzer, settings: RuntimeSettings) -> list:

    @tool
    def search_knowledge_base(query: str, equipment_model: str | None = None, top_k: int = 4) -> str:
        """Search the approved reference documents: Equipment Manual (EM-xx), Troubleshooting Guide (TG-xx)
        and Safety and Escalation SOP (SOP-xx). Use it for what a warning code means, the approved
        procedure, escalation routing and safety rules. Put the exact equipment model AND warning code in
        the query (for example 'NS-200 A-17 meaning'), because codes can be reused by different models.
        Set equipment_model (NS-200, NS-220 or GL-100) when the model is known to filter model-specific
        sections. Make a separate call for each distinct topic (meaning, procedure, escalation).
        Returns chunks with chunk_id, section_id and source file."""
        try:
            model = normalize_model(equipment_model)
            hits = kb.search(query, k=top_k, model=model, mode=settings.mode)
            return format_hits(hits, settings.mode, model)
        except Exception as e:
            return f"ERROR: {e}"

    @tool
    def find_artifacts(query: str = "", category: str | None = None,
                       equipment_model: str | None = None, site_id: str | None = None) -> str:
        """Search the artifact catalogue (metadata only) for images: reference diagrams (DIAG-xxx) that label
        panel fields for each model, and field panel captures (PANEL-xxx or UPLOAD-xxx) submitted for sites.
        Filter by category ('reference_diagram' or 'field_panel'), equipment_model and/or site_id.
        Use it to find the original reference diagram when asked where a field appears on a panel, or to list
        the captures for a site. Then call analyze_image with the chosen artifact_id to read the image.
        The catalogue does NOT contain the warning or measured value shown in a capture."""
        try:
            found = store.search(query, category, equipment_model, site_id)
            if not found:
                return "No matching artifact in the catalogue."
            rows = [{k: a.get(k) for k in ("artifact_id", "category", "equipment_model", "site_id",
                                           "description", "tags", "file_path")} for a in found]
            return _dump({"matches": rows})
        except Exception as e:
            return f"ERROR: {e}"

    @tool
    def analyze_image(artifact_id: str) -> str:
        """Read one supplied image (artifact_id such as PANEL-001, DIAG-002 or UPLOAD-ab12cd34) with OCR and a
        vision model. Returns the visible model label, warning code, measured value and indicator, labelled as
        a field observation or a reference diagram, plus a consistency check between OCR and vision.
        Only artifact IDs from the catalogue (or uploaded in this session) are accepted; file paths are not."""
        try:
            return _dump(analyzer.analyze(artifact_id))
        except Exception as e:
            return f"ERROR: {e}"

    @tool
    def lookup_site(site_id: str) -> str:
        """Look up one site (for example LHR-045) in the site register: region, recorded equipment model, asset ID
        and site type. The register shows the INSTALLED MODEL ON RECORD, which may conflict with a submitted
        photo. Read-only."""
        try:
            return _dump(records.get_site(site_id))
        except Exception as e:
            return f"ERROR: {e}"

    @tool
    def search_incident_history(site_id: str, warning_code: str | None = None,
                                equipment_model: str | None = None) -> str:
        """Search the synthetic HISTORICAL incident records for one site, optionally narrowed by warning_code
        (for example A-17) and equipment_model. Returns incident IDs, dates, recorded readings, findings and
        status. These are past records, not live telemetry and not a diagnosis of a new incident. An empty
        result means 'no matching record in the supplied dataset', not 'never happened'. Read-only."""
        try:
            return _dump(records.search_incidents(site_id, warning_code, equipment_model))
        except Exception as e:
            return f"ERROR: {e}"

    return [search_knowledge_base, find_artifacts, analyze_image, lookup_site, search_incident_history]
