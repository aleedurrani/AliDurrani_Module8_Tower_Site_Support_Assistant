"""Offline smoke test (no API key needed): chunking, retrieval plumbing, records, artifact safety, OCR.
Run:  python smoke_test.py
Embeddings are faked here, so semantic ranking is meaningless; only the plumbing and exact-ID (BM25) paths are checked."""
from langchain_core.embeddings import DeterministicFakeEmbedding

from tower_agent.artifacts import ArtifactError, ArtifactStore, ImageAnalyzer
from tower_agent.knowledge import KnowledgeBase
from tower_agent.records import SiteRecords

ok = 0
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name
    ok += 1

# --- knowledge base ---------------------------------------------------------------------------
kb = KnowledgeBase(DeterministicFakeEmbedding(size=64), use_reranker=False)
ids = {c.metadata["section_id"] for c in kb.chunks}
check("27 sections chunked (EM 9 + TG 9 + SOP 9)", len(ids) == 27 and len(kb.chunks) >= 27)
check("chunk IDs unique", len({c.metadata["chunk_id"] for c in kb.chunks}) == len(kb.chunks))
check("metadata has source_file + section_id", all(c.metadata["source_file"].endswith(".txt") for c in kb.chunks))
top = kb.search("NS-220 A-17 humidity", k=3, model="NS-220", mode="advanced")
check("hybrid+filter finds EM-05 for NS-220 A-17", "EM-05" in {h.doc.metadata["section_id"] for h in top})
top = kb.search("NS-200 A-17 temperature", k=6, model="NS-200", mode="advanced")   # k=6: fake embeddings add noise
secs = {h.doc.metadata["section_id"] for h in top}
check("NS-200 filter excludes NS-220 section EM-05", "EM-05" not in secs and "EM-02" in secs)
check("basic mode returns k chunks", len(kb.search("A-17", k=3, mode="basic")) == 3)

# --- records ----------------------------------------------------------------------------------
rec = SiteRecords()
r = rec.search_incidents("LHR-045", "A-17")
check("T04: LHR-045 A-17 -> INC-0001 + INC-0002", {i["incident_id"] for i in r["incidents"]} == {"INC-0001", "INC-0002"})
r = rec.search_incidents("ISB-019", "A-17")
check("T12: ISB-019 A-17 -> no match, INC-0006 is another code",
      r["match_count"] == 0 and r["other_records_at_site_with_different_code"][0]["incident_id"] == "INC-0006")
check("site lookup", rec.get_site("lhr-045")["register_record"]["equipment_model"] == "NS-200")
check("unknown site handled", rec.get_site("XXX-999")["found"] is False)
for bad in ("../etc/passwd", "LHR045", ""):
    try:
        rec.get_site(bad); check(f"bad site id rejected: {bad!r}", False)
    except ValueError:
        check(f"bad site id rejected: {bad!r}", True)

# --- artifacts --------------------------------------------------------------------------------
store = ArtifactStore()
check("9 catalogue artifacts", len(store.catalogue) == 9)
check("find NS-220 reference diagram", store.search("humidity layout", category="diagram", equipment_model="NS-220")[0]["artifact_id"] == "DIAG-002")
check("panels for LHR-045", {a["artifact_id"] for a in store.search(site_id="LHR-045")} == {"PANEL-001", "PANEL-002", "PANEL-006"})
for bad in ("../../etc/passwd", "images/panels/panel_001.png", "PANEL-999", "C:\\x.png"):
    try:
        store.resolve_path(bad); check(f"path/ID rejected: {bad!r}", False)
    except ArtifactError:
        check(f"path/ID rejected: {bad!r}", True)
check("valid ID resolves inside images folder", store.resolve_path("panel-001").name == "panel_001.png")

try:
    store.register_upload(b"not an image"); check("non-image upload rejected", False)
except ArtifactError:
    check("non-image upload rejected", True)

# --- OCR (needs the Tesseract program) ----------------------------------------------------------
text, err = ImageAnalyzer._ocr(store.resolve_path("PANEL-001"))
if err:
    print("SKIP OCR (Tesseract not available):", err)
else:
    check("OCR reads model label and 48 C from PANEL-001", "NS-200" in text and "48" in text)
    # Known limitation: the big LCD code is often misread (A-17 -> 'A-1/'), which is why vision is the primary reader.
    from tower_agent.artifacts import _lookalike
    import re
    codes = re.findall(r"[A-Z]\s?-\s?[\dOIl/|]{2}", text.upper())
    check("OCR code candidate matches A-17 after lookalike mapping (weak signal)",
          any(_lookalike(c.replace(" ", "")) == "A-17" for c in codes))

print(f"\nAll {ok} checks passed.")
