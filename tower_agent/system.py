"""Wires models, indexes, tools and the agent together (built once per Streamlit server process)."""
from __future__ import annotations

from dataclasses import dataclass

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from .agent import TowerAgent
from .artifacts import ArtifactStore, ImageAnalyzer
from .config import CHAT_MODEL, EMBED_MODEL
from .knowledge import KnowledgeBase
from .records import SiteRecords
from .tools import RuntimeSettings, build_tools


@dataclass
class System:
    kb: KnowledgeBase
    records: SiteRecords
    store: ArtifactStore
    analyzer: ImageAnalyzer
    settings: RuntimeSettings
    agent: TowerAgent


def build_system() -> System:
    # Note: Gemini 3.5 Flash-Lite does not accept temperature/top_p/top_k, so they are not set.
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)

    kb = KnowledgeBase(embeddings)
    records = SiteRecords()
    store = ArtifactStore()
    analyzer = ImageAnalyzer(store, llm)
    settings = RuntimeSettings()
    agent = TowerAgent(llm, build_tools(kb, records, store, analyzer, settings))
    return System(kb, records, store, analyzer, settings, agent)
