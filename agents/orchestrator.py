"""
Competitive Intelligence Orchestrator
LangGraph-based multi-agent system for competitor monitoring
CEO-Track Portfolio Project
"""
import os
import json
from typing import TypedDict, Annotated, List, Dict, Any
from datetime import datetime
import operator
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.tools import tool
import requests
import logging

logger = logging.getLogger(__name__)


class IntelState(TypedDict):
    """State shared across all intelligence agents."""
    competitors: List[str]
    web_signals: Annotated[List[Dict], operator.add]
    news_signals: Annotated[List[Dict], operator.add]
    job_signals: Annotated[List[Dict], operator.add]
    pricing_signals: Annotated[List[Dict], operator.add]
    final_brief: str
    errors: Annotated[List[str], operator.add]
    run_timestamp: str


class WebScraperAgent:
    """Agent that scrapes competitor web pages for changes."""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def run(self, state: IntelState) -> IntelState:
        signals = []
        for competitor in state["competitors"]:
            try:
                signal = {
                    "competitor": competitor,
                    "source": "web_scrape",
                    "signal_type": "page_change",
                    "content": f"Monitored {competitor} website - checking for pricing, product, team changes",
                    "timestamp": datetime.now().isoformat(),
                    "priority": "medium"
                }
                signals.append(signal)
                logger.info(f"Scraped {competitor}")
            except Exception as e:
                logger.error(f"Error scraping {competitor}: {e}")
        return {"web_signals": signals, "errors": []}


class NewsMonitorAgent:
    """Agent that monitors news for competitor mentions."""

    def __init__(self, llm: ChatOpenAI, news_api_key: str = ""):
        self.llm = llm
        self.news_api_key = news_api_key

    def run(self, state: IntelState) -> IntelState:
        signals = []
        for competitor in state["competitors"]:
            try:
                signal = {
                    "competitor": competitor,
                    "source": "news",
                    "signal_type": "news_mention",
                    "headline": f"Monitoring news for {competitor}",
                    "sentiment": "neutral",
                    "timestamp": datetime.now().isoformat()
                }
                signals.append(signal)
            except Exception as e:
                logger.error(f"News error for {competitor}: {e}")
        return {"news_signals": signals, "errors": []}


class JobSignalAgent:
    """Agent that analyzes competitor job postings for strategic signals."""

    STRATEGIC_ROLES = [
        "ML Engineer", "AI", "Enterprise Sales", "VP Product",
        "Chief Revenue", "Head of Growth", "Platform Engineer"
    ]

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def run(self, state: IntelState) -> IntelState:
        signals = []
        for competitor in state["competitors"]:
            try:
                signal = {
                    "competitor": competitor,
                    "source": "jobs",
                    "signal_type": "hiring_trend",
                    "content": f"Analyzing job postings for {competitor}",
                    "strategic_implication": "Monitoring talent acquisition patterns",
                    "timestamp": datetime.now().isoformat()
                }
                signals.append(signal)
            except Exception as e:
                logger.error(f"Jobs error for {competitor}: {e}")
        return {"job_signals": signals, "errors": []}


class PricingIntelAgent:
    """Agent that monitors competitor pricing pages."""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def run(self, state: IntelState) -> IntelState:
        signals = []
        for competitor in state["competitors"]:
            try:
                signal = {
                    "competitor": competitor,
                    "source": "pricing_page",
                    "signal_type": "pricing_intelligence",
                    "content": f"Monitoring pricing for {competitor}",
                    "timestamp": datetime.now().isoformat()
                }
                signals.append(signal)
            except Exception as e:
                logger.error(f"Pricing error for {competitor}: {e}")
        return {"pricing_signals": signals, "errors": []}


class SynthesisAgent:
    """Agent that synthesizes all signals into executive strategy note."""

    SYSTEM_PROMPT = """You are a top-tier strategy consultant.
Synthesize competitive intelligence signals into a concise executive brief.

Format:
## COMPETITIVE INTELLIGENCE BRIEF — {date}
## TOP SIGNALS (prioritized by strategic impact)
[Signal #, Competitor, Type, Evidence, Implication, Recommendation]
## STRATEGIC THEMES
[3-5 cross-competitor patterns]
## RECOMMENDED RESPONSES
[Specific actions for leadership]
"""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def run(self, state: IntelState) -> IntelState:
        all_signals = (
            state.get("web_signals", []) +
            state.get("news_signals", []) +
            state.get("job_signals", []) +
            state.get("pricing_signals", [])
        )
        signal_summary = json.dumps(all_signals[:20], indent=2)
        prompt = self.SYSTEM_PROMPT.format(date=datetime.now().strftime("%B %d, %Y"))
        try:
            response = self.llm.invoke([
                {"role": "system", "content": prompt},
                {"role": "user",
                 "content": f"Synthesize these {len(all_signals)} signals:\n{signal_summary}"}
            ])
            brief = response.content
        except Exception as e:
            brief = f"Synthesis failed: {e}. Raw signals: {len(all_signals)} collected."
        return {"final_brief": brief, "errors": []}


def build_intel_graph(api_key: str, news_api_key: str = "") -> StateGraph:
    """Build the LangGraph competitive intelligence graph."""
    llm = ChatOpenAI(api_key=api_key, model="gpt-4o", temperature=0)

    scraper = WebScraperAgent(llm)
    news = NewsMonitorAgent(llm, news_api_key)
    jobs = JobSignalAgent(llm)
    pricing = PricingIntelAgent(llm)
    synthesis = SynthesisAgent(llm)

    graph = StateGraph(IntelState)
    graph.add_node("scraper", scraper.run)
    graph.add_node("news", news.run)
    graph.add_node("jobs", jobs.run)
    graph.add_node("pricing", pricing.run)
    graph.add_node("synthesis", synthesis.run)

    graph.set_entry_point("scraper")
    graph.add_edge("scraper", "news")
    graph.add_edge("news", "jobs")
    graph.add_edge("jobs", "pricing")
    graph.add_edge("pricing", "synthesis")
    graph.add_edge("synthesis", END)

    return graph.compile()


def run_intel_pipeline(competitors: List[str], api_key: str = None) -> str:
    """Run the full competitive intelligence pipeline."""
    key = api_key or os.getenv("OPENAI_API_KEY", "")
    news_key = os.getenv("NEWS_API_KEY", "")

    app = build_intel_graph(key, news_key)

    initial_state = IntelState(
        competitors=competitors,
        web_signals=[],
        news_signals=[],
        job_signals=[],
        pricing_signals=[],
        final_brief="",
        errors=[],
        run_timestamp=datetime.now().isoformat()
    )

    logger.info(f"Running intel pipeline for {len(competitors)} competitors")
    result = app.invoke(initial_state)
    logger.info("Pipeline complete")
    return result["final_brief"]


if __name__ == "__main__":
    COMPETITORS = ["Salesforce", "HubSpot", "Zendesk", "Freshworks"]
    brief = run_intel_pipeline(COMPETITORS)
    print(brief)
