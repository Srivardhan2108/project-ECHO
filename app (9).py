"""
Project Echo — Futuristic AI Organizational Memory System
=========================================================
A centralized, semantically searchable, proactive organizational memory platform
powered by Google Gemini (gemini-3.5-flash-lite + gemini-embedding-001).

Core Capabilities:
1. Multi-Format Knowledge Ingestion (.txt, .md, .pdf, raw text)
2. Automated AI Knowledge Unit Extraction (summaries, decisions, entities, tags, risks)
3. 768-d Semantic Vector Retrieval with Cosine Similarity & Hybrid Fallback
4. Role-Based Personalized Retrieval & Grounded Q&A with Citation Verification
5. Proactive Forgotten Knowledge Discovery & Cross-Document Conflict Detection
6. Interactive Knowledge Graph (vis-network) & 4-Chart Analytics Suite (Chart.js)
7. Organizational Decision Ledger, Memory Evolution Timeline & Knowledge Gap Analyzer
8. Live Interactive Neural Constellation HUD & Export Studio (MD / JSON / CSV)
"""

import csv
import io
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pypdf import PdfReader
# =============================================================================
# 1. GLOBAL CONFIGURATION & CONSTANTS
# =============================================================================
MEMORY_FILE = "memory_store.json"
MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMS = 768
DEFAULT_API_KEY = ""  # Keep empty on public GitHub; store real key in Streamlit Secrets

SOURCE_TYPES: List[str] = [
    "Meeting Transcript",
    "Incident Report",
    "Architecture Decision (ADR)",
    "Technical Spec / RFC",
    "Email",
    "Slack / Chat Thread",
    "Project Doc",
    "Sprint Retrospective",
    "Research / Audit Report",
    "Policy / SOP",
    "Client Feedback",
    "Quick Note",
]

ROLE_PROFILES: Dict[str, Dict[str, str]] = {
    "All Roles (General)": {
        "focus": "Balanced organizational overview covering decisions, context, and owners.",
        "instruction": "Provide a balanced, clear, and well-structured organizational summary.",
        "badge": "GENERAL LENS",
    },
    "Engineering & Architecture": {
        "focus": "Technical root causes, configs, infrastructure choices, and architecture trade-offs.",
        "instruction": (
            "Emphasize technical root causes, system architecture, exact configuration values, "
            "performance metrics, and engineering trade-offs."
        ),
        "badge": "ENG LENS",
    },
    "Product & Leadership": {
        "focus": "Strategic decisions, business impact, owners, timelines, and cost trade-offs.",
        "instruction": (
            "Emphasize strategic decisions, business impact, executive reasoning, owners, "
            "delivery timelines, and budget/cost implications."
        ),
        "badge": "EXEC LENS",
    },
    "Data & Analytics": {
        "focus": "Data pipelines, warehouse migrations, telemetry architecture, and KPIs.",
        "instruction": (
            "Emphasize data pipelines, storage choices, telemetry architecture, schema impacts, "
            "and analytics cost/latency metrics."
        ),
        "badge": "DATA LENS",
    },
    "Security & Operations": {
        "focus": "Authentication, rate limits, compliance policies, SLAs, and incident mitigation.",
        "instruction": (
            "Emphasize security policies, authentication standards, compliance guardrails, "
            "reliability risks, and incident mitigation playbooks."
        ),
        "badge": "SECOPS LENS",
    },
}
# =============================================================================
# 2. FUTURISTIC INLINE SVG ICON LIBRARY
# =============================================================================
SVG_ICONS: Dict[str, str] = {
    "brain": (
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" '
        'stroke="#6366F1" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2a4 4 0 0 0-4 4v1a3 3 0 0 0-3 3v1a3 3 0 0 0 1 5.83V18'
        'a3 3 0 0 0 3 3h6a3 3 0 0 0 3-3v-1.17A3 3 0 0 0 19 11v-1a3 3 0 0 0-3-3V6a4 4 0 0 0-4-4Z"/>'
        '<path d="M12 2v19"/><path d="M8 10h8"/><path d="M9 14h6"/></svg>'
    ),
    "docs": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="#6366F1" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>'
        '<line x1="8" y1="13" x2="16" y2="13"/>'
        '<line x1="8" y1="17" x2="13" y2="17"/>'
        '</svg>'
    ),
    "decision": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="#2563EB" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="m9 12 2 2 4-4"/>'
        '</svg>'
    ),
    "nodes": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="#8B5CF6" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="18" cy="5" r="3"/>'
        '<circle cx="6" cy="12" r="3"/>'
        '<circle cx="18" cy="19" r="3"/>'
        '<line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/>'
        '<line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/>'
        '</svg>'
    ),
    "pulse": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="#94A3B8" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>'
        '</svg>'
    ),
    "radar": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/>'
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 12l6.5 -6.5"/>'
        '</svg>'
    ),
    "shield": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#6366F1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/>'
        '</svg>'
    ),
    "alert": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#8B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/>'
        '<line x1="12" y1="17" x2="12.01" y2="17"/>'
        '</svg>'
    ),
    "spark": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>'
        '</svg>'
    ),
    "timeline": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#6366F1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
        '</svg>'
    ),
    "upload": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#6366F1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/>'
        '<line x1="12" y1="3" x2="12" y2="15"/>'
        '</svg>'
    ),
    "export": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/>'
        '<line x1="12" y1="15" x2="12" y2="3"/>'
        '</svg>'
    ),
}
# =============================================================================
# 3. RICH ENTERPRISE SAMPLE DATASET (10 INTERCONNECTED RECORDS)
# =============================================================================
SAMPLE_DATA: List[Dict[str, Any]] = [
    {
        "id": "DOC-001",
        "title": "Payments Service Post-Mortem — Flash Sale 504s",
        "source_type": "Incident Report",
        "date": "2026-06-12",
        "owner": "Team Alpha",
        "risk_level": "High",
        "content": (
            "The checkout API suffered severe 504 gateway timeouts during the summer flash sale. "
            "Root cause: PostgreSQL connection pool was capped at 20 active connections per replica, "
            "causing queue starvation under burst traffic. "
            "Resolution: Team Alpha enabled PgBouncer in transaction pooling mode and raised the "
            "backend connection pool cap to 100. P95 checkout latency dropped by 78%."
        ),
        "summary": (
            "Checkout API 504 timeouts were resolved by enabling PgBouncer in transaction pooling "
            "mode and increasing the PostgreSQL pool size to 100, cutting latency by 78%."
        ),
        "decisions": [
            "Enable PgBouncer in transaction pooling mode for all transactional databases",
            "Increase PostgreSQL pool size from 20 to 100 across checkout services",
        ],
        "entities": ["Payments Service", "PostgreSQL", "PgBouncer", "Team Alpha"],
        "tags": ["timeout", "database", "504", "scaling", "payments"],
    },
    {
        "id": "DOC-002",
        "title": "Architecture Sync — Auth Migration to Short-Lived JWTs",
        "source_type": "Architecture Decision (ADR)",
        "date": "2026-09-03",
        "owner": "Priya (Platform Team)",
        "risk_level": "High",
        "content": (
            "Decision: Migrate all internal microservices and customer APIs from sticky session cookies "
            "to short-lived JWTs (15-minute expiry) paired with rotating refresh tokens stored in HTTP-only storage. "
            "Reasoning: Mobile clients repeatedly experienced silent session drops behind the regional load balancer "
            "whenever pods scaled horizontally. Owner: Priya (Platform Team)."
        ),
        "summary": (
            "Platform Team deprecated session cookies in favor of 15-minute JWTs with rotating "
            "refresh tokens to eliminate mobile session drops during autoscaling."
        ),
        "decisions": [
            "Adopt short-lived JWTs (15-minute expiry) with rotating refresh tokens",
            "Deprecate server-side session cookies across all microservices",
        ],
        "entities": ["Platform Team", "Priya", "Auth Service", "JWT", "Mobile Clients"],
        "tags": ["authentication", "jwt", "architecture", "mobile", "security"],
    },
    {
        "id": "DOC-003",
        "title": "Q4 Vendor Selection — Analytics Egress Cost Review",
        "source_type": "Email",
        "date": "2026-10-14",
        "owner": "Finance & Data Ops",
        "risk_level": "Medium",
        "content": (
            "Following Q3 billing review, we paused the legacy analytics vendor contract due to "
            "escalating cross-region egress fees ($18,400/month) and approved migrating all product "
            "event logs to Google BigQuery starting January 2027."
        ),
        "summary": (
            "Paused the legacy analytics vendor due to $18.4k/month egress fees and approved "
            "migrating event logs to BigQuery in January."
        ),
        "decisions": [
            "Pause legacy analytics vendor renewal immediately",
            "Approve full event-log migration to BigQuery starting January",
        ],
        "entities": ["BigQuery", "Analytics Vendor", "Finance Ops"],
        "tags": ["vendor", "cost", "analytics", "migration", "bigquery"],
    },
    {
        "id": "DOC-004",
        "title": "Redis Cache Eviction & Product Catalog Latency Fix",
        "source_type": "Technical Spec / RFC",
        "date": "2026-10-22",
        "owner": "Team Alpha",
        "risk_level": "Medium",
        "content": (
            "Search service latency spiked to 2.4s during nightly product catalog syncs because "
            "the shared Redis cluster hit maxmemory and triggered noeviction write failures. "
            "Fix: Team Alpha switched Redis eviction policy to allkeys-lru, added a 2-hour TTL "
            "on catalog keys, and isolated search cache onto a dedicated shard."
        ),
        "summary": (
            "Resolved 2.4s search latency spikes during catalog syncs by switching Redis to "
            "allkeys-lru, enforcing a 2-hour TTL, and isolating the search cache shard."
        ),
        "decisions": [
            "Set Redis eviction policy to allkeys-lru across catalog clusters",
            "Enforce a 2-hour TTL on product catalog cache keys",
        ],
        "entities": ["Redis", "Team Alpha", "Search Service", "Catalog Sync"],
        "tags": ["redis", "latency", "caching", "scaling", "search"],
    },
    {
        "id": "DOC-005",
        "title": "Data Platform Sync — Checkout & Billing Telemetry Pipeline",
        "source_type": "Meeting Transcript",
        "date": "2026-11-05",
        "owner": "Rohan (Data Team)",
        "risk_level": "Low",
        "content": (
            "Decision: All checkout and billing telemetry will stream directly into BigQuery "
            "via Pub/Sub by January 15. Owner: Rohan (Data Team). Confirmed that no new "
            "telemetry pipelines may route through the legacy analytics vendor."
        ),
        "summary": (
            "Checkout and billing telemetry will stream directly into BigQuery via Pub/Sub by "
            "Jan 15 under Rohan; legacy analytics vendor routing is prohibited."
        ),
        "decisions": [
            "Stream checkout and billing telemetry directly to BigQuery via Pub/Sub by Jan 15",
            "Prohibit routing new telemetry streams through the legacy analytics vendor",
        ],
        "entities": ["BigQuery", "Rohan", "Data Team", "Payments Service", "Pub/Sub"],
        "tags": ["analytics", "bigquery", "telemetry", "migration", "payments"],
    },
    {
        "id": "DOC-006",
        "title": "Security Audit — Edge Rate Limiting & JWT Verification Policy",
        "source_type": "Policy / SOP",
        "date": "2026-11-19",
        "owner": "Platform Security",
        "risk_level": "High",
        "content": (
            "All public-facing REST and GraphQL APIs must enforce token-bucket rate limiting "
            "(300 requests/minute per API client) at the API Gateway and validate JWT signatures "
            "at the edge before forwarding requests to upstream microservices."
        ),
        "summary": (
            "Mandated 300 req/min edge token-bucket rate limiting and edge JWT signature "
            "validation across all public-facing APIs."
        ),
        "decisions": [
            "Enforce 300 req/min token-bucket rate limits at the API Gateway",
            "Validate JWT signatures at the edge prior to upstream routing",
        ],
        "entities": ["Platform Team", "JWT", "API Gateway", "Security Ops"],
        "tags": ["security", "jwt", "rate-limiting", "policy", "gateway"],
    },
    {
        "id": "DOC-007",
        "title": "Sprint 22 Retrospective — CI/CD Canary Rollout Guardrails",
        "source_type": "Sprint Retrospective",
        "date": "2026-11-24",
        "owner": "DevOps Guild",
        "risk_level": "Medium",
        "content": (
            "After a Friday evening deployment caused a 12-minute billing webhook outage, "
            "engineering agreed to enforce automated 10% canary rollouts for 15 minutes with "
            "automatic rollback if HTTP 5xx error rates exceed 0.5%."
        ),
        "summary": (
            "Adopted mandatory 10% canary rollouts with automatic rollback whenever HTTP 5xx "
            "errors exceed 0.5% following a billing webhook outage."
        ),
        "decisions": [
            "Require 10% canary rollout stage for 15 minutes on all production deploys",
            "Trigger automatic rollback when HTTP 5xx error rate exceeds 0.5%",
        ],
        "entities": ["DevOps Guild", "CI/CD Pipeline", "Payments Service"],
        "tags": ["deployment", "canary", "reliability", "504", "devops"],
    },
    {
        "id": "DOC-008",
        "title": "Enterprise Client Feedback — Onboarding Latency & SSO",
        "source_type": "Client Feedback",
        "date": "2026-11-29",
        "owner": "Customer Success",
        "risk_level": "Medium",
        "content": (
            "Three enterprise prospects requested SAML 2.0 SSO integration alongside our existing "
            "JWT flow and reported that dashboard cold-start queries took 4.8 seconds before caching."
        ),
        "summary": (
            "Enterprise prospects requested SAML 2.0 SSO compatibility with JWTs and flagged "
            "4.8s cold-start dashboard latency."
        ),
        "decisions": ["Scope SAML 2.0 SSO federated login compatible with 15-minute JWT issuance"],
        "entities": ["Customer Success", "Auth Service", "JWT", "Search Service"],
        "tags": ["sso", "enterprise", "authentication", "latency", "client"],
    },
    {
        "id": "DOC-009",
        "title": "Cloud FinOps Audit — Embedding Vector Storage Optimization",
        "source_type": "Research / Audit Report",
        "date": "2026-12-02",
        "owner": "AI Platform Team",
        "risk_level": "Low",
        "content": (
            "Benchmarking showed that truncating Gemini embeddings from 3072 dimensions to "
            "768 dimensions reduced vector memory footprint by 75% and sped up cosine similarity "
            "retrieval by 3.1x with less than 0.8% recall loss."
        ),
        "summary": (
            "Standardized on 768-dimensional embeddings to cut vector storage by 75% and speed "
            "up semantic retrieval 3.1x with negligible recall drop."
        ),
        "decisions": ["Standardize all internal semantic search indexes on 768-d Gemini embeddings"],
        "entities": ["AI Platform Team", "Gemini Embeddings", "Vector Index"],
        "tags": ["ai", "embeddings", "cost", "performance", "search"],
    },
    {
        "id": "DOC-010",
        "title": "Slack Engineering Thread — Mobile Offline Sync Strategy",
        "source_type": "Slack / Chat Thread",
        "date": "2026-12-04",
        "owner": "Priya (Platform Team)",
        "risk_level": "Low",
        "content": (
            "Mobile engineering confirmed that rotating refresh tokens eliminated 99.4% of "
            "unexpected logouts on flaky 4G networks. Next step: queue offline mutations locally "
            "and replay with idempotency keys on reconnect."
        ),
        "summary": (
            "Rotating refresh tokens cut mobile logouts by 99.4%; team approved idempotency-key "
            "offline mutation replay next."
        ),
        "decisions": ["Use idempotency keys for all queued mobile offline write replays"],
        "entities": ["Priya", "Platform Team", "Mobile Clients", "JWT"],
        "tags": ["mobile", "jwt", "offline", "reliability", "architecture"],
    },
]
# =============================================================================
# 4. PERSISTENCE & DOCUMENT PARSING LAYER
# =============================================================================
def load_memory() -> List[Dict[str, Any]]:
    """Loads organizational memory records from disk or seeds with sample enterprise data."""
    if not os.path.exists(MEMORY_FILE):
        save_memory(SAMPLE_DATA)
        return [dict(item) for item in SAMPLE_DATA]
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, list) and data:
                return data
    except Exception:
        pass
    save_memory(SAMPLE_DATA)
    return [dict(item) for item in SAMPLE_DATA]

def save_memory(records: List[Dict[str, Any]]) -> None:
    """Persists organizational memory records cleanly to JSON storage."""
    with open(MEMORY_FILE, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)

def extract_text_from_upload(uploaded_file) -> str:
    """Safely extracts plain text from uploaded .pdf, .txt, .md, .csv, or .json files."""
    if uploaded_file is None:
        return ""
    try:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes:
            return ""
        filename = uploaded_file.name.lower()
        if filename.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages).strip()
        return raw_bytes.decode("utf-8", errors="ignore").strip()
    except Exception as exc:
        st.warning(f"Could not read {getattr(uploaded_file, 'name', 'file')}: {exc}")
        return ""


def clean_json_text(raw: Optional[str]) -> str:
    """Strips optional markdown code fences from structured JSON model responses."""
    text = (raw or "").strip()
    if text.startswith("```"):
        parts = text.split("\n", 1)
        text = parts[1] if len(parts) > 1 else text
        text = text.rsplit("```", 1)[0].strip()
    return text

def format_memory_context(memory_records: List[Dict[str, Any]]) -> str:
    """Formats memory records into a rich, citation-ready context block for Gemini."""
    blocks = []
    for rec in memory_records:
        decisions = "; ".join(rec.get("decisions", [])) or "None"
        entities = ", ".join(rec.get("entities", [])) or "None"
        owner = rec.get("owner", "Unassigned")
        blocks.append(
            f"[{rec['id']}] Title: {rec['title']} | Type: {rec['source_type']} | "
            f"Date: {rec['date']} | Owner: {owner}\n"
            f"Decisions: {decisions}\n"
            f"Entities: {entities}\n"
            f"Content: {rec['content']}"
        )
    return "\n\n".join(blocks)
# =============================================================================
# 5. SEMANTIC VECTOR ENGINE & HYBRID RETRIEVAL
# =============================================================================
def get_embedding(client: genai.Client, text: str) -> Optional[List[float]]:
    """Generates a 768-dimensional semantic embedding vector via Gemini Embeddings."""
    try:
        resp = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text[:4000],
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMS),
        )
        return resp.embeddings[0].values
    except Exception:
        return None

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Computes cosine similarity between two equal-length embedding vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return dot / (norm1 * norm2) if norm1 and norm2 else 0.0

def lexical_overlap_score(query: str, rec: Dict[str, Any]) -> float:
    """Computes a lightweight lexical boost score to complement semantic similarity."""
    q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    if not q_tokens:
        return 0.0
    haystack = " ".join(
        [
            rec.get("title", ""),
            rec.get("summary", ""),
            rec.get("content", ""),
            " ".join(rec.get("tags", [])),
            " ".join(rec.get("entities", [])),
        ]
    ).lower()
    h_tokens = set(re.findall(r"[a-z0-9]{3,}", haystack))
    overlap = len(q_tokens & h_tokens)
    return min(1.0, overlap / max(len(q_tokens), 1))

def semantic_retrieve(
    client: genai.Client,
    query: str,
    memory_records: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Tuple[Dict[str, Any], Optional[float]]]:
    """Ranks organizational memory using 768-d semantic embeddings + lexical fusion."""
    query_vec = get_embedding(client, query)
    if not query_vec:
        fallback = [
            (rec, round(lexical_overlap_score(query, rec), 3))
            for rec in memory_records
        ]
        fallback.sort(key=lambda item: item[1], reverse=True)
        return fallback[:top_k]

    scored: List[Tuple[Dict[str, Any], float]] = []
    updated = False
    for rec in memory_records:
        if not rec.get("embedding"):
            vec = get_embedding(client, f"{rec['title']}\n{rec['content']}")
            if vec:
                rec["embedding"] = vec
                updated = True
        vec_score = cosine_similarity(query_vec, rec["embedding"]) if rec.get("embedding") else 0.0
        lex_score = lexical_overlap_score(query, rec)
        blended = 0.85 * vec_score + 0.15 * lex_score
        scored.append((rec, blended))

    if updated:
        save_memory(memory_records)

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]
# =============================================================================
# 6. GENERATIVE AI ENGINES (EXTRACTION, DISCOVERY, Q&A, AUDIT, CONFLICT SCAN)
# =============================================================================
def evaluate_grounding(
    answer_text: str,
    memory_records: List[Dict[str, Any]],
    ranked: List[Tuple[Dict[str, Any], Optional[float]]],
) -> Dict[str, Any]:
    """Audits every AI answer for valid source citations and hallucination risk."""
    valid_ids = {rec["id"] for rec in memory_records}
    cited_ids = sorted(set(re.findall(r"DOC-\d{3}", answer_text or "")))
    verified = [cid for cid in cited_ids if cid in valid_ids]
    invalid = [cid for cid in cited_ids if cid not in valid_ids]
    top_score = ranked[0][1] if ranked and ranked[0][1] is not None else None

    if invalid:
        confidence = 42
        risk = "HIGH (UNVERIFIED ID)"
    elif verified:
        confidence = min(99, int(74 + (top_score or 0.65) * 25))
        risk = "LOW"
    elif "not documented" in (answer_text or "").lower():
        confidence = 94
        risk = "LOW (SAFE ABSTENTION)"
    else:
        confidence = 52
        risk = "MEDIUM (NO CITATION)"

    return {
        "verified_citations": verified,
        "confidence": confidence,
        "hallucination_risk": risk,
        "top_similarity": f"{top_score:.2f}" if top_score is not None else "N/A",
    }

def extract_knowledge_units(
    client: genai.Client,
    title: str,
    content: str,
) -> Dict[str, Any]:
    """Extracts structured summary, decisions, entities, tags, owner, and risk level."""
    prompt = f"""Analyze this organizational record and extract structured knowledge.
Return ONLY valid JSON with these exact keys:
- "summary": 1-2 sentence executive summary
- "decisions": list of concrete decisions or resolutions made (empty list if none)
- "entities": list of teams, people, tools, vendors, or systems mentioned
- "tags": 3-5 short lowercase topic tags
- "owner": team or person responsible (or "Unassigned" if not stated)
- "risk_level": one of "Low", "Medium", "High"

Title: {title}
Content: {content}
"""
    try:
        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        parsed = json.loads(clean_json_text(resp.text))
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {
        "summary": content[:160],
        "decisions": [],
        "entities": [],
        "tags": [],
        "owner": "Unassigned",
        "risk_level": "Low",
    }

def discover_forgotten_knowledge(
    client: genai.Client,
    current_activity: str,
    memory_records: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Proactively detects forgotten past solutions, conflicts, and related historical context."""
    if not memory_records:
        return []
    ranked = semantic_retrieve(client, current_activity, memory_records, top_k=6)
    top_records = [rec for rec, _ in ranked]
    context = format_memory_context(top_records)

    prompt = f"""You are Project Echo's Forgotten Knowledge Discovery engine.
Compare the CURRENT ACTIVITY / NEW RECORD against HISTORICAL ORGANIZATIONAL MEMORY.

Find up to 4 high-value connections:
1. "Forgotten Solution": An older record solved a similar technical/business issue or contains a reusable lesson.
2. "Conflict": The current activity contradicts, reverses, or risks violating an earlier organizational decision or policy.
3. "Related Context": Crucial historical reasoning, owner context, or dependency the team should know immediately.

Return ONLY a JSON array of objects. Each object MUST have:
- "type": one of "Forgotten Solution", "Conflict", "Related Context"
- "source_id": exact record ID (e.g., "DOC-001")
- "source_title": exact title of that record
- "why_it_matters": 1-2 concrete sentences explaining the connection or conflict and the recommended action.

If nothing is relevant, return [].

=== CURRENT ACTIVITY / NEW RECORD ===
{current_activity}

=== HISTORICAL ORGANIZATIONAL MEMORY ===
{context}
"""
    try:
        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        data = json.loads(clean_json_text(resp.text))
        return data if isinstance(data, list) else []
    except Exception as exc:
        st.error(f"Scan error: {exc}")
        return []

def audit_global_conflicts(
    client: genai.Client,
    memory_records: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Scans the entire memory bank to surface contradictions, overlaps, or evolving decisions."""
    if len(memory_records) < 2:
        return []
    context = format_memory_context(memory_records[-15:])
    prompt = f"""You are Project Echo's Organizational Memory Evolution & Conflict Auditor.
Review the records below and identify up to 4 cross-document relationships:
- "Evolution": A newer record builds on, refines, or validates an earlier decision.
- "Conflict": Two records contradict each other or represent tension between teams.
- "Recurring Theme": Multiple teams facing or solving related systemic issues.

Return ONLY a JSON array of objects with exact keys:
- "category": one of "Evolution", "Conflict", "Recurring Theme"
- "records": list of involved record IDs (e.g., ["DOC-002", "DOC-006"])
- "headline": short 5-8 word title
- "insight": 1-2 sentences explaining the cross-document pattern.

=== ORGANIZATIONAL MEMORY ===
{context}
"""
    try:
        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        data = json.loads(clean_json_text(resp.text))
        return data if isinstance(data, list) else []
    except Exception as exc:
        st.error(f"Global audit error: {exc}")
        return []

def ask_echo(
    client: genai.Client,
    question: str,
    memory_records: List[Dict[str, Any]],
    chat_history: List[Dict[str, Any]],
    role: str = "All Roles (General)",
) -> Tuple[str, List[Tuple[Dict[str, Any], Optional[float]]], Dict[str, Any]]:
    """Answers natural-language queries with semantic retrieval, role tuning, and grounding audit."""
    ranked = semantic_retrieve(client, question, memory_records, top_k=5)
    top_records = [rec for rec, _ in ranked]
    knowledge_context = format_memory_context(top_records)
    recent_chat = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:]
    )
    role_meta = ROLE_PROFILES.get(role, ROLE_PROFILES["All Roles (General)"])

    prompt = f"""You are Project Echo, an AI Organizational Memory System.
Active Role Perspective: {role}
Role Instruction: {role_meta['instruction']}

Answer the user's question using ONLY the retrieved organizational memory records below.
Strict Grounding Rules:
1. Cite specific record IDs and titles (e.g., [DOC-001: Payments Service Post-Mortem]) for EVERY claim.
2. If the answer is not present in the records, explicitly state that it is not documented in organizational memory — never fabricate facts.
3. Highlight the reasoning behind decisions, owners, and historical evolution when relevant.

=== RETRIEVED ORGANIZATIONAL MEMORY ===
{knowledge_context}

=== RECENT CONVERSATION ===
{recent_chat}

=== USER QUESTION ===
{question}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    answer_text = response.text or "No response generated."
    audit = evaluate_grounding(answer_text, memory_records, ranked)
    return answer_text, ranked, audit
# =============================================================================
# 7. KNOWLEDGE GAP ANALYZER & EXPORT BUILDERS
# =============================================================================
def analyze_knowledge_gaps(memory_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Detects organizational documentation gaps, single-source risks, and unassigned decisions."""
    present_types = {r.get("source_type", "Other") for r in memory_records}
    missing_types = [s for s in SOURCE_TYPES if s not in present_types]
    unassigned = [r["id"] for r in memory_records if not r.get("owner") or r.get("owner") == "Unassigned"]
    no_decisions = [r["id"] for r in memory_records if not r.get("decisions")]
    entity_freq = Counter(e for r in memory_records for e in r.get("entities", []))
    bus_factor_entities = [ent for ent, cnt in entity_freq.items() if cnt == 1][:6]

    coverage_pct = int(round((len(present_types) / max(len(SOURCE_TYPES), 1)) * 100))
    return {
        "coverage_pct": coverage_pct,
        "missing_types": missing_types[:6],
        "unassigned_records": unassigned,
        "no_decision_records": no_decisions,
        "single_mention_entities": bus_factor_entities,
    }

def build_decision_brief_markdown(memory_records: List[Dict[str, Any]]) -> str:
    """Exports a clean Markdown Executive Decision Brief from organizational memory."""
    lines = [
        "# Project Echo — Organizational Decision & Memory Brief",
        f"_Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
        f"- **Total Memory Records:** {len(memory_records)}",
        f"- **Total Decisions Captured:** {sum(len(r.get('decisions', [])) for r in memory_records)}",
        f"- **Connected Entities:** {len({e for r in memory_records for e in r.get('entities', [])})}",
        "",
    ]
    for rec in sorted(memory_records, key=lambda r: r.get("date", ""), reverse=True):
        lines.append(f"## [{rec['id']}] {rec['title']}")
        lines.append(
            f"**Type:** {rec.get('source_type', 'N/A')}  |  "
            f"**Date:** {rec.get('date', 'N/A')}  |  "
            f"**Owner:** {rec.get('owner', 'Unassigned')}"
        )
        if rec.get("summary"):
            lines.append(f"\n**Summary:** {rec['summary']}")
        if rec.get("decisions"):
            lines.append("\n**Key Decisions:**")
            for dec in rec["decisions"]:
                lines.append(f"- {dec}")
        if rec.get("entities"):
            lines.append(f"\n**Entities:** {', '.join(rec['entities'])}")
        if rec.get("tags"):
            lines.append(f"**Tags:** {', '.join('#' + t for t in rec['tags'])}")
        lines.append("")
    return "\n".join(lines)

def build_decisions_csv(memory_records: List[Dict[str, Any]]) -> str:
    """Exports all extracted organizational decisions as a downloadable CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Record ID", "Date", "Source Type", "Owner", "Risk", "Title", "Decision"])
    for rec in memory_records:
        for dec in rec.get("decisions", []):
            writer.writerow([
                rec.get("id", ""),
                rec.get("date", ""),
                rec.get("source_type", ""),
                rec.get("owner", "Unassigned"),
                rec.get("risk_level", "Low"),
                rec.get("title", ""),
                dec,
            ])
    return buf.getvalue()

def build_clean_json_export(memory_records: List[Dict[str, Any]]) -> str:
    """Exports memory records without large raw embedding arrays for clean sharing."""
    stripped = [
        {k: v for k, v in rec.items() if k != "embedding"}
        for rec in memory_records
    ]
    return json.dumps(stripped, indent=2, ensure_ascii=False)
# =============================================================================
# 8. FUTURISTIC INTERACTIVE VISUALIZATION COMPONENTS
# =============================================================================
def render_neural_constellation_banner(memory_records: List[Dict[str, Any]]) -> None:
    """Renders a sleek, ultra-smooth interactive 60fps neural mesh header strip."""
    total_nodes = len(memory_records) + len({e for r in memory_records for e in r.get("entities", [])})
    html = f"""
    <html>
      <head>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style>
          * {{ box-sizing: border-box; margin: 0; padding: 0; }}
          body {{ background: transparent; overflow: hidden; font-family: 'Inter', sans-serif; }}
          .hud-strip {{ position: relative; width: 100%; height: 78px; border-radius: 16px; background: linear-gradient(90deg, rgba(7, 10, 26, 0.94), rgba(15, 12, 42, 0.90), rgba(7, 10, 26, 0.92)); border: 1px solid rgba(99, 102, 241, 0.30); box-shadow: 0 12px 32px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(165, 180, 252, 0.16); overflow: hidden; }}
          canvas {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
          .overlay {{ position: relative; z-index: 2; height: 100%; display: flex; align-items: center; justify-content: space-between; padding: 0 22px; }}
          .left-status {{ display: flex; align-items: center; gap: 10px; }}
          .dot {{ width: 9px; height: 9px; border-radius: 50%; background: #6366F1; box-shadow: 0 0 14px #6366F1; animation: blink 2s ease-in-out infinite; }}
          @keyframes blink {{ 0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.45; transform: scale(1.35); }}
          }}
          .status-txt {{ font-family: 'Space Grotesk', sans-serif; font-size: 12px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: #A5B4FC; }}
          .metrics {{ display: flex; gap: 12px; }}
          .pill {{ font-size: 11px; font-weight: 600; color: #C7D2FE; background: rgba(99, 102, 241, 0.10); border: 1px solid rgba(99, 102, 241, 0.30); padding: 5px 12px; border-radius: 999px; backdrop-filter: blur(8px); }}
          .pill-mag {{ color: #A78BFA; background: rgba(139, 92, 246, 0.12); border-color: rgba(139, 92, 246, 0.34); }}
        </style>
      </head>
      <body>
        <div class="hud-strip">
          <canvas id="mesh"></canvas>
          <div class="overlay">
            <div class="left-status">
              <div class="dot"></div>
              <div class="status-txt">Neural Memory Mesh Online • {total_nodes} Active Synapses</div>
            </div>
            <div class="metrics">
              <div class="pill">Model: {MODEL_NAME}</div>
              <div class="pill">Embeddings: 768-d Vector</div>
              <div class="pill pill-mag">Echo Radar: Armed</div>
            </div>
          </div>
        </div>

        <script>
          const canvas = document.getElementById('mesh');
          const ctx = canvas.getContext('2d');
          let w = 0, h = 0;

          function resize() {{
            const dpr = window.devicePixelRatio || 1;
            w = canvas.clientWidth;
            h = canvas.clientHeight;
            canvas.width = w * dpr;
            canvas.height = h * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          }}
          resize();
          window.addEventListener('resize', resize);

          const pts = [];
          const colors = ['#6366F1', '#2563EB', '#8B5CF6', '#94A3B8'];
          for (let i = 0; i < 34; i++) {{
            pts.push({{
              x: Math.random() * 1100,
              y: Math.random() * 78,
              vx: (Math.random() - 0.5) * 0.45,
              vy: (Math.random() - 0.5) * 0.25,
              r: 1.5 + Math.random() * 1.8,
              c: colors[i % colors.length]
            }});
          }}

          function frame() {{
            ctx.clearRect(0, 0, w, h);
            for (let i = 0; i < pts.length; i++) {{
              const p = pts[i];
              p.x += p.vx;
              p.y += p.vy;
              if (p.x < 0 || p.x > w) p.vx *= -1;
              if (p.y < 6 || p.y > h - 6) p.vy *= -1;

              for (let j = i + 1; j < pts.length; j++) {{
                const q = pts[j];
                const dx = p.x - q.x;
                const dy = p.y - q.y;
                const dist = Math.hypot(dx, dy);
                if (dist < 110) {{
                  const alpha = (1 - dist / 110) * 0.28;
                  ctx.beginPath();
                  ctx.moveTo(p.x, p.y);
                  ctx.lineTo(q.x, q.y);
                  ctx.strokeStyle = 'rgba(99, 102, 241, ' + alpha.toFixed(3) + ')';
                  ctx.lineWidth = 0.9;
                  ctx.stroke();
                }}
              }}

              ctx.beginPath();
              ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
              ctx.fillStyle = p.c;
              ctx.fill();
            }}
            requestAnimationFrame(frame);
          }}
          frame();
        </script>
      </body>
    </html>
    """
    components.html(html, height=88)

def render_echo_alerts(alerts: List[Dict[str, str]]) -> None:
    """Renders stylized holographic alert cards for forgotten solutions, conflicts, and context."""
    for alert in alerts:
        kind = alert.get("type", "Related Context")
        src_id = alert.get("source_id", "")
        src_title = alert.get("source_title", "")
        why = alert.get("why_it_matters", "")
        if kind == "Conflict":
            cls, icon, label = "alert-conflict", SVG_ICONS["alert"], "CONFLICT DETECTED"
        elif kind == "Forgotten Solution":
            cls, icon, label = "alert-solution", SVG_ICONS["spark"], "FORGOTTEN SOLUTION"
        else:
            cls, icon, label = "alert-context", SVG_ICONS["radar"], "RELATED CONTEXT"

        st.markdown(f"""
        <div class="echo-alert {cls}">
          <div class="echo-alert-top">
            <span class="echo-alert-pill">{icon} {label}</span>
            <span class="echo-alert-src">[{src_id}] {src_title}</span>
          </div>
          <div class="echo-alert-body">{why}</div>
        </div>
        """, unsafe_allow_html=True)

def render_analytics_charts(memory_records: List[Dict[str, Any]]) -> None:
    """Renders a 4-chart interactive Chart.js analytics dashboard with volumetric styling."""
    source_counts = Counter(r.get("source_type", "Other") for r in memory_records)
    entity_counts = Counter(e for r in memory_records for e in r.get("entities", [])).most_common(8)
    tag_counts = Counter(t for r in memory_records for t in r.get("tags", [])).most_common(6)
    date_counts = Counter(r.get("date", "Unknown")[:7] for r in memory_records)

    sorted_months = sorted(date_counts.keys())
    month_docs = [date_counts[m] for m in sorted_months]
    month_decisions = [
        sum(len(r.get("decisions", [])) for r in memory_records if r.get("date", "")[:7] == m)
        for m in sorted_months
    ]

    src_labels = list(source_counts.keys())
    src_vals = list(source_counts.values())
    ent_labels = [e[0] for e in entity_counts] or ["No entities"]
    ent_vals = [e[1] for e in entity_counts] or [0]
    tag_labels = [f"#{t[0]}" for t in tag_counts] or ["#general"]
    tag_vals = [t[1] for t in tag_counts] or [0]

    html = f"""
    <html>
      <head>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style>
          * {{ box-sizing: border-box; font-family: 'Inter', sans-serif; }}
          body {{ margin: 0; background: transparent; color: #F1F5F9; }}
          .grid-2 {{ display: grid; grid-template-columns: 1fr 1.3fr; gap: 16px; margin-bottom: 16px; }}
          .grid-2-rev {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }}
          .card {{ background: linear-gradient(155deg, rgba(10, 14, 34, 0.92), rgba(6, 8, 22, 0.96)); border: 1px solid rgba(99, 102, 241, 0.26); border-radius: 18px; padding: 18px 22px; box-shadow: 0 16px 40px rgba(0, 0, 0, 0.72), inset 0 1px 0 rgba(129, 140, 248, 0.14); transition: border-color 0.45s cubic-bezier(0.16, 1, 0.3, 1), transform 0.45s cubic-bezier(0.16, 1, 0.3, 1); }}
          .card:hover {{ border-color: rgba(99, 102, 241, 0.62); transform: translateY(-2px); }}
          .card-title {{ font-family: 'Space Grotesk', sans-serif; font-size: 12px; font-weight: 700; letter-spacing: 0.10em; text-transform: uppercase; color: #7C3AED; margin: 0 0 12px 0; }}
          .chart-box {{ position: relative; height: 240px; }}
          @media (max-width: 720px) {{
            .grid-2, .grid-2-rev {{ grid-template-columns: 1fr !important; }}
            .chart-box {{ height: 220px; }}
          }}
        </style>
      </head>
      <body>
        <div class="grid-2">
          <div class="card">
            <div class="card-title">◈ Knowledge Sources Mix</div>
            <div class="chart-box"><canvas id="sourceChart"></canvas></div>
          </div>
          <div class="card">
            <div class="card-title">◈ Top Connected Entities & Systems</div>
            <div class="chart-box"><canvas id="entityChart"></canvas></div>
          </div>
        </div>
        <div class="grid-2-rev">
          <div class="card">
            <div class="card-title">◈ Memory Growth & Decision Velocity</div>
            <div class="chart-box"><canvas id="timelineChart"></canvas></div>
          </div>
          <div class="card">
            <div class="card-title">◈ Topic Cluster Radar</div>
            <div class="chart-box"><canvas id="polarChart"></canvas></div>
          </div>
        </div>

        <script>
          Chart.defaults.color = '#94A3B8';
          Chart.defaults.borderColor = 'rgba(148, 163, 184, 0.10)';
          Chart.defaults.animation = {{ duration: 1150, easing: 'easeOutQuart' }};

          new Chart(document.getElementById('sourceChart'), {{
            type: 'doughnut',
            data: {{
              labels: {json.dumps(src_labels)},
              datasets: [{{
                data: {json.dumps(src_vals)},
                backgroundColor: ['#6366F1', '#2563EB', '#8B5CF6', '#94A3B8', '#818CF8', '#2DD4BF', '#F472B6', '#60A5FA'],
                borderColor: '#040714',
                borderWidth: 3,
                hoverOffset: 10
              }}]
            }},
            options: {{
              responsive: true,
              maintainAspectRatio: false,
              cutout: '66%',
              plugins: {{
                legend: {{ position: 'bottom', labels: {{ padding: 12, usePointStyle: true, font: {{ size: 11 }} }} }}
              }}
            }}
          }});

          new Chart(document.getElementById('entityChart'), {{
            type: 'bar',
            data: {{
              labels: {json.dumps(ent_labels)},
              datasets: [{{
                label: 'Mentions',
                data: {json.dumps(ent_vals)},
                backgroundColor: 'rgba(99, 102, 241, 0.78)',
                borderColor: '#818CF8',
                borderWidth: 1,
                borderRadius: 9
              }}]
            }},
            options: {{
              indexAxis: 'y',
              responsive: true,
              maintainAspectRatio: false,
              plugins: {{ legend: {{ display: false }} }},
              scales: {{
                x: {{ beginAtZero: true, ticks: {{ stepSize: 1 }} }},
                y: {{ grid: {{ display: false }} }}
              }}
            }}
          }});

          const ctx = document.getElementById('timelineChart').getContext('2d');
          const grad1 = ctx.createLinearGradient(0, 0, 0, 240);
          grad1.addColorStop(0, 'rgba(99, 102, 241, 0.45)');
          grad1.addColorStop(1, 'rgba(99, 102, 241, 0.01)');

          const grad2 = ctx.createLinearGradient(0, 0, 0, 240);
          grad2.addColorStop(0, 'rgba(139, 92, 246, 0.38)');
          grad2.addColorStop(1, 'rgba(139, 92, 246, 0.01)');

          new Chart(ctx, {{
            type: 'line',
            data: {{
              labels: {json.dumps(sorted_months)},
              datasets: [
                {{
                  label: 'Records Captured',
                  data: {json.dumps(month_docs)},
                  borderColor: '#6366F1',
                  backgroundColor: grad1,
                  fill: true,
                  tension: 0.42,
                  pointRadius: 5,
                  pointBackgroundColor: '#A5B4FC'
                }},
                {{
                  label: 'Decisions Extracted',
                  data: {json.dumps(month_decisions)},
                  borderColor: '#8B5CF6',
                  backgroundColor: grad2,
                  fill: true,
                  tension: 0.42,
                  pointRadius: 5,
                  pointBackgroundColor: '#A78BFA'
                }}
              ]
            }},
            options: {{
              responsive: true,
              maintainAspectRatio: false,
              plugins: {{ legend: {{ position: 'top', labels: {{ usePointStyle: true }} }} }},
              scales: {{
                y: {{ beginAtZero: true, ticks: {{ stepSize: 1 }} }},
                x: {{ grid: {{ display: false }} }}
              }}
            }}
          }});

          new Chart(document.getElementById('polarChart'), {{
            type: 'polarArea',
            data: {{
              labels: {json.dumps(tag_labels)},
              datasets: [{{
                data: {json.dumps(tag_vals)},
                backgroundColor: [
                  'rgba(99, 102, 241, 0.55)',
                  'rgba(37, 99, 235, 0.55)',
                  'rgba(139, 92, 246, 0.55)',
                  'rgba(148, 163, 184, 0.55)',
                  'rgba(45, 212, 191, 0.55)',
                  'rgba(129, 140, 248, 0.55)'
                ],
                borderColor: '#040714',
                borderWidth: 2
              }}]
            }},
            options: {{
              responsive: true,
              maintainAspectRatio: false,
              scales: {{
                r: {{
                  grid: {{ color: 'rgba(148, 163, 184, 0.14)' }},
                  ticks: {{ display: false }}
                }}
              }},
              plugins: {{
                legend: {{ position: 'bottom', labels: {{ padding: 10, usePointStyle: true, font: {{ size: 11 }} }} }}
              }}
            }}
          }});
        </script>
      </body>
    </html>
    """
    components.html(html, height=625)

def render_knowledge_graph(
    memory_records: List[Dict[str, Any]],
    mode: str = "Full Graph (Docs + Entities + Tags)",
) -> None:
    """Renders an interactive, glowing vis-network knowledge graph with mode filters."""
    nodes = []
    edges = []
    seen_nodes = set()

    include_entities = mode in ("Full Graph (Docs + Entities + Tags)", "Documents + Entities Only")
    include_tags = mode in ("Full Graph (Docs + Entities + Tags)", "Documents + Tags Only")

    for rec in memory_records:
        doc_id = rec["id"]
        if doc_id not in seen_nodes:
            nodes.append({
                "id": doc_id,
                "label": f"{doc_id}\n{rec['title'][:22]}",
                "title": f"{rec['title']} | {rec['source_type']} ({rec['date']})",
                "color": {"background": "#3730A3", "border": "#94A3B8"},
                "shape": "box",
                "font": {"color": "#ffffff", "face": "Space Grotesk, sans-serif"},
            })
            seen_nodes.add(doc_id)

        if include_entities:
            for ent in rec.get("entities", []):
                ent_id = f"ent:{ent}"
                if ent_id not in seen_nodes:
                    nodes.append({
                        "id": ent_id,
                        "label": ent,
                        "color": {"background": "#6366F1", "border": "#C7D2FE"},
                        "shape": "ellipse",
                        "font": {"color": "#F8FAFC", "face": "Inter, sans-serif", "bold": True},
                    })
                    seen_nodes.add(ent_id)
                edges.append({"from": doc_id, "to": ent_id, "label": "mentions"})

        if include_tags:
            for tag in rec.get("tags", []):
                tag_id = f"tag:{tag}"
                if tag_id not in seen_nodes:
                    nodes.append({
                        "id": tag_id,
                        "label": f"#{tag}",
                        "color": {"background": "#8B5CF6", "border": "#C4B5FD"},
                        "shape": "dot",
                        "size": 12,
                        "font": {"color": "#F1F5F9", "face": "Inter, sans-serif"},
                    })
                    seen_nodes.add(tag_id)
                edges.append({"from": doc_id, "to": tag_id, "dashes": True})

    html = f"""
    <html>
      <head>
        <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
        <style>
          body {{ margin: 0; background: transparent; }}
          #graph {{
            width: 100%;
            height: 540px;
            background:
              radial-gradient(circle at 50% 22%, rgba(99, 102, 241, 0.12) 0%, transparent 55%),
              radial-gradient(circle at 80% 80%, rgba(139, 92, 246, 0.08) 0%, transparent 45%),
              linear-gradient(180deg, #090B22 0%, #03050F 100%);
            border: 1px solid rgba(99, 102, 241, 0.34);
            border-radius: 18px;
            box-shadow: inset 0 0 60px rgba(99, 102, 241, 0.09);
          }}
        </style>
      </head>
      <body>
        <div id="graph"></div>
        <script>
          const nodes = new vis.DataSet({json.dumps(nodes)});
          const edges = new vis.DataSet({json.dumps(edges)});
          const container = document.getElementById("graph");
          const data = {{ nodes, edges }};
          const options = {{
            physics: {{
              stabilization: true,
              barnesHut: {{ springLength: 145, damping: 0.24 }}
            }},
            interaction: {{ hover: true, navigationButtons: true }},
            edges: {{
              color: {{ color: "rgba(148, 163, 184, 0.36)", highlight: "#6366F1" }},
              font: {{ size: 10, color: "#94A3B8" }},
              smooth: {{ type: "dynamic" }}
            }}
          }};
          new vis.Network(container, data, options);
        </script>
      </body>
    </html>
    """
    components.html(html, height=560)

def render_connection_matrix(memory_records: List[Dict[str, Any]]) -> None:
    """Renders an interactive HTML heatmap showing shared entity/tag strength across documents."""
    recs = memory_records[:8]
    if len(recs) < 2:
        st.info("Add at least 2 records to view the cross-document connection matrix.")
        return

    header_cells = "".join(f"<th>{r['id']}</th>" for r in recs)
    body_rows = []
    for r1 in recs:
        set1 = set(r1.get("entities", [])) | set(r1.get("tags", []))
        cells = [f"<td class='row-head'>{r1['id']}</td>"]
        for r2 in recs:
            if r1["id"] == r2["id"]:
                cells.append("<td class='diag'>—</td>")
            else:
                set2 = set(r2.get("entities", [])) | set(r2.get("tags", []))
                shared = sorted(set1 & set2)
                score = len(shared)
                alpha = min(0.78, 0.08 + score * 0.22) if score else 0.03
                bg = f"rgba(99, 102, 241, {alpha:.2f})" if score else "rgba(255,255,255,0.02)"
                tip = ", ".join(shared) if shared else "No shared links"
                cells.append(f"<td title='{tip}' style='background:{bg};'>{score}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    html = f"""
    <html>
      <head>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style>
          body {{ margin: 0; background: transparent; font-family: 'Inter', sans-serif; color: #E2E8F0; }}
          .mat-card {{ background: linear-gradient(155deg, rgba(10, 14, 34, 0.92), rgba(6, 8, 22, 0.96)); border: 1px solid rgba(99, 102, 241, 0.26); border-radius: 16px; padding: 16px 20px; }}
          .mat-title {{ font-family: 'Space Grotesk', sans-serif; font-size: 12px; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: #7C3AED; margin-bottom: 12px; }}
          table {{ width: 100%; border-collapse: separate; border-spacing: 4px; text-align: center; }}
          th {{ font-size: 11px; color: #818CF8; padding: 6px; font-weight: 700; }}
          td {{ padding: 8px 6px; border-radius: 7px; font-size: 12px; font-weight: 700; color: #FFFFFF; border: 1px solid rgba(99, 102, 241, 0.10); }}
          .row-head {{ color: #818CF8; background: transparent; border: none; text-align: left; font-size: 11px; }}
          .diag {{ color: #475569; background: rgba(255,255,255,0.02); }}
        </style>
      </head>
      <body>
        <div class="mat-card">
          <div class="mat-title">◈ Cross-Document Semantic Overlap Matrix (Hover Cells for Shared Links)</div>
          <table>
            <thead><tr><th></th>{header_cells}</tr></thead>
            <tbody>{"".join(body_rows)}</tbody>
          </table>
        </div>
      </body>
    </html>
    """
    components.html(html, height=min(420, 120 + len(recs) * 38))
# =============================================================================
# 9. MASTER FUTURISTIC VOLUMETRIC CSS ENGINE
# =============================================================================
def inject_futuristic_css() -> None:
    """Injects a clean, minimalist dark-navy & purple stylesheet with calm surfaces and smooth motion."""
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

      @keyframes springReveal {
        0%   { opacity: 0; transform: translate3d(0, 12px, 0); }
        100% { opacity: 1; transform: translate3d(0, 0, 0); }
      }
      @keyframes textFlow {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
      }

      header[data-testid="stHeader"] { background: transparent !important; }

      .stApp {
        background-color: #040611;
        background-image:
          radial-gradient(ellipse 65% 35% at 50% -10%, rgba(99, 102, 241, 0.16) 0%, transparent 65%),
          radial-gradient(circle at 85% 20%, rgba(139, 92, 246, 0.10) 0%, transparent 40%);
        color: #E2E8F0;
      }

      [data-testid="stSidebar"] {
        background: #060916;
        border-right: 1px solid rgba(148, 163, 184, 0.12);
      }

      .block-container {
        padding-top: 3.2rem !important;
        padding-bottom: 3rem;
        max-width: 1020px;
        margin: 0 auto;
      }

      /* Clean, Minimal Hero */
      .echo-hero {
        text-align: center;
        padding: 1.4rem 1.8rem;
        border-radius: 18px;
        background: rgba(12, 16, 36, 0.58);
        border: 1px solid rgba(129, 140, 248, 0.20);
        animation: springReveal 0.65s cubic-bezier(0.16, 1, 0.3, 1) both;
        margin-bottom: 1.25rem;
      }
      .hero-brand { display: inline-flex; align-items: center; gap: 10px; justify-content: center; }
      .echo-title {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 2.35rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        margin: 0;
        background: linear-gradient(90deg, #F8FAFC 0%, #A5B4FC 55%, #8B5CF6 100%);
        background-size: 200% auto;
        animation: textFlow 10s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
      }
      .echo-subtitle {
        color: #94A3B8;
        font-size: 0.92rem;
        margin: 0.35rem auto 0 auto;
        max-width: 580px;
      }

      /* Smooth Subtle Inputs */
      input, textarea, [data-baseweb="select"] > div {
        transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
      }
      input:focus, textarea:focus {
        box-shadow: 0 0 0 1px rgba(129, 140, 248, 0.55) !important;
      }

      /* Minimal Flat KPI Strip */
      .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.75rem;
        margin: 1.15rem 0 1.25rem 0;
      }
      .kpi-card {
        background: rgba(12, 16, 36, 0.52);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: center;
        transition: border-color 0.25s ease, transform 0.25s ease;
      }
      .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(129, 140, 248, 0.42);
      }
      .kpi-top-c, .kpi-top-b, .kpi-top-m, .kpi-top-s { border-top: 1px solid rgba(148, 163, 184, 0.14); }
      .kpi-head {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
      }
      .kpi-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        margin-top: 0.2rem;
        color: #F8FAFC;
      }

      /* Clean Audit Strip */
      .audit-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.6rem;
        padding-top: 0.5rem;
        border-top: 1px solid rgba(148, 163, 184, 0.12);
      }
      .audit-chip {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-size: 0.72rem;
        font-weight: 500;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.10);
        border: 1px solid rgba(129, 140, 248, 0.24);
        color: #C7D2FE;
      }
      .audit-chip-mag {
        background: rgba(139, 92, 246, 0.12);
        border-color: rgba(167, 139, 250, 0.28);
        color: #DDD6FE;
      }

      /* Simple Clean Tabs */
      .stTabs [data-baseweb="tab-list"] {
        justify-content: center;
        gap: 0.35rem;
        background: rgba(12, 16, 36, 0.62);
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.14);
        margin-bottom: 1.1rem;
      }
      .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.45rem 0.95rem;
        color: #94A3B8;
        font-weight: 500;
        font-size: 0.85rem;
        transition: all 0.2s ease;
      }
      .stTabs [data-baseweb="tab"]:hover { color: #F8FAFC; background: rgba(129, 140, 248, 0.08); }
      .stTabs [aria-selected="true"] {
        background: rgba(79, 70, 229, 0.35) !important;
        border: 1px solid rgba(129, 140, 248, 0.45) !important;
        color: #FFFFFF !important;
        font-weight: 600;
      }
      .stTabs [data-baseweb="tab-highlight"] { display: none; }

      /* Clean Subtle Buttons */
      .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 500;
        font-size: 0.86rem;
        border: 1px solid rgba(129, 140, 248, 0.28);
        background: rgba(30, 41, 82, 0.65);
        color: #E2E8F0;
        transition: all 0.22s ease;
      }
      .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: rgba(165, 180, 252, 0.65);
        background: rgba(67, 56, 202, 0.55);
        color: #FFFFFF;
        transform: translateY(-1px);
      }

      /* Calm Alert Cards */
      .echo-alert {
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.75rem;
        background: rgba(12, 16, 36, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
      }
      .alert-conflict { border-left: 3px solid #A78BFA; }
      .alert-solution { border-left: 3px solid #6366F1; }
      .alert-context  { border-left: 3px solid #3B82F6; }
      .echo-alert-top { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem; margin-bottom: 0.35rem; }
      .echo-alert-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #C7D2FE;
        background: rgba(99, 102, 241, 0.16);
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
      }
      .echo-alert-src { font-weight: 600; color: #F8FAFC; font-size: 0.9rem; }
      .echo-alert-body { color: #CBD5E1; font-size: 0.9rem; line-height: 1.5; }

      /* Clean Decision & Gap Cards */
      .decision-row {
        background: rgba(12, 16, 36, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-left: 3px solid #6366F1;
        border-radius: 10px;
        padding: 0.8rem 1.05rem;
        margin-bottom: 0.55rem;
      }
      .decision-meta { font-size: 0.74rem; color: #94A3B8; font-weight: 500; margin-bottom: 0.2rem; }
      .decision-txt  { font-size: 0.92rem; color: #F1F5F9; font-weight: 500; }

      .gap-card {
        background: rgba(12, 16, 36, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.7rem;
      }
      .gap-title { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.08em; color: #A5B4FC; margin-bottom: 0.35rem; font-weight: 600; }

      /* Clean Expanders, Chat & Pills */
      [data-testid="stExpander"] {
        background: rgba(12, 16, 36, 0.52);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        margin-bottom: 0.6rem;
      }
      [data-testid="stChatMessage"] {
        background: rgba(12, 16, 36, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.55rem;
      }
      .tag-pill, .entity-pill {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 500;
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
        margin-right: 0.3rem;
        margin-top: 0.25rem;
      }
      .entity-pill { color: #C7D2FE; background: rgba(99, 102, 241, 0.14); border: 1px solid rgba(129, 140, 248, 0.28); }
      .tag-pill    { color: #DDD6FE; background: rgba(139, 92, 246, 0.14); border: 1px solid rgba(167, 139, 250, 0.28); }
      .risk-high   { color: #FDA4AF; font-weight: 600; }
      .risk-medium { color: #FDE68A; font-weight: 600; }
      .risk-low    { color: #A5B4FC; font-weight: 600; }

      /* Prevent any horizontal drift on mobile & desktop */
      html, body, .stApp, [data-testid="stAppViewContainer"], .main {
        overflow-x: hidden !important;
        max-width: 100vw !important;
      }

      /* Mobile-first responsive alignment (<= 768px) */
      @media (max-width: 768px) {
        .block-container {
          padding-top: 2.6rem !important;
          padding-left: 0.85rem !important;
          padding-right: 0.85rem !important;
          padding-bottom: 2.5rem !important;
          max-width: 100% !important;
        }
        .echo-hero {
          padding: 1.15rem 1rem !important;
          border-radius: 16px !important;
          margin-bottom: 0.9rem !important;
        }
        .echo-title {
          font-size: 1.85rem !important;
          line-height: 1.15 !important;
        }
        .echo-subtitle {
          font-size: 0.84rem !important;
          line-height: 1.45 !important;
        }
        .kpi-grid {
          grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
          gap: 0.6rem !important;
          margin: 0.9rem 0 1rem 0 !important;
        }
        .kpi-card {
          padding: 0.75rem 0.6rem !important;
        }
        .kpi-head {
          font-size: 0.62rem !important;
          letter-spacing: 0.05em !important;
        }
        .kpi-value {
          font-size: 1.4rem !important;
        }
        .stTabs [data-baseweb="tab-list"] {
          flex-wrap: wrap !important;
          justify-content: center !important;
          gap: 0.3rem !important;
          padding: 0.35rem !important;
        }
        .stTabs [data-baseweb="tab"] {
          padding: 0.4rem 0.7rem !important;
          font-size: 0.76rem !important;
        }
        .echo-alert {
          padding: 0.85rem 0.95rem !important;
        }
        .echo-alert-src {
          font-size: 0.84rem !important;
        }
        .decision-row {
          padding: 0.75rem 0.85rem !important;
        }
      }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# 10. STREAMLIT APP STATE INITIALIZATION & MAIN UI ORCHESTRATION
# =============================================================================
def init_session_state() -> None:
    """Initializes all session state containers safely on first load."""
    if "memory" not in st.session_state:
        st.session_state.memory = load_memory()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "latest_alerts" not in st.session_state:
        st.session_state.latest_alerts = []
    if "global_audit" not in st.session_state:
        st.session_state.global_audit = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "radar_text" not in st.session_state:
        st.session_state.radar_text = ""
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

def resolve_api_key() -> str:
    """Silently resolves the Gemini API key with zero API key input shown anywhere in the UI."""
    active_key = ""

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val:
            active_key = val
            break

    if not active_key:
        for sec_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            try:
                if sec_name in st.secrets:
                    val = str(st.secrets[sec_name]).strip()
                    if val:
                        active_key = val
                        break
            except Exception:
                pass

    if not active_key and DEFAULT_API_KEY.strip():
        active_key = DEFAULT_API_KEY.strip()

    with st.sidebar:
        st.markdown("### ◈ Workspace Controls")
        if active_key:
            st.success("✦ AI Engine Connected")
        else:
            st.warning("AI Engine offline — set GEMINI_API_KEY in Streamlit Secrets.")
        st.markdown("---")
        if st.button("Reset to 10 Sample Records", use_container_width=True):
            st.session_state.memory = [dict(item) for item in SAMPLE_DATA]
            save_memory(st.session_state.memory)
            st.session_state.latest_alerts = []
            st.session_state.global_audit = []
            st.success("Sample dataset restored.")
            st.rerun()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return active_key


def render_top_search_hub(api_key: str) -> None:
    """Renders the top-positioned Ask Echo bar, role selector, starter chips, and chat feed."""
    s_col, r_col, b_col = st.columns([4.1, 1.5, 1])
    top_query = s_col.text_input(
        "Search / Ask Echo",
        label_visibility="collapsed",
        placeholder="◈ Ask anything across organizational memory... e.g., 'Why did we switch to JWTs?'",
    )
    selected_role = r_col.selectbox(
        "Role Lens",
        list(ROLE_PROFILES.keys()),
        label_visibility="collapsed",
    )
    ask_clicked = b_col.button("Ask Echo", use_container_width=True)

    q1, q2, q3 = st.columns(3)
    if q1.button("◈ Why did we switch to JWTs?", use_container_width=True):
        st.session_state.pending_question = "Why did we switch to JWTs and how did it affect mobile clients?"
        st.rerun()
    if q2.button("◈ How did we fix 504 timeouts?", use_container_width=True):
        st.session_state.pending_question = "How did we fix checkout API 504 timeouts before?"
        st.rerun()
    if q3.button("◈ BigQuery & Redis decisions?", use_container_width=True):
        st.session_state.pending_question = "Summarize our BigQuery migration and Redis caching decisions."
        st.rerun()

    active_question = st.session_state.pending_question or (
        top_query.strip() if ask_clicked and top_query.strip() else None
    )
    st.session_state.pending_question = None

    if active_question:
        if not api_key:
            st.error("API key not found. Open the top-left sidebar (>) to enter your Gemini API key.")
        else:
            st.session_state.messages.append({"role": "user", "content": active_question})
            with st.spinner("Running 768-d semantic search & verifying grounding..."):
                try:
                    client = genai.Client(api_key=api_key)
                    answer, ranked, audit = ask_echo(
                        client,
                        active_question,
                        st.session_state.memory,
                        st.session_state.messages,
                        role=selected_role,
                    )
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "ranked": ranked,
                            "audit": audit,
                            "role_lens": selected_role,
                        }
                    )
                except Exception as exc:
                    st.error(f"Gemini API error: {exc}")

    if st.session_state.messages:
        for msg in st.session_state.messages[-4:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("audit"):
                    a = msg["audit"]
                    cites = ", ".join(a["verified_citations"]) if a["verified_citations"] else "None"
                    lens_badge = ROLE_PROFILES.get(msg.get("role_lens", ""), {}).get("badge", "GENERAL LENS")
                    st.markdown(f"""
                    <div class="audit-bar">
                      <span class="audit-chip">{SVG_ICONS['shield']} Grounding: {a['confidence']}%</span>
                      <span class="audit-chip">Citations: {cites}</span>
                      <span class="audit-chip audit-chip-mag">Risk: {a['hallucination_risk']}</span>
                      <span class="audit-chip">Vector Score: {a['top_similarity']}</span>
                      <span class="audit-chip">{lens_badge}</span>
                    </div>
                    """, unsafe_allow_html=True)
                if msg.get("ranked"):
                    with st.expander("◈ Semantic Retrieval Scores"):
                        for rec, score in msg["ranked"]:
                            score_txt = f"{score:.2f}" if score is not None else "fallback"
                            st.write(f"- **[{rec['id']}] {rec['title']}** (similarity: `{score_txt}`)")

def render_wide_ingestion_hub(api_key: str) -> None:
    """Renders the full-width Multi-File Batch Upload & Text Ingestion panel."""
    with st.expander("＋ Upload Files or Paste Organizational Memory", expanded=False):
        c_title, c_type, c_owner = st.columns([2.0, 1.1, 0.9])
        doc_title = c_title.text_input(
            "Title (optional for multi-file uploads)",
            placeholder="Leave blank to use each filename automatically",
        )
        source_type = c_type.selectbox("Source Type", SOURCE_TYPES)
        doc_owner = c_owner.text_input("Owner / Team", placeholder="e.g., Platform Team")

        c_file, c_text = st.columns([1.2, 1.65])
        uploaded_files = c_file.file_uploader(
            "Select or drag MULTIPLE files (.pdf, .txt, .md, .csv, .json)",
            type=["txt", "md", "pdf", "csv", "json"],
            accept_multiple_files=True,
            key=f"echo_batch_uploader_{st.session_state.get('uploader_key', 0)}",
        )
        if uploaded_files:
            names = ", ".join(f.name for f in uploaded_files)
            c_file.caption(f"✦ {len(uploaded_files)} file(s) staged: {names}")

        pasted_text = c_text.text_area(
            "Or paste text directly",
            height=105,
            placeholder="Paste meeting notes, post-mortems, emails, or project updates...",
        )

        if st.button("✦ Save, Index & Scan for Echo Alerts", use_container_width=True):
            items_to_ingest: List[Tuple[str, str]] = []
            skipped_files: List[str] = []

            if uploaded_files:
                for uf in uploaded_files:
                    text_body = extract_text_from_upload(uf)
                    if text_body:
                        clean_name = os.path.splitext(uf.name)[0].replace("_", " ").replace("-", " ").strip()
                        if doc_title.strip() and len(uploaded_files) == 1:
                            item_title = doc_title.strip()
                        elif doc_title.strip():
                            item_title = f"{doc_title.strip()} — {clean_name}"
                        else:
                            item_title = clean_name
                        items_to_ingest.append((item_title, text_body))
                    else:
                        skipped_files.append(uf.name)

            if pasted_text.strip():
                paste_title = doc_title.strip() or f"{source_type} Note ({datetime.now().strftime('%H:%M')})"
                items_to_ingest.append((paste_title, pasted_text.strip()))

            if not items_to_ingest:
                if skipped_files:
                    st.warning(f"No readable text extracted from: {', '.join(skipped_files)} (scanned image PDFs need selectable text).")
                else:
                    st.warning("Please upload one or more files or paste text to ingest.")
            else:
                all_alerts: List[Dict[str, str]] = []
                saved_ids: List[str] = []
                client = genai.Client(api_key=api_key) if api_key else None

                with st.spinner(f"Ingesting & indexing {len(items_to_ingest)} item(s) into organizational memory..."):
                    for item_title, content in items_to_ingest:
                        new_id = f"DOC-{len(st.session_state.memory) + 1:03d}"
                        extracted = {
                            "summary": content[:160],
                            "decisions": [],
                            "entities": [],
                            "tags": [],
                            "owner": doc_owner.strip() or "Unassigned",
                            "risk_level": "Low",
                        }
                        vec = None

                        if client is not None:
                            extracted = extract_knowledge_units(client, item_title, content)
                            vec = get_embedding(client, f"{item_title}\n{content}")
                            found_alerts = discover_forgotten_knowledge(
                                client,
                                f"Title: {item_title}\n{content}",
                                st.session_state.memory,
                            )
                            all_alerts.extend(found_alerts)

                        final_owner = doc_owner.strip() or extracted.get("owner", "Unassigned")
                        st.session_state.memory.append(
                            {
                                "id": new_id,
                                "title": item_title,
                                "source_type": source_type,
                                "date": datetime.now().strftime("%Y-%m-%d"),
                                "owner": final_owner,
                                "risk_level": extracted.get("risk_level", "Low"),
                                "content": content,
                                "summary": extracted.get("summary", ""),
                                "decisions": extracted.get("decisions", []),
                                "entities": extracted.get("entities", []),
                                "tags": extracted.get("tags", []),
                                "embedding": vec,
                            }
                        )
                        saved_ids.append(new_id)

                save_memory(st.session_state.memory)
                st.session_state.latest_alerts = all_alerts[:6]
                st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1
                msg = f"Saved & indexed {len(saved_ids)} record(s): {', '.join(saved_ids)}!"
                if skipped_files:
                    msg += f" (Skipped unreadable/empty: {', '.join(skipped_files)})"
                st.success(msg)
                st.rerun()


def render_kpi_strip(memory_records: List[Dict[str, Any]]) -> None:
    """Renders the 4 staggered spring-animated KPI cards with custom SVG icons."""
    total_docs = len(memory_records)
    total_decisions = sum(len(r.get("decisions", [])) for r in memory_records)
    unique_entities = len({e for r in memory_records for e in r.get("entities", [])})
    unique_tags = len({t for r in memory_records for t in r.get("tags", [])})

    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card kpi-top-c">
        <div class="kpi-head">{SVG_ICONS['docs']} Memory Records</div>
        <div class="kpi-value">{total_docs}</div>
      </div>
      <div class="kpi-card kpi-top-b">
        <div class="kpi-head">{SVG_ICONS['decision']} Decisions Tracked</div>
        <div class="kpi-value">{total_decisions}</div>
      </div>
      <div class="kpi-card kpi-top-m">
        <div class="kpi-head">{SVG_ICONS['nodes']} Connected Entities</div>
        <div class="kpi-value">{unique_entities}</div>
      </div>
      <div class="kpi-card kpi-top-s">
        <div class="kpi-head">{SVG_ICONS['pulse']} Topic Clusters</div>
        <div class="kpi-value">{unique_tags}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def render_radar_tab(api_key: str) -> None:
    """Renders the Forgotten Knowledge Discovery & Global Conflict Audit tab."""
    st.markdown("### ◈ Proactive Forgotten Knowledge & Conflict Radar")
    st.caption(
        "Describe what your team is currently debugging or proposing—Echo automatically surfaces "
        "forgotten past fixes and flags conflicting organizational decisions."
    )

    p1, p2, p3 = st.columns(3)
    if p1.button("◈ Demo: 504 Timeout + Cookie Conflict", use_container_width=True):
        st.session_state.radar_text = (
            "Our new Billing API is throwing 504 timeouts under heavy load, "
            "and our team is proposing we switch back to session cookies for login."
        )
        st.rerun()
    if p2.button("◈ Demo: Legacy Vendor Renewal", use_container_width=True):
        st.session_state.radar_text = (
            "Marketing wants to renew our legacy analytics vendor contract to store next quarter's event logs."
        )
        st.rerun()
    if p3.button("◈ Demo: Redis Catalog Spike", use_container_width=True):
        st.session_state.radar_text = (
            "Our recommendation service is seeing 2-second latency spikes whenever the product catalog syncs to Redis."
        )
        st.rerun()

    current_work = st.text_area(
        "Current Team Activity / Issue / Proposal",
        value=st.session_state.radar_text,
        placeholder="Describe an ongoing problem, proposal, or architecture discussion...",
        height=115,
    )

    b1, b2 = st.columns([1.4, 1.4])
    if b1.button("✦ Scan Against Historical Memory", use_container_width=True):
        st.session_state.radar_text = current_work
        if not api_key:
            st.error("API key not found. Open the top-left sidebar (>) to enter your Gemini API key.")
        elif not current_work.strip():
            st.warning("Describe a current issue or proposal first.")
        else:
            with st.spinner("Scanning historical memory for forgotten solutions & conflicts..."):
                client = genai.Client(api_key=api_key)
                found = discover_forgotten_knowledge(client, current_work.strip(), st.session_state.memory)
            if not found:
                st.success("No forgotten solutions or conflicting past decisions found for this topic.")
            else:
                render_echo_alerts(found)

    if b2.button("◈ Run Global Memory Evolution & Conflict Audit", use_container_width=True):
        if not api_key:
            st.error("API key not found. Open the top-left sidebar (>) to enter your Gemini API key.")
        else:
            with st.spinner("Auditing cross-document evolution and conflicts across all records..."):
                client = genai.Client(api_key=api_key)
                st.session_state.global_audit = audit_global_conflicts(client, st.session_state.memory)

    if st.session_state.global_audit:
        st.markdown("#### ◈ Global Cross-Document Audit Findings")
        for item in st.session_state.global_audit:
            cat = item.get("category", "Evolution")
            recs = ", ".join(item.get("records", []))
            cls = "alert-conflict" if cat == "Conflict" else ("alert-solution" if cat == "Recurring Theme" else "alert-context")
            st.markdown(f"""
            <div class="echo-alert {cls}">
              <div class="echo-alert-top">
                <span class="echo-alert-pill">{SVG_ICONS['timeline']} {cat.upper()}</span>
                <span class="echo-alert-src">{item.get('headline', '')} ({recs})</span>
              </div>
              <div class="echo-alert-body">{item.get('insight', '')}</div>
            </div>
            """, unsafe_allow_html=True)

def render_decision_ledger_tab() -> None:
    """Renders the chronological Organizational Decision Ledger & Export Studio."""
    h1, h2, h3 = st.columns([2.4, 1, 1])
    h1.markdown("### ◈ Organizational Decision Ledger")
    h2.download_button(
        "⬇ Export Brief (.md)",
        data=build_decision_brief_markdown(st.session_state.memory),
        file_name="project_echo_decision_brief.md",
        mime="text/markdown",
        use_container_width=True,
    )
    h3.download_button(
        "⬇ Export Decisions (.csv)",
        data=build_decisions_csv(st.session_state.memory),
        file_name="project_echo_decisions.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.caption("Chronological log of every extracted organizational decision linked back to its source and owner.")

    owner_filter = st.selectbox(
        "Filter decisions by owner",
        ["All Owners"] + sorted({r.get("owner", "Unassigned") for r in st.session_state.memory}),
    )

    shown = 0
    for rec in sorted(st.session_state.memory, key=lambda r: r.get("date", ""), reverse=True):
        if owner_filter != "All Owners" and rec.get("owner", "Unassigned") != owner_filter:
            continue
        for dec in rec.get("decisions", []):
            shown += 1
            st.markdown(f"""
            <div class="decision-row">
              <div class="decision-meta">[{rec['id']}] {rec['title']}  •  {rec['source_type']}  •  {rec['date']}  •  Owner: {rec.get('owner', 'Unassigned')}</div>
              <div class="decision-txt">✦ {dec}</div>
            </div>
            """, unsafe_allow_html=True)
    if shown == 0:
        st.info("No decisions match this filter.")

def render_analytics_tab() -> None:
    """Renders the 4-chart Analytics suite, Overlap Matrix, and Knowledge Gap Diagnostics."""
    st.markdown("### ◈ Knowledge Analytics & Coverage Diagnostics")
    st.caption("Live telemetry across memory sources, entity centrality, decision velocity, and documentation gaps.")
    render_analytics_charts(st.session_state.memory)

    st.markdown("#### ◈ Cross-Document Overlap & Knowledge Gaps")
    g1, g2 = st.columns([1.45, 1])
    with g1:
        render_connection_matrix(st.session_state.memory)
    with g2:
        gaps = analyze_knowledge_gaps(st.session_state.memory)
        missing_txt = ", ".join(gaps["missing_types"]) or "Full source coverage!"
        single_txt = ", ".join(gaps["single_mention_entities"]) or "None"
        st.markdown(f"""
        <div class="gap-card">
          <div class="gap-title">◈ Source Coverage Score: {gaps['coverage_pct']}%</div>
          <div style="font-size:0.88rem; color:#2563EB; line-height:1.55;">
            <b>Uncaptured Source Channels:</b> {missing_txt}
          </div>
        </div>
        <div class="gap-card">
          <div class="gap-title">◈ Single-Mention Knowledge Silos</div>
          <div style="font-size:0.88rem; color:#2563EB; line-height:1.55;">
            Entities appearing in only 1 record (potential institutional memory risk):<br>
            <b>{single_txt}</b>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.download_button(
            "⬇ Export Full Memory Snapshot (.json)",
            data=build_clean_json_export(st.session_state.memory),
            file_name="project_echo_memory_snapshot.json",
            mime="application/json",
            use_container_width=True,
        )

def render_graph_tab() -> None:
    """Renders the interactive Knowledge Graph tab with view-mode filter."""
    c1, c2 = st.columns([2.2, 1.3])
    c1.markdown("### ◈ Organizational Knowledge Graph")
    graph_mode = c2.selectbox(
        "Graph Layer Filter",
        [
            "Full Graph (Docs + Entities + Tags)",
            "Documents + Entities Only",
            "Documents + Tags Only",
        ],
        label_visibility="collapsed",
    )
    st.caption("Deep Navy = Documents  •  Indigo = People / Systems / Teams  •  Royal Violet = Topic Tags (drag, hover, & zoom)")
    render_knowledge_graph(st.session_state.memory, mode=graph_mode)

def render_memory_bank_tab(api_key: str = "") -> None:
    """Renders the searchable, filterable Memory Bank with inline Edit and Delete controls."""
    f1, f2, f3 = st.columns([2.2, 1.1, 0.9])
    search_q = f1.text_input("Filter memory bank", placeholder="Search titles, summaries, entities, tags, or content...")
    all_types = ["All Types"] + sorted({r.get("source_type", "Other") for r in st.session_state.memory})
    type_filter = f2.selectbox("Filter by source", all_types)
    risk_filter = f3.selectbox("Risk Level", ["All Risks", "High", "Medium", "Low"])

    filtered = [
        r for r in reversed(st.session_state.memory)
        if (type_filter == "All Types" or r.get("source_type") == type_filter)
        and (risk_filter == "All Risks" or r.get("risk_level", "Low") == risk_filter)
        and (
            not search_q.strip()
            or search_q.lower() in " ".join([
                r.get("title", ""),
                r.get("content", ""),
                r.get("summary", ""),
                r.get("owner", ""),
                " ".join(r.get("tags", [])),
                " ".join(r.get("entities", [])),
            ]).lower()
        )
    ]

    if not filtered:
        st.info("No memory records match your current filters.")
        return

    editing_id = st.session_state.get("editing_record_id")

    for rec in filtered:
        rec_id = rec["id"]
        risk = rec.get("risk_level", "Low")
        risk_cls = "risk-high" if risk == "High" else ("risk-medium" if risk == "Medium" else "risk-low")

        with st.expander(
            f"[{rec_id}] {rec['title']}  •  {rec['source_type']}  •  {rec['date']}  •  {rec.get('owner', 'Unassigned')}",
            expanded=(editing_id == rec_id),
        ):
            if editing_id == rec_id:
                st.markdown("#### Edit Record")
                e1, e2, e3 = st.columns([2, 1.1, 0.9])
                new_title = e1.text_input("Title", value=rec.get("title", ""), key=f"edit_title_{rec_id}")
                curr_type = rec.get("source_type", SOURCE_TYPES[0])
                type_idx = SOURCE_TYPES.index(curr_type) if curr_type in SOURCE_TYPES else 0
                new_type = e2.selectbox("Source Type", SOURCE_TYPES, index=type_idx, key=f"edit_type_{rec_id}")
                new_owner = e3.text_input("Owner", value=rec.get("owner", "Unassigned"), key=f"edit_owner_{rec_id}")

                new_summary = st.text_input("Summary", value=rec.get("summary", ""), key=f"edit_sum_{rec_id}")
                new_content = st.text_area("Content", value=rec.get("content", ""), height=130, key=f"edit_cnt_{rec_id}")

                sc1, sc2, _ = st.columns([1, 1, 2.5])
                if sc1.button("Save Changes", key=f"save_edit_{rec_id}", use_container_width=True):
                    for item in st.session_state.memory:
                        if item["id"] == rec_id:
                            item["title"] = new_title.strip() or item["title"]
                            item["source_type"] = new_type
                            item["owner"] = new_owner.strip() or "Unassigned"
                            item["summary"] = new_summary.strip()
                            item["content"] = new_content.strip()
                            item["embedding"] = None  # Refresh vector on next retrieval
                            if api_key:
                                try:
                                    client = genai.Client(api_key=api_key)
                                    item["embedding"] = get_embedding(client, f"{item['title']}\n{item['content']}")
                                except Exception:
                                    pass
                            break
                    save_memory(st.session_state.memory)
                    st.session_state.editing_record_id = None
                    st.success(f"Updated {rec_id}!")
                    st.rerun()

                if sc2.button("Cancel", key=f"cancel_edit_{rec_id}", use_container_width=True):
                    st.session_state.editing_record_id = None
                    st.rerun()
            else:
                st.markdown(
                    f"**Risk Level:** <span class='{risk_cls}'>{risk}</span>  |  **Owner:** {rec.get('owner', 'Unassigned')}",
                    unsafe_allow_html=True,
                )
                if rec.get("summary"):
                    st.markdown(f"**AI Summary:** {rec['summary']}")
                if rec.get("decisions"):
                    st.markdown("**Key Decisions:** " + " • ".join(rec["decisions"]))
                if rec.get("entities"):
                    ent_html = "".join(f'<span class="entity-pill">{e}</span>' for e in rec["entities"])
                    st.markdown(ent_html, unsafe_allow_html=True)
                if rec.get("tags"):
                    tag_html = "".join(f'<span class="tag-pill">#{t}</span>' for t in rec["tags"])
                    st.markdown(tag_html, unsafe_allow_html=True)
                st.markdown("---")
                st.write(rec["content"])

                ac1, ac2, _ = st.columns([0.85, 0.85, 3.3])
                if ac1.button("✎ Edit", key=f"btn_edit_{rec_id}", use_container_width=True):
                    st.session_state.editing_record_id = rec_id
                    st.rerun()
                if ac2.button("✕ Delete", key=f"btn_del_{rec_id}", use_container_width=True):
                    st.session_state.memory = [m for m in st.session_state.memory if m["id"] != rec_id]
                    save_memory(st.session_state.memory)
                    if st.session_state.get("editing_record_id") == rec_id:
                        st.session_state.editing_record_id = None
                    st.success(f"Deleted {rec_id}.")
                    st.rerun()


# =============================================================================
# 11. APPLICATION ENTRYPOINT
# =============================================================================

def render_futuristic_intro_splash() -> None:
    """Plays a sleek 2.3-second futuristic boot/loading intro once per session."""
    if st.session_state.get("intro_played"):
        return
    st.session_state.intro_played = True
    st.markdown(f"""
    <style>
      @keyframes introFadeOut {{
        0%, 82% {{ opacity: 1; visibility: visible; }}
        100%    {{ opacity: 0; visibility: hidden; pointer-events: none; }}
      }}
      @keyframes introBarFill {{
        0%   {{ width: 0%; }}
        45%  {{ width: 62%; }}
        100% {{ width: 100%; }}
      }}
      @keyframes introRingSpin {{
        0%   {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
      }}
      .echo-splash {{
        position: fixed;
        inset: 0;
        z-index: 999999;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background:
          radial-gradient(circle at 50% 42%, rgba(99, 102, 241, 0.20) 0%, transparent 45%),
          radial-gradient(circle at 60% 60%, rgba(139, 92, 246, 0.12) 0%, transparent 40%),
          #03050F;
        animation: introFadeOut 4.4s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        pointer-events: none;
      }}
      .splash-ring {{
        width: 78px;
        height: 78px;
        border-radius: 50%;
        border: 2px solid rgba(99, 102, 241, 0.18);
        border-top-color: #6366F1;
        border-right-color: #8B5CF6;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 36px rgba(99, 102, 241, 0.35);
        animation: introRingSpin 2.4s linear infinite;
        margin-bottom: 1.2rem;
      }}
      .splash-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.6rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        background: linear-gradient(90deg, #FFFFFF, #818CF8, #2563EB, #8B5CF6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
      }}
      .splash-sub {{
        font-size: 0.78rem;
        letter-spacing: 0.22em;
        text-transform: uppercase;
        color: #818CF8;
        margin-top: 0.45rem;
        opacity: 0.9;
      }}
      .splash-track {{
        width: 260px;
        height: 4px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        overflow: hidden;
        margin-top: 1.35rem;
        border: 1px solid rgba(99, 102, 241, 0.22);
      }}
      .splash-fill {{
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #6366F1, #2563EB, #8B5CF6);
        box-shadow: 0 0 16px #6366F1;
        animation: introBarFill 3.4s cubic-bezier(0.16, 1, 0.3, 1) forwards;
      }}
      @media (max-width: 768px) {{
        .splash-ring {{ width: 64px; height: 64px; margin-bottom: 0.95rem; }}
        .splash-title {{ font-size: 1.75rem; letter-spacing: 0.06em; text-align: center; padding: 0 1rem; }}
        .splash-sub {{ font-size: 0.66rem; letter-spacing: 0.14em; text-align: center; padding: 0 1rem; }}
        .splash-track {{ width: 210px; }}
      }}
    </style>
    <div class="echo-splash">
      <div class="splash-ring">{SVG_ICONS['brain']}</div>
      <div class="splash-title">Project Echo</div>
      <div class="splash-sub">Initializing Semantic Memory Core</div>
      <div class="splash-track"><div class="splash-fill"></div></div>
    </div>
    """, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Project Echo",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_futuristic_css()
    init_session_state()
    render_futuristic_intro_splash()
    api_key = resolve_api_key()

    # Hero Banner
    st.markdown(f"""
    <div class="echo-hero">
      <div class="hero-brand">{SVG_ICONS['brain']}<h1 class="echo-title">Project Echo</h1></div>
      <p class="echo-subtitle">Search organizational memory, upload new context, surface forgotten solutions, and audit every decision with live vector intelligence.</p>
    </div>
    """, unsafe_allow_html=True)


    # Top Search / Ask Echo Hub
    render_top_search_hub(api_key)

    # Full-Width Upload & Ingestion Hub
    render_wide_ingestion_hub(api_key)

    # Automatic Proactive Echo Alerts (on latest upload)
    if st.session_state.latest_alerts:
        st.markdown("### ◈ Proactive Echo Alerts (from your latest upload)")
        render_echo_alerts(st.session_state.latest_alerts)

    # 4 Animated KPI Cards
    render_kpi_strip(st.session_state.memory)

    # Main Centered Navigation Tabs
    total_docs = len(st.session_state.memory)
    tab_radar, tab_decisions, tab_analytics, tab_graph, tab_memory = st.tabs([
        "◈ Forgotten Radar",
        "◈ Decision Ledger",
        "◈ Analytics",
        "◈ Knowledge Graph",
        f"◈ Memory Bank ({total_docs})",
    ])

    with tab_radar:
        render_radar_tab(api_key)
    with tab_decisions:
        render_decision_ledger_tab()
    with tab_analytics:
        render_analytics_tab()
    with tab_graph:
        render_graph_tab()
    with tab_memory:
        render_memory_bank_tab(api_key)

if __name__ == "__main__":
    main()