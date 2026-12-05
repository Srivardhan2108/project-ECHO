import json
import math
import os
import re
from collections import Counter
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pypdf import PdfReader

MEMORY_FILE = "memory_store.json"
MODEL_NAME = "gemini-3.5-flash-lite"

# --- Custom Futuristic Inline SVG Icons ---
SVG_BRAIN = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#00E5FF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a4 4 0 0 0-4 4v1a3 3 0 0 0-3 3v1a3 3 0 0 0 1 5.83V18a3 3 0 0 0 3 3h6a3 3 0 0 0 3-3v-1.17A3 3 0 0 0 19 11v-1a3 3 0 0 0-3-3V6a4 4 0 0 0-4-4Z"/><path d="M12 2v19"/><path d="M8 10h8"/><path d="M9 14h6"/></svg>"""
SVG_DOCS = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#00E5FF" stroke-width="1.9"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>"""
SVG_DECISION = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#3B82F6" stroke-width="1.9"><circle cx="12" cy="12" r="9"/><path d="m9 12 2 2 4-4"/></svg>"""
SVG_NODES = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#E879F9" stroke-width="1.9"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>"""
SVG_PULSE = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="1.9"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>"""
SVG_RADAR = """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 12m-9 0a9 9 0 1 0 18 0a9 9 0 1 0 -18 0"/><path d="M12 12m-4 0a4 4 0 1 0 8 0a4 4 0 1 0 -8 0"/><path d="M12 12l6.5 -6.5"/></svg>"""

SAMPLE_DATA = [
    {
        "id": "DOC-001",
        "title": "Payments Service Post-Mortem (6 Months Ago)",
        "source_type": "Incident Report",
        "date": "2026-06-12",
        "content": (
            "The checkout API suffered 504 timeouts during flash sales. "
            "Root cause: PostgreSQL connection pool was capped at 20 connections. "
            "Resolution: Team Alpha enabled PgBouncer in transaction pooling mode "
            "and increased pool size to 100. Latency dropped by 78%."
        ),
        "summary": "Checkout API 504 timeouts were fixed by enabling PgBouncer and raising PostgreSQL pool size to 100.",
        "decisions": ["Enable PgBouncer in transaction pooling mode", "Increase DB pool size to 100"],
        "entities": ["Payments Service", "PostgreSQL", "PgBouncer", "Team Alpha"],
        "tags": ["timeout", "database", "504", "scaling"],
    },
    {
        "id": "DOC-002",
        "title": "Architecture Sync - Auth Migration Decision",
        "source_type": "Architecture Decision (ADR)",
        "date": "2026-09-03",
        "content": (
            "Decision: Move all internal microservices from session cookies to short-lived JWTs "
            "(15-minute expiry) with rotating refresh tokens. "
            "Reasoning: Mobile clients had session drop issues behind the regional load balancer. "
            "Owner: Priya (Platform Team)."
        ),
        "summary": "All microservices migrated from session cookies to 15-min JWTs with rotating refresh tokens.",
        "decisions": ["Adopt short-lived JWTs (15m) + rotating refresh tokens", "Deprecate session cookies"],
        "entities": ["Platform Team", "Priya", "Auth", "JWT"],
        "tags": ["authentication", "jwt", "architecture", "mobile"],
    },
    {
        "id": "DOC-003",
        "title": "Q4 Vendor Selection Update",
        "source_type": "Email",
        "date": "2026-11-18",
        "content": (
            "We paused the legacy analytics vendor contract due to high egress fees "
            "and approved migrating event logs to BigQuery starting January."
        ),
        "summary": "Paused legacy analytics vendor due to egress fees; approved BigQuery migration for January.",
        "decisions": ["Pause legacy analytics vendor", "Migrate event logs to BigQuery"],
        "entities": ["BigQuery", "Analytics Vendor"],
        "tags": ["vendor", "cost", "analytics", "migration"],
    },
    {
        "id": "DOC-004",
        "title": "Redis Cache Eviction & Catalog Latency Fix",
        "source_type": "Technical Spec / RFC",
        "date": "2026-10-08",
        "content": (
            "Search latency spiked during nightly catalog syncs because Redis hit maxmemory. "
            "Team Alpha switched eviction policy to allkeys-lru and enforced a 2-hour TTL on catalog keys."
        ),
        "summary": "Fixed Redis memory spikes during catalog syncs using allkeys-lru and a 2-hour TTL.",
        "decisions": ["Set Redis eviction policy to allkeys-lru", "Apply 2-hour TTL on catalog keys"],
        "entities": ["Redis", "Team Alpha", "Search Service"],
        "tags": ["redis", "latency", "caching", "scaling"],
    },
    {
        "id": "DOC-005",
        "title": "Data Platform Sync - Telemetry Pipeline",
        "source_type": "Meeting Transcript",
        "date": "2026-11-26",
        "content": (
            "Decision: All checkout and billing telemetry will stream directly into BigQuery by Jan 15. "
            "Owner: Rohan (Data Team). Confirmed we must not route new pipelines through the legacy analytics vendor."
        ),
        "summary": "Checkout and billing telemetry will stream directly into BigQuery by Jan 15 under Rohan.",
        "decisions": ["Stream checkout & billing telemetry directly to BigQuery by Jan 15"],
        "entities": ["BigQuery", "Rohan", "Data Team", "Payments Service"],
        "tags": ["analytics", "bigquery", "telemetry", "migration"],
    },
    {
        "id": "DOC-006",
        "title": "Security Audit - API Rate Limiting Policy",
        "source_type": "Policy / SOP",
        "date": "2026-12-01",
        "content": (
            "All public-facing APIs must enforce token-bucket rate limiting (300 req/min per client) "
            "at the API gateway and validate JWT signatures at the edge. Reviewed by Platform Team."
        ),
        "summary": "Mandated 300 req/min edge rate limiting and edge JWT validation across all public APIs.",
        "decisions": ["Enforce 300 req/min token-bucket rate limits at gateway", "Validate JWTs at the edge"],
        "entities": ["Platform Team", "JWT", "API Gateway"],
        "tags": ["security", "jwt", "rate-limiting", "policy"],
    },
]

ROLE_INSTRUCTIONS = {
    "All Roles (General)": "Provide a balanced, clear organizational summary.",
    "Engineering & Architecture": "Emphasize technical root causes, system architecture, configurations, and engineering trade-offs.",
    "Product & Leadership": "Emphasize strategic decisions, business impact, owners, timelines, and cost implications.",
    "Data & Analytics": "Emphasize data pipelines, storage choices, telemetry, and metrics.",
    "Security & Operations": "Emphasize compliance, authentication policies, reliability, and incident mitigation.",
}


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        save_memory(SAMPLE_DATA)
        return SAMPLE_DATA.copy()
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_memory(records):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def extract_text_from_upload(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def get_embedding(client, text):
    """Generates a 768-d semantic vector using Gemini Embeddings."""
    try:
        resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=text[:4000],
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        return resp.embeddings[0].values
    except Exception:
        return None


def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return dot / (norm1 * norm2) if norm1 and norm2 else 0.0


def semantic_retrieve(client, query, memory_records, top_k=5):
    query_vec = get_embedding(client, query)
    if not query_vec:
        return [(r, None) for r in memory_records]

    scored = []
    updated = False
    for rec in memory_records:
        if not rec.get("embedding"):
            vec = get_embedding(client, f"{rec['title']}\n{rec['content']}")
            if vec:
                rec["embedding"] = vec
                updated = True
        score = cosine_similarity(query_vec, rec["embedding"]) if rec.get("embedding") else 0.0
        scored.append((rec, score))

    if updated:
        save_memory(memory_records)

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def format_memory_context(memory_records):
    blocks = []
    for r in memory_records:
        decisions = ", ".join(r.get("decisions", [])) or "None"
        blocks.append(
            f"[{r['id']}] Title: {r['title']} | Type: {r['source_type']} | Date: {r['date']}\n"
            f"Decisions: {decisions}\nContent: {r['content']}"
        )
    return "\n\n".join(blocks)


def clean_json_text(raw):
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return raw


def evaluate_grounding(answer_text, memory_records, ranked):
    """Automated AI Output Evaluation (Section 5.1): verifies citations against real memory IDs."""
    valid_ids = {r["id"] for r in memory_records}
    cited = sorted(set(re.findall(r"DOC-\d{3}", answer_text or "")))
    verified = [cid for cid in cited if cid in valid_ids]
    top_score = ranked[0][1] if ranked and ranked[0][1] is not None else None

    if verified:
        confidence = min(98, int(72 + (top_score or 0.6) * 26))
        risk = "LOW"
    elif "not documented" in (answer_text or "").lower():
        confidence = 92
        risk = "LOW (SAFE ABSTENTION)"
    else:
        confidence = 48
        risk = "MEDIUM (NO CITATION)"

    return {
        "verified_citations": verified,
        "confidence": confidence,
        "hallucination_risk": risk,
        "top_similarity": f"{top_score:.2f}" if top_score is not None else "N/A",
    }


def extract_knowledge_units(client, title, content):
    prompt = f"""Analyze this organizational record and extract structured knowledge.
Return ONLY valid JSON with these exact keys:
- "summary": 1-2 sentence summary
- "decisions": list of key decisions or resolutions made (empty list if none)
- "entities": list of teams, people, tools, or systems mentioned
- "tags": 3-5 short lowercase topic tags

Title: {title}
Content: {content}
"""
    try:
        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        return json.loads(clean_json_text(resp.text))
    except Exception:
        return {"summary": content[:150], "decisions": [], "entities": [], "tags": []}


def discover_forgotten_knowledge(client, current_activity, memory_records):
    if not memory_records:
        return []
    ranked = semantic_retrieve(client, current_activity, memory_records, top_k=5)
    top_records = [r for r, _ in ranked]
    context = format_memory_context(top_records)
    prompt = f"""You are Project Echo's Forgotten Knowledge Discovery engine.
Compare the CURRENT ACTIVITY / NEW RECORD against HISTORICAL ORGANIZATIONAL MEMORY.

Find up to 3 important connections:
1. "Forgotten Solution": An older record solved a similar problem or has a useful lesson.
2. "Conflict": The current activity contradicts or updates an earlier organizational decision.
3. "Related Context": Historical reasoning or decisions that the team should know right now.

Return ONLY a JSON array of objects. Each object must have:
- "type": one of "Forgotten Solution", "Conflict", "Related Context"
- "source_id": exact record ID (e.g., "DOC-001")
- "source_title": exact title of that record
- "why_it_matters": 1-2 clear sentences explaining the connection or conflict and the takeaway.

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
    except Exception as e:
        st.error(f"Scan error: {e}")
        return []


def ask_echo(client, question, memory_records, chat_history, role="All Roles (General)"):
    ranked = semantic_retrieve(client, question, memory_records, top_k=5)
    top_records = [r for r, _ in ranked]
    knowledge_context = format_memory_context(top_records)
    recent_chat = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:]
    )
    role_guide = ROLE_INSTRUCTIONS.get(role, ROLE_INSTRUCTIONS["All Roles (General)"])
    prompt = f"""You are Project Echo, an AI Organizational Memory System.
User Role Focus: {role} — {role_guide}

Answer the user's question using ONLY the retrieved organizational memory records below.
Rules:
1. Cite specific record IDs and titles (e.g., [DOC-001: Payments Service Post-Mortem]) for every claim.
2. If the answer is not in the records, say clearly that it is not documented in organizational memory—do not invent facts.
3. Explain historical context and reasoning behind decisions when relevant.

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
    audit = evaluate_grounding(response.text, memory_records, ranked)
    return response.text, ranked, audit


def build_decision_brief_markdown(memory_records):
    lines = ["# Project Echo — Organizational Decision Brief", f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}_\n"]
    for rec in memory_records:
        lines.append(f"## [{rec['id']}] {rec['title']} ({rec['source_type']} • {rec['date']})")
        if rec.get("summary"):
            lines.append(f"**Summary:** {rec['summary']}")
        if rec.get("decisions"):
            lines.append("**Decisions:**")
            for d in rec["decisions"]:
                lines.append(f"- {d}")
        if rec.get("entities"):
            lines.append(f"**Entities:** {', '.join(rec['entities'])}")
        lines.append("")
    return "\n".join(lines)


def render_echo_alerts(alerts):
    for alert in alerts:
        kind = alert.get("type", "Related Context")
        src_id = alert.get("source_id", "")
        src_title = alert.get("source_title", "")
        why = alert.get("why_it_matters", "")
        if kind == "Conflict":
            cls, label = "alert-conflict", "CONFLICT DETECTED"
        elif kind == "Forgotten Solution":
            cls, label = "alert-solution", "FORGOTTEN SOLUTION"
        else:
            cls, label = "alert-context", "RELATED CONTEXT"

        st.markdown(f"""
        <div class="echo-alert {cls}">
          <div class="echo-alert-top">
            <span class="echo-alert-pill">{SVG_RADAR} {label}</span>
            <span class="echo-alert-src">[{src_id}] {src_title}</span>
          </div>
          <div class="echo-alert-body">{why}</div>
        </div>
        """, unsafe_allow_html=True)


def render_analytics_charts(memory_records):
    source_counts = Counter(r.get("source_type", "Other") for r in memory_records)
    entity_counts = Counter(e for r in memory_records for e in r.get("entities", [])).most_common(7)
    date_counts = Counter(r.get("date", "Unknown")[:7] for r in memory_records)
    sorted_months = sorted(date_counts.keys())
    month_docs = [date_counts[m] for m in sorted_months]
    month_decisions = [
        sum(len(r.get("decisions", [])) for r in memory_records if r.get("date", "")[:7] == m)
        for m in sorted_months
    ]

    src_labels = list(source_counts.keys())
    src_vals = list(source_counts.values())
    ent_labels = [e[0] for e in entity_counts] or ["No entities yet"]
    ent_vals = [e[1] for e in entity_counts] or [0]

    html = f"""
    <html>
      <head>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style>
          * {{ box-sizing: border-box; font-family: 'Inter', sans-serif; }}
          body {{ margin: 0; background: transparent; color: #F0F9FF; }}
          .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1.35fr;
            gap: 16px;
            margin-bottom: 16px;
          }}
          .card {{
            background: linear-gradient(155deg, rgba(8, 17, 32, 0.92), rgba(3, 7, 15, 0.96));
            border: 1px solid rgba(0, 229, 255, 0.26);
            border-radius: 18px;
            padding: 18px 22px;
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.7), inset 0 1px 0 rgba(103, 232, 249, 0.12);
            transition: border-color 0.45s cubic-bezier(0.16, 1, 0.3, 1), transform 0.45s cubic-bezier(0.16, 1, 0.3, 1);
          }}
          .card:hover {{
            border-color: rgba(0, 229, 255, 0.62);
            transform: translateY(-2px);
          }}
          .card-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #22D3EE;
            margin: 0 0 12px 0;
          }}
          .chart-box {{ position: relative; height: 240px; }}
          .chart-box-wide {{ position: relative; height: 225px; }}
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
        <div class="card">
          <div class="card-title">◈ Memory Growth & Decision Velocity</div>
          <div class="chart-box-wide"><canvas id="timelineChart"></canvas></div>
        </div>

        <script>
          Chart.defaults.color = '#94A3B8';
          Chart.defaults.borderColor = 'rgba(56, 189, 248, 0.10)';
          Chart.defaults.animation = {{ duration: 1150, easing: 'easeOutQuart' }};

          new Chart(document.getElementById('sourceChart'), {{
            type: 'doughnut',
            data: {{
              labels: {json.dumps(src_labels)},
              datasets: [{{
                data: {json.dumps(src_vals)},
                backgroundColor: ['#00E5FF', '#3B82F6', '#E879F9', '#38BDF8', '#818CF8', '#2DD4BF', '#F472B6'],
                borderColor: '#030712',
                borderWidth: 3,
                hoverOffset: 10
              }}]
            }},
            options: {{
              responsive: true,
              maintainAspectRatio: false,
              cutout: '66%',
              plugins: {{
                legend: {{ position: 'bottom', labels: {{ padding: 14, usePointStyle: true }} }}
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
                backgroundColor: 'rgba(0, 229, 255, 0.78)',
                borderColor: '#67E8F9',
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
          const grad1 = ctx.createLinearGradient(0, 0, 0, 220);
          grad1.addColorStop(0, 'rgba(0, 229, 255, 0.45)');
          grad1.addColorStop(1, 'rgba(0, 229, 255, 0.01)');

          const grad2 = ctx.createLinearGradient(0, 0, 0, 220);
          grad2.addColorStop(0, 'rgba(232, 121, 249, 0.38)');
          grad2.addColorStop(1, 'rgba(232, 121, 249, 0.01)');

          new Chart(ctx, {{
            type: 'line',
            data: {{
              labels: {json.dumps(sorted_months)},
              datasets: [
                {{
                  label: 'Records Captured',
                  data: {json.dumps(month_docs)},
                  borderColor: '#00E5FF',
                  backgroundColor: grad1,
                  fill: true,
                  tension: 0.42,
                  pointRadius: 5,
                  pointBackgroundColor: '#A5F3FC'
                }},
                {{
                  label: 'Decisions Extracted',
                  data: {json.dumps(month_decisions)},
                  borderColor: '#E879F9',
                  backgroundColor: grad2,
                  fill: true,
                  tension: 0.42,
                  pointRadius: 5,
                  pointBackgroundColor: '#F5D0FE'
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
        </script>
      </body>
    </html>
    """
    components.html(html, height=595)


def render_knowledge_graph(memory_records):
    nodes = []
    edges = []
    seen_nodes = set()

    for rec in memory_records:
        doc_id = rec["id"]
        if doc_id not in seen_nodes:
            nodes.append({
                "id": doc_id,
                "label": f"{doc_id}\n{rec['title'][:22]}",
                "title": f"{rec['title']} ({rec['source_type']})",
                "color": {"background": "#0284C7", "border": "#38BDF8"},
                "shape": "box",
                "font": {"color": "#ffffff", "face": "Space Grotesk, sans-serif"},
            })
            seen_nodes.add(doc_id)

        for ent in rec.get("entities", []):
            ent_id = f"ent:{ent}"
            if ent_id not in seen_nodes:
                nodes.append({
                    "id": ent_id,
                    "label": ent,
                    "color": {"background": "#00E5FF", "border": "#CFFAFE"},
                    "shape": "ellipse",
                    "font": {"color": "#020408", "face": "Inter, sans-serif", "bold": True},
                })
                seen_nodes.add(ent_id)
            edges.append({"from": doc_id, "to": ent_id, "label": "mentions"})

        for tag in rec.get("tags", []):
            tag_id = f"tag:{tag}"
            if tag_id not in seen_nodes:
                nodes.append({
                    "id": tag_id,
                    "label": f"#{tag}",
                    "color": {"background": "#E879F9", "border": "#FAE8FF"},
                    "shape": "dot",
                    "size": 12,
                    "font": {"color": "#F0F9FF", "face": "Inter, sans-serif"},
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
            height: 520px;
            background:
              radial-gradient(circle at 50% 25%, rgba(0, 229, 255, 0.10) 0%, transparent 55%),
              linear-gradient(180deg, #050B16 0%, #020408 100%);
            border: 1px solid rgba(0, 229, 255, 0.32);
            border-radius: 18px;
            box-shadow: inset 0 0 50px rgba(0, 229, 255, 0.08);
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
              barnesHut: {{ springLength: 140, damping: 0.25 }}
            }},
            interaction: {{ hover: true }},
            edges: {{
              color: {{ color: "rgba(56, 189, 248, 0.36)", highlight: "#00E5FF" }},
              font: {{ size: 10, color: "#94A3B8" }},
              smooth: {{ type: "dynamic" }}
            }}
          }};
          new vis.Network(container, data, options);
        </script>
      </body>
    </html>
    """
    components.html(html, height=540)


# --- Page Setup: Volumetric Futuristic Cyber-HUD Theme ---
st.set_page_config(
    page_title="Project Echo",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
  }

  @keyframes springReveal {
    0%   { opacity: 0; transform: translate3d(0, 18px, 0) scale(0.985); filter: blur(4px); }
    100% { opacity: 1; transform: translate3d(0, 0, 0) scale(1); filter: blur(0); }
  }
  @keyframes holoSweep {
    0%   { transform: translateX(-140%) skewX(-24deg); opacity: 0; }
    25%  { opacity: 0.55; }
    55%  { opacity: 0.25; }
    100% { transform: translateX(260%) skewX(-24deg); opacity: 0; }
  }
  @keyframes textFlow {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
  }
  @keyframes volumetricGlow {
    0%, 100% { border-color: rgba(0, 229, 255, 0.32); box-shadow: 0 24px 65px rgba(0, 0, 0, 0.85), 0 0 32px rgba(0, 229, 255, 0.14), inset 0 1px 0 rgba(165, 243, 252, 0.22); }
    50%      { border-color: rgba(232, 121, 249, 0.58); box-shadow: 0 28px 75px rgba(0, 0, 0, 0.9), 0 0 48px rgba(59, 130, 246, 0.26), inset 0 1px 0 rgba(245, 208, 254, 0.24); }
  }

  /* Pitch-black canvas with volumetric spotlights + subtle holographic cyber-grid */
  .stApp {
    background-color: #020408;
    background-image:
      radial-gradient(ellipse 60% 35% at 50% -6%, rgba(0, 229, 255, 0.22) 0%, transparent 65%),
      radial-gradient(circle at 10% 18%, rgba(59, 130, 246, 0.14) 0%, transparent 35%),
      radial-gradient(circle at 90% 14%, rgba(232, 121, 249, 0.12) 0%, transparent 35%),
      linear-gradient(rgba(0, 229, 255, 0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0, 229, 255, 0.03) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 100% 100%, 44px 44px, 44px 44px;
    color: #F0F9FF;
  }

  [data-testid="stSidebar"] {
    background: #03060C;
    border-right: 1px solid rgba(0, 229, 255, 0.24);
  }

  .block-container {
    padding-top: 1.15rem;
    padding-bottom: 3rem;
    max-width: 1150px;
    margin: 0 auto;
  }

  /* Volumetric Holographic Hero */
  .echo-hero {
    position: relative;
    overflow: hidden;
    text-align: center;
    padding: 1.55rem 2rem;
    border-radius: 24px;
    background: linear-gradient(145deg, rgba(0, 229, 255, 0.12), rgba(4, 9, 18, 0.94) 50%, rgba(232, 121, 249, 0.10));
    border: 1px solid rgba(0, 229, 255, 0.34);
    animation: springReveal 0.85s cubic-bezier(0.16, 1, 0.3, 1) both, volumetricGlow 8s ease-in-out infinite;
    margin-bottom: 1.1rem;
  }
  .echo-hero::after {
    content: "";
    position: absolute;
    top: 0; left: 0;
    width: 34%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(103, 232, 249, 0.22), transparent);
    animation: holoSweep 7.2s cubic-bezier(0.4, 0, 0.2, 1) infinite;
    pointer-events: none;
  }
  .hero-brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    justify-content: center;
  }
  .echo-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 2.65rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #67E8F9 35%, #3B82F6 68%, #E879F9 100%);
    background-size: 220% auto;
    animation: textFlow 8s ease infinite;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .echo-subtitle {
    color: #94A3B8;
    font-size: 0.95rem;
    margin: 0.4rem auto 0 auto;
    max-width: 660px;
  }

  /* Magnetic Focus Glow */
  input, textarea, [data-baseweb="select"] > div {
    transition: border-color 0.35s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.35s cubic-bezier(0.16, 1, 0.3, 1) !important;
  }
  input:focus, textarea:focus {
    box-shadow: 0 0 0 1px rgba(0, 229, 255, 0.72), 0 0 26px rgba(0, 229, 255, 0.26) !important;
  }

  /* 4-Card KPI Strip with SVG Icons & Volumetric Glow */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.9rem;
    margin: 1rem 0 1.25rem 0;
  }
  .kpi-card {
    background: linear-gradient(160deg, rgba(9, 18, 34, 0.92), rgba(4, 8, 16, 0.96));
    border: 1px solid rgba(0, 229, 255, 0.18);
    border-radius: 16px;
    padding: 0.95rem 1.1rem;
    text-align: center;
    opacity: 0;
    animation: springReveal 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    transition: transform 0.45s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.4s ease, box-shadow 0.45s ease;
  }
  .kpi-card:nth-child(1) { animation-delay: 0.06s; }
  .kpi-card:nth-child(2) { animation-delay: 0.14s; }
  .kpi-card:nth-child(3) { animation-delay: 0.22s; }
  .kpi-card:nth-child(4) { animation-delay: 0.30s; }
  .kpi-card:hover {
    transform: translate3d(0, -5px, 0) scale(1.018);
    border-color: rgba(0, 229, 255, 0.7);
    box-shadow: 0 16px 36px rgba(0, 229, 255, 0.22);
  }
  .kpi-top-c { border-top: 2.5px solid #00E5FF; }
  .kpi-top-b { border-top: 2.5px solid #3B82F6; }
  .kpi-top-m { border-top: 2.5px solid #E879F9; }
  .kpi-top-s { border-top: 2.5px solid #38BDF8; }
  .kpi-head {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #94A3B8;
  }
  .kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    margin-top: 0.25rem;
    color: #FFFFFF;
    text-shadow: 0 0 18px rgba(0, 229, 255, 0.28);
  }

  /* Grounding Audit Strip */
  .audit-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 0.65rem;
    padding-top: 0.55rem;
    border-top: 1px solid rgba(0, 229, 255, 0.14);
  }
  .audit-chip {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    background: rgba(0, 229, 255, 0.12);
    border: 1px solid rgba(0, 229, 255, 0.34);
    color: #A5F3FC;
  }
  .audit-chip-mag {
    background: rgba(232, 121, 249, 0.12);
    border: 1px solid rgba(232, 121, 249, 0.36);
    color: #F5D0FE;
  }

  /* Centered Glass Pill Tabs */
  .stTabs [data-baseweb="tab-list"] {
    justify-content: center;
    gap: 0.45rem;
    background: rgba(6, 12, 22, 0.95);
    padding: 0.42rem;
    border-radius: 15px;
    border: 1px solid rgba(0, 229, 255, 0.26);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    margin-bottom: 1.15rem;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 11px;
    padding: 0.5rem 1.05rem;
    color: #94A3B8;
    font-weight: 600;
    font-size: 0.85rem;
    transition: all 0.35s cubic-bezier(0.16, 1, 0.3, 1);
  }
  .stTabs [data-baseweb="tab"]:hover {
    color: #E0F2FE;
    background: rgba(0, 229, 255, 0.08);
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #0284C7 0%, #06B6D4 60%, #3B82F6 130%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 22px rgba(0, 229, 255, 0.44);
  }
  .stTabs [data-baseweb="tab-highlight"] { display: none; }

  /* Silky Spring Buttons */
  .stButton > button {
    border-radius: 11px;
    font-weight: 600;
    border: 1px solid rgba(0, 229, 255, 0.45);
    background: linear-gradient(90deg, #0369A1 0%, #0891B2 100%);
    color: #FFFFFF;
    transition: transform 0.38s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.38s ease, border-color 0.38s ease;
  }
  .stButton > button:hover {
    border-color: #A5F3FC;
    box-shadow: 0 8px 28px rgba(0, 229, 255, 0.48);
    transform: translate3d(0, -2px, 0) scale(1.01);
  }

  /* Echo Alert Cards */
  .echo-alert {
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.85rem;
    animation: springReveal 0.65s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: transform 0.35s cubic-bezier(0.16, 1, 0.3, 1);
  }
  .echo-alert:hover { transform: translateX(4px); }
  .alert-conflict {
    background: rgba(232, 121, 249, 0.12);
    border: 1px solid rgba(232, 121, 249, 0.48);
    border-left: 4px solid #E879F9;
  }
  .alert-solution {
    background: rgba(0, 229, 255, 0.12);
    border: 1px solid rgba(0, 229, 255, 0.48);
    border-left: 4px solid #00E5FF;
  }
  .alert-context {
    background: rgba(59, 130, 246, 0.12);
    border: 1px solid rgba(59, 130, 246, 0.44);
    border-left: 4px solid #3B82F6;
  }
  .echo-alert-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.4rem;
  }
  .echo-alert-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    color: #FFFFFF;
    background: rgba(255, 255, 255, 0.12);
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
  }
  .echo-alert-src { font-weight: 700; color: #FFFFFF; font-size: 0.92rem; }
  .echo-alert-body { color: #E2E8F0; font-size: 0.92rem; line-height: 1.5; }

  /* Decision Ledger Card */
  .decision-row {
    background: rgba(6, 12, 22, 0.88);
    border: 1px solid rgba(0, 229, 255, 0.2);
    border-left: 3px solid #00E5FF;
    border-radius: 12px;
    padding: 0.8rem 1.05rem;
    margin-bottom: 0.6rem;
    transition: transform 0.3s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.3s ease;
  }
  .decision-row:hover {
    transform: translateX(4px);
    border-color: rgba(0, 229, 255, 0.55);
  }
  .decision-meta { font-size: 0.75rem; color: #38BDF8; font-weight: 600; margin-bottom: 0.25rem; }
  .decision-txt  { font-size: 0.94rem; color: #F8FAFC; font-weight: 500; }

  /* Expanders, Chat & Pills */
  [data-testid="stExpander"] {
    background: rgba(6, 12, 22, 0.90);
    border: 1px solid rgba(0, 229, 255, 0.22);
    border-radius: 14px;
    margin-bottom: 0.65rem;
    transition: border-color 0.35s ease, box-shadow 0.35s ease;
  }
  [data-testid="stExpander"]:hover {
    border-color: rgba(0, 229, 255, 0.48);
    box-shadow: 0 8px 28px rgba(0, 229, 255, 0.10);
  }
  [data-testid="stChatMessage"] {
    background: rgba(6, 12, 22, 0.90);
    border: 1px solid rgba(0, 229, 255, 0.20);
    border-radius: 14px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.6rem;
    animation: springReveal 0.55s cubic-bezier(0.16, 1, 0.3, 1) both;
  }
  .tag-pill {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    color: #F5D0FE;
    background: rgba(232, 121, 249, 0.15);
    border: 1px solid rgba(232, 121, 249, 0.4);
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    margin-right: 0.35rem;
    margin-top: 0.25rem;
  }
  .entity-pill {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    color: #A5F3FC;
    background: rgba(0, 229, 255, 0.15);
    border: 1px solid rgba(0, 229, 255, 0.4);
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    margin-right: 0.35rem;
    margin-top: 0.25rem;
  }
</style>
""", unsafe_allow_html=True)

if "memory" not in st.session_state:
    st.session_state.memory = load_memory()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_alerts" not in st.session_state:
    st.session_state.latest_alerts = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "radar_text" not in st.session_state:
    st.session_state.radar_text = ""

# --- Optional Collapsed Sidebar (API Key Override Only) ---
with st.sidebar:
    st.markdown("### ◈ System Configuration")
    default_key = os.getenv("GEMINI_API_KEY", "")
    if not default_key:
        try:
            default_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            default_key = ""
    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        value=default_key,
        help="Automatically loaded from Streamlit Secrets. Override here only if needed.",
    )

# --- Compact Volumetric Hero ---
total_docs = len(st.session_state.memory)
total_decisions = sum(len(r.get("decisions", [])) for r in st.session_state.memory)
unique_entities = len({e for r in st.session_state.memory for e in r.get("entities", [])})
unique_tags = len({t for r in st.session_state.memory for t in r.get("tags", [])})

st.markdown(f"""
<div class="echo-hero">
  <div class="hero-brand">{SVG_BRAIN}<h1 class="echo-title">Project Echo</h1></div>
  <p class="echo-subtitle">Search organizational memory, upload new context, surface forgotten solutions, and audit every decision with live vector intelligence.</p>
</div>
""", unsafe_allow_html=True)

# --- TOP SEARCH / ASK ECHO BAR + ROLE SELECTOR ---
s_col, r_col, b_col = st.columns([4.1, 1.4, 1])
top_query = s_col.text_input(
    "Search / Ask Echo",
    label_visibility="collapsed",
    placeholder="◈ Ask anything across organizational memory... e.g., 'Why did we switch to JWTs?'",
)
selected_role = r_col.selectbox(
    "Role Lens",
    list(ROLE_INSTRUCTIONS.keys()),
    label_visibility="collapsed",
)
ask_clicked = b_col.button("Ask Echo", use_container_width=True)

q1, q2, q3 = st.columns(3)
if q1.button("◈ Why did we switch to JWTs?", use_container_width=True):
    st.session_state.pending_question = "Why did we switch to JWTs?"
    st.rerun()
if q2.button("◈ How did we fix 504 timeouts?", use_container_width=True):
    st.session_state.pending_question = "How did we fix checkout API 504 timeouts before?"
    st.rerun()
if q3.button("◈ BigQuery & Redis decisions?", use_container_width=True):
    st.session_state.pending_question = "Summarize our BigQuery migration and Redis caching decisions."
    st.rerun()

active_question = st.session_state.pending_question or (top_query.strip() if ask_clicked and top_query.strip() else None)
st.session_state.pending_question = None

if active_question:
    if not api_key:
        st.error("API key not found. Open the top-left sidebar (>) to enter your Gemini API key.")
    else:
        st.session_state.messages.append({"role": "user", "content": active_question})
        with st.spinner("Running 768-d semantic search & verifying grounding..."):
            client = genai.Client(api_key=api_key)
            answer, ranked, audit = ask_echo(
                client, active_question, st.session_state.memory, st.session_state.messages, role=selected_role
            )
            st.session_state.messages.append({"role": "assistant", "content": answer, "ranked": ranked, "audit": audit})

if st.session_state.messages:
    for msg in st.session_state.messages[-4:]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("audit"):
                a = msg["audit"]
                cites = ", ".join(a["verified_citations"]) if a["verified_citations"] else "None"
                st.markdown(f"""
                <div class="audit-bar">
                  <span class="audit-chip">Grounding Confidence: {a['confidence']}%</span>
                  <span class="audit-chip">Verified Citations: {cites}</span>
                  <span class="audit-chip audit-chip-mag">Hallucination Risk: {a['hallucination_risk']}</span>
                  <span class="audit-chip">Top Vector Score: {a['top_similarity']}</span>
                </div>
                """, unsafe_allow_html=True)
            if msg.get("ranked"):
                with st.expander("◈ Semantic Retrieval Scores"):
                    for rec, score in msg["ranked"]:
                        score_txt = f"{score:.2f}" if score is not None else "fallback"
                        st.write(f"- **[{rec['id']}] {rec['title']}** (similarity: `{score_txt}`)")

# --- WIDE UPLOAD / ADD MEMORY BOX ---
with st.expander("◈ Upload or Paste New Organizational Memory", expanded=True):
    c_title, c_type = st.columns([2.2, 1])
    doc_title = c_title.text_input("Title", placeholder="e.g., Billing Service Incident - Dec 2026")
    source_type = c_type.selectbox(
        "Source Type",
        [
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
        ],
    )
    c_file, c_text = st.columns([1, 1.8])
    uploaded = c_file.file_uploader("Upload .txt, .md, or .pdf", type=["txt", "md", "pdf"])
    pasted_text = c_text.text_area("Or paste text directly", height=105, placeholder="Paste meeting notes, post-mortems, emails, or project updates...")

    if st.button("✦ Save, Index & Scan for Echo Alerts", use_container_width=True):
        content = extract_text_from_upload(uploaded) if uploaded else pasted_text.strip()
        if not doc_title.strip() or not content:
            st.warning("Please enter a title and upload a file or paste text.")
        else:
            new_id = f"DOC-{len(st.session_state.memory) + 1:03d}"
            extracted = {"summary": content[:150], "decisions": [], "entities": [], "tags": []}
            alerts = []
            vec = None

            if api_key:
                with st.spinner("Extracting knowledge, indexing 768-d vector, & scanning for Echo Alerts..."):
                    client = genai.Client(api_key=api_key)
                    extracted = extract_knowledge_units(client, doc_title.strip(), content)
                    vec = get_embedding(client, f"{doc_title.strip()}\n{content}")
                    alerts = discover_forgotten_knowledge(
                        client, f"Title: {doc_title.strip()}\n{content}", st.session_state.memory
                    )

            st.session_state.memory.append(
                {
                    "id": new_id,
                    "title": doc_title.strip(),
                    "source_type": source_type,
                    "date": datetime.now().strftime("%Y-%m-%d"),
                    "content": content,
                    "summary": extracted.get("summary", ""),
                    "decisions": extracted.get("decisions", []),
                    "entities": extracted.get("entities", []),
                    "tags": extracted.get("tags", []),
                    "embedding": vec,
                }
            )
            save_memory(st.session_state.memory)
            st.session_state.latest_alerts = alerts
            st.success(f"Saved & indexed as {new_id}!")
            st.rerun()

if st.session_state.latest_alerts:
    st.markdown("### ◈ Proactive Echo Alerts (from your latest upload)")
    render_echo_alerts(st.session_state.latest_alerts)

# --- 4 KPI Cards with Custom Neon SVG Icons ---
st.markdown(f"""
<div class="kpi-grid">
  <div class="kpi-card kpi-top-c">
    <div class="kpi-head">{SVG_DOCS} Memory Records</div>
    <div class="kpi-value">{total_docs}</div>
  </div>
  <div class="kpi-card kpi-top-b">
    <div class="kpi-head">{SVG_DECISION} Decisions Tracked</div>
    <div class="kpi-value">{total_decisions}</div>
  </div>
  <div class="kpi-card kpi-top-m">
    <div class="kpi-head">{SVG_NODES} Connected Entities</div>
    <div class="kpi-value">{unique_entities}</div>
  </div>
  <div class="kpi-card kpi-top-s">
    <div class="kpi-head">{SVG_PULSE} Topic Clusters</div>
    <div class="kpi-value">{unique_tags}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# --- Centered Navigation Tabs ---
tab_radar, tab_decisions, tab_analytics, tab_graph, tab_memory = st.tabs([
    "◈ Forgotten Radar",
    "◈ Decision Ledger",
    "◈ Analytics",
    "◈ Knowledge Graph",
    f"◈ Memory Bank ({total_docs})",
])

with tab_radar:
    st.markdown("### ◈ Proactive Forgotten Knowledge & Conflict Radar")
    st.caption("Describe what your team is currently debugging or proposing—Echo automatically surfaces forgotten fixes and flags conflicting past decisions.")

    p1, p2 = st.columns(2)
    if p1.button("◈ Demo: 504 Timeout + Cookie Conflict", use_container_width=True):
        st.session_state.radar_text = (
            "Our new Billing API is throwing 504 timeouts under heavy load, "
            "and our team is proposing we switch back to session cookies for login."
        )
        st.rerun()
    if p2.button("◈ Demo: Legacy Vendor Renewal Conflict", use_container_width=True):
        st.session_state.radar_text = (
            "Marketing wants to renew our legacy analytics vendor contract to store next quarter's event logs."
        )
        st.rerun()

    current_work = st.text_area(
        "Current Team Activity / Issue / Proposal",
        value=st.session_state.radar_text,
        placeholder="Describe an ongoing problem, proposal, or architecture discussion...",
        height=115,
    )
    if st.button("✦ Scan Organizational Memory", type="primary"):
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

with tab_decisions:
    h1, h2 = st.columns([3, 1])
    h1.markdown("### ◈ Organizational Decision Ledger")
    brief_md = build_decision_brief_markdown(st.session_state.memory)
    h2.download_button(
        "⬇ Export Brief (.md)",
        data=brief_md,
        file_name="project_echo_decision_brief.md",
        mime="text/markdown",
        use_container_width=True,
    )
    st.caption("Chronological log of every decision extracted across teams, linked back to its source document.")

    for rec in sorted(st.session_state.memory, key=lambda r: r.get("date", ""), reverse=True):
        for dec in rec.get("decisions", []):
            st.markdown(f"""
            <div class="decision-row">
              <div class="decision-meta">[{rec['id']}] {rec['title']}  •  {rec['source_type']}  •  {rec['date']}</div>
              <div class="decision-txt">✦ {dec}</div>
            </div>
            """, unsafe_allow_html=True)

with tab_analytics:
    st.markdown("### ◈ Knowledge Analytics & Coverage")
    st.caption("Real-time breakdown of organizational memory sources, top entities, and decision velocity.")
    render_analytics_charts(st.session_state.memory)

with tab_graph:
    st.markdown("### ◈ Organizational Knowledge Graph")
    st.caption("Cobalt = Documents  •  Electric Cyan = People / Systems / Teams  •  Magenta = Topic Tags (drag & zoom to explore)")
    render_knowledge_graph(st.session_state.memory)

with tab_memory:
    f1, f2 = st.columns([2, 1])
    search_q = f1.text_input("Filter memory bank", placeholder="Search titles, summaries, tags, or content...")
    all_types = ["All Types"] + sorted({r.get("source_type", "Other") for r in st.session_state.memory})
    type_filter = f2.selectbox("Filter by source", all_types)

    filtered = [
        r for r in reversed(st.session_state.memory)
        if (type_filter == "All Types" or r.get("source_type") == type_filter)
        and (
            not search_q.strip()
            or search_q.lower() in f"{r.get('title','')} {r.get('content','')} {r.get('summary','')} {' '.join(r.get('tags',[]))}".lower()
        )
    ]

    if not filtered:
        st.info("No memory records match your filter.")
    for rec in filtered:
        with st.expander(f"[{rec['id']}] {rec['title']}  •  {rec['source_type']}  •  {rec['date']}"):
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
