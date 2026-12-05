import json
import math
import os
from collections import Counter
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pypdf import PdfReader

MEMORY_FILE = "memory_store.json"
MODEL_NAME = "gemini-3.5-flash-lite"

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
        "source_type": "Meeting Transcript",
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
]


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
    """Ranks memory records by semantic similarity to the query."""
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


def ask_echo(client, question, memory_records, chat_history):
    ranked = semantic_retrieve(client, question, memory_records, top_k=5)
    top_records = [r for r, _ in ranked]
    knowledge_context = format_memory_context(top_records)
    recent_chat = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:]
    )
    prompt = f"""You are Project Echo, an AI Organizational Memory System.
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
    return response.text, ranked


def render_echo_alerts(alerts):
    for alert in alerts:
        kind = alert.get("type", "Related Context")
        src_id = alert.get("source_id", "")
        src_title = alert.get("source_title", "")
        why = alert.get("why_it_matters", "")
        if kind == "Conflict":
            cls, icon, label = "alert-conflict", "⚠️", "CONFLICT DETECTED"
        elif kind == "Forgotten Solution":
            cls, icon, label = "alert-solution", "💡", "FORGOTTEN SOLUTION"
        else:
            cls, icon, label = "alert-context", "🔗", "RELATED CONTEXT"

        st.markdown(f"""
        <div class="echo-alert {cls}">
          <div class="echo-alert-top">
            <span class="echo-alert-pill">{icon} {label}</span>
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
          body {{ margin: 0; background: transparent; color: #ECFDF5; }}
          .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1.35fr;
            gap: 16px;
            margin-bottom: 16px;
          }}
          .card {{
            background: linear-gradient(145deg, rgba(10, 24, 28, 0.88), rgba(5, 12, 16, 0.94));
            border: 1px solid rgba(16, 185, 129, 0.28);
            border-radius: 18px;
            padding: 18px 22px;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
          }}
          .card-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #34D399;
            margin: 0 0 12px 0;
          }}
          .chart-box {{ position: relative; height: 240px; }}
          .chart-box-wide {{ position: relative; height: 225px; }}
        </style>
      </head>
      <body>
        <div class="grid-2">
          <div class="card">
            <div class="card-title">✦ Knowledge Sources Mix</div>
            <div class="chart-box"><canvas id="sourceChart"></canvas></div>
          </div>
          <div class="card">
            <div class="card-title">✦ Top Entities & Systems</div>
            <div class="chart-box"><canvas id="entityChart"></canvas></div>
          </div>
        </div>
        <div class="card">
          <div class="card-title">✦ Memory Growth & Decision Velocity</div>
          <div class="chart-box-wide"><canvas id="timelineChart"></canvas></div>
        </div>

        <script>
          Chart.defaults.color = '#94A3B8';
          Chart.defaults.borderColor = 'rgba(148, 163, 184, 0.12)';

          new Chart(document.getElementById('sourceChart'), {{
            type: 'doughnut',
            data: {{
              labels: {json.dumps(src_labels)},
              datasets: [{{
                data: {json.dumps(src_vals)},
                backgroundColor: ['#10B981', '#F59E0B', '#FB7185', '#14B8A6', '#FBBF24'],
                borderColor: '#060E12',
                borderWidth: 3,
                hoverOffset: 9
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
                backgroundColor: 'rgba(245, 158, 11, 0.80)',
                borderColor: '#FBBF24',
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
          grad1.addColorStop(0, 'rgba(16, 185, 129, 0.48)');
          grad1.addColorStop(1, 'rgba(16, 185, 129, 0.02)');

          const grad2 = ctx.createLinearGradient(0, 0, 0, 220);
          grad2.addColorStop(0, 'rgba(251, 113, 133, 0.42)');
          grad2.addColorStop(1, 'rgba(251, 113, 133, 0.02)');

          new Chart(ctx, {{
            type: 'line',
            data: {{
              labels: {json.dumps(sorted_months)},
              datasets: [
                {{
                  label: 'Records Captured',
                  data: {json.dumps(month_docs)},
                  borderColor: '#10B981',
                  backgroundColor: grad1,
                  fill: true,
                  tension: 0.4,
                  pointRadius: 5,
                  pointBackgroundColor: '#6EE7B7'
                }},
                {{
                  label: 'Decisions Extracted',
                  data: {json.dumps(month_decisions)},
                  borderColor: '#FB7185',
                  backgroundColor: grad2,
                  fill: true,
                  tension: 0.4,
                  pointRadius: 5,
                  pointBackgroundColor: '#FDA4AF'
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
                "color": {"background": "#059669", "border": "#34D399"},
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
                    "color": {"background": "#F59E0B", "border": "#FDE68A"},
                    "shape": "ellipse",
                    "font": {"color": "#040A0D", "face": "Inter, sans-serif", "bold": True},
                })
                seen_nodes.add(ent_id)
            edges.append({"from": doc_id, "to": ent_id, "label": "mentions"})

        for tag in rec.get("tags", []):
            tag_id = f"tag:{tag}"
            if tag_id not in seen_nodes:
                nodes.append({
                    "id": tag_id,
                    "label": f"#{tag}",
                    "color": {"background": "#FB7185", "border": "#FECDD3"},
                    "shape": "dot",
                    "size": 12,
                    "font": {"color": "#F8FAFC", "face": "Inter, sans-serif"},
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
            background: radial-gradient(circle at 50% 25%, #0A2024 0%, #040A0D 100%);
            border: 1px solid rgba(16, 185, 129, 0.34);
            border-radius: 18px;
            box-shadow: inset 0 0 45px rgba(16, 185, 129, 0.08);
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
            physics: {{ stabilization: true }},
            interaction: {{ hover: true }},
            edges: {{
              color: {{ color: "rgba(148, 163, 184, 0.42)", highlight: "#34D399" }},
              font: {{ size: 10, color: "#94A3B8" }},
              smooth: true
            }}
          }};
          new vis.Network(container, data, options);
        </script>
      </body>
    </html>
    """
    components.html(html, height=540)


# --- Page Setup & Midnight Emerald-Gold-Coral Theme ---
st.set_page_config(page_title="Project Echo", page_icon="✦", layout="wide")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
  }

  .stApp {
    background:
      radial-gradient(circle at 10% 6%, rgba(16, 185, 129, 0.20) 0%, transparent 36%),
      radial-gradient(circle at 90% 10%, rgba(245, 158, 11, 0.14) 0%, transparent 34%),
      radial-gradient(circle at 55% 95%, rgba(251, 113, 133, 0.12) 0%, transparent 40%),
      #040A0D;
    color: #ECFDF5;
  }

  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 20, 24, 0.97) 0%, rgba(4, 10, 13, 0.99) 100%);
    border-right: 1px solid rgba(16, 185, 129, 0.24);
  }

  .block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1180px;
  }

  /* Animated Hero Banner */
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(1.35); }
  }
  .echo-hero {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    padding: 1.85rem 2.1rem;
    border-radius: 22px;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(10, 24, 28, 0.85) 55%, rgba(245, 158, 11, 0.14) 100%);
    border: 1px solid rgba(52, 211, 153, 0.34);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.12);
    margin-bottom: 1.35rem;
  }
  .live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(52, 211, 153, 0.38);
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    margin-bottom: 0.7rem;
  }
  .live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 10px #34D399;
    animation: pulseDot 1.8s infinite;
  }
  .echo-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 2.65rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #6EE7B7 48%, #FBBF24 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .echo-subtitle {
    color: #A7F3D0;
    opacity: 0.82;
    font-size: 0.98rem;
    margin: 0.45rem 0 0 0;
    max-width: 650px;
  }
  .hero-orb {
    min-width: 150px;
    text-align: center;
    padding: 0.9rem 1.15rem;
    border-radius: 16px;
    background: rgba(4, 10, 13, 0.65);
    border: 1px solid rgba(251, 191, 36, 0.35);
  }
  .hero-orb-num {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    color: #FBBF24;
  }
  .hero-orb-lbl {
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94A3B8;
  }

  /* 4-Card KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.5rem;
  }
  .kpi-card {
    background: rgba(10, 24, 28, 0.68);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 1.05rem 1.25rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .kpi-card:hover {
    transform: translateY(-3px);
    border-color: rgba(52, 211, 153, 0.45);
    box-shadow: 0 12px 28px rgba(16, 185, 129, 0.12);
  }
  .kpi-top-e { border-top: 3px solid #10B981; }
  .kpi-top-g { border-top: 3px solid #F59E0B; }
  .kpi-top-r { border-top: 3px solid #FB7185; }
  .kpi-top-t { border-top: 3px solid #14B8A6; }
  .kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
  }
  .kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    margin-top: 0.25rem;
    color: #FFFFFF;
  }

  /* Glass Pill Tabs */
  .stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: rgba(10, 24, 28, 0.78);
    padding: 0.42rem;
    border-radius: 15px;
    border: 1px solid rgba(52, 211, 153, 0.22);
    margin-bottom: 1.1rem;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 11px;
    padding: 0.52rem 1.1rem;
    color: #94A3B8;
    font-weight: 600;
    font-size: 0.88rem;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #059669 0%, #10B981 60%, #F59E0B 135%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 18px rgba(16, 185, 129, 0.35);
  }
  .stTabs [data-baseweb="tab-highlight"] { display: none; }

  /* Buttons */
  .stButton > button {
    border-radius: 12px;
    font-weight: 600;
    border: 1px solid rgba(52, 211, 153, 0.4);
    background: linear-gradient(90deg, #059669 0%, #0D9488 100%);
    color: #FFFFFF;
    transition: all 0.2s ease;
  }
  .stButton > button:hover {
    border-color: #FBBF24;
    box-shadow: 0 0 22px rgba(16, 185, 129, 0.42);
    transform: translateY(-1px);
  }

  /* Echo Alert Cards */
  .echo-alert {
    border-radius: 15px;
    padding: 1.05rem 1.3rem;
    margin-bottom: 0.9rem;
    backdrop-filter: blur(12px);
  }
  .alert-conflict {
    background: rgba(251, 113, 133, 0.13);
    border: 1px solid rgba(251, 113, 133, 0.45);
    border-left: 4px solid #FB7185;
  }
  .alert-solution {
    background: rgba(245, 158, 11, 0.13);
    border: 1px solid rgba(251, 191, 36, 0.45);
    border-left: 4px solid #F59E0B;
  }
  .alert-context {
    background: rgba(16, 185, 129, 0.13);
    border: 1px solid rgba(52, 211, 153, 0.45);
    border-left: 4px solid #10B981;
  }
  .echo-alert-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.45rem;
  }
  .echo-alert-pill {
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    color: #FFFFFF;
    background: rgba(255, 255, 255, 0.13);
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
  }
  .echo-alert-src {
    font-weight: 700;
    color: #FFFFFF;
    font-size: 0.94rem;
  }
  .echo-alert-body {
    color: #E2E8F0;
    font-size: 0.93rem;
    line-height: 1.55;
  }

  /* Expanders, Chat & Pills */
  [data-testid="stExpander"] {
    background: rgba(10, 24, 28, 0.6);
    border: 1px solid rgba(52, 211, 153, 0.2);
    border-radius: 14px;
    margin-bottom: 0.65rem;
  }
  [data-testid="stChatMessage"] {
    background: rgba(10, 24, 28, 0.58);
    border: 1px solid rgba(52, 211, 153, 0.18);
    border-radius: 14px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.65rem;
  }
  .tag-pill {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    color: #FECDD3;
    background: rgba(251, 113, 133, 0.15);
    border: 1px solid rgba(251, 113, 133, 0.38);
    padding: 0.16rem 0.62rem;
    border-radius: 999px;
    margin-right: 0.35rem;
    margin-top: 0.25rem;
  }
  .entity-pill {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    color: #FDE68A;
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(251, 191, 36, 0.38);
    padding: 0.16rem 0.62rem;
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

# --- Hero Banner + 4 KPI Cards ---
total_docs = len(st.session_state.memory)
total_decisions = sum(len(r.get("decisions", [])) for r in st.session_state.memory)
unique_entities = len({e for r in st.session_state.memory for e in r.get("entities", [])})
unique_tags = len({t for r in st.session_state.memory for t in r.get("tags", [])})

st.markdown(f"""
<div class="echo-hero">
  <div>
    <div class="live-pill"><span class="live-dot"></span> Live Semantic Memory Engine</div>
    <h1 class="echo-title">Project Echo</h1>
    <p class="echo-subtitle">Capture scattered decisions, uncover forgotten solutions, detect conflicts, and map your team's collective intelligence.</p>
  </div>
  <div class="hero-orb">
    <div class="hero-orb-num">{total_docs + total_decisions}</div>
    <div class="hero-orb-lbl">Indexed Signals</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="kpi-grid">
  <div class="kpi-card kpi-top-e">
    <div class="kpi-label">Memory Records</div>
    <div class="kpi-value">{total_docs}</div>
  </div>
  <div class="kpi-card kpi-top-g">
    <div class="kpi-label">Decisions Tracked</div>
    <div class="kpi-value">{total_decisions}</div>
  </div>
  <div class="kpi-card kpi-top-r">
    <div class="kpi-label">Connected Entities</div>
    <div class="kpi-value">{unique_entities}</div>
  </div>
  <div class="kpi-card kpi-top-t">
    <div class="kpi-label">Topic Clusters</div>
    <div class="kpi-value">{unique_tags}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# --- Sidebar: Setup + Ingestion ---
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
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
        help="Pre-loaded via Secrets on Cloud, or paste your own key from aistudio.google.com",
    )

    st.markdown("### 📥 Ingest Knowledge")
    doc_title = st.text_input("Title", placeholder="e.g., Billing Service Timeout Note")
    source_type = st.selectbox(
        "Source Type", ["Meeting Transcript", "Incident Report", "Email", "Project Doc", "Quick Note"]
    )
    uploaded = st.file_uploader("Upload .txt, .md, or .pdf", type=["txt", "md", "pdf"])
    pasted_text = st.text_area("Or paste text directly", height=120)

    if st.button("✦ Save & Analyze Memory", use_container_width=True):
        content = extract_text_from_upload(uploaded) if uploaded else pasted_text.strip()
        if not doc_title.strip() or not content:
            st.warning("Please enter a title and upload a file or paste text.")
        else:
            new_id = f"DOC-{len(st.session_state.memory) + 1:03d}"
            extracted = {"summary": content[:150], "decisions": [], "entities": [], "tags": []}
            alerts = []
            vec = None

            if api_key:
                with st.spinner("Extracting knowledge, indexing vector, & checking Echo Alerts..."):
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
            st.success(f"Saved as {new_id}!")
            st.rerun()

if st.session_state.latest_alerts:
    st.markdown("### 🔔 Proactive Echo Alerts (from your latest upload)")
    render_echo_alerts(st.session_state.latest_alerts)

# --- Main Area Tabs ---
tab_chat, tab_radar, tab_analytics, tab_graph, tab_memory = st.tabs([
    "💬 Ask Echo",
    "⚡ Forgotten Knowledge Radar",
    "📊 Analytics & Insights",
    "🕸️ Knowledge Graph",
    f"📚 Memory Bank ({total_docs})",
])

with tab_chat:
    c1, c2, c3 = st.columns(3)
    if c1.button("🔐 Why did we switch to JWTs?", use_container_width=True):
        st.session_state.pending_question = "Why did we switch to JWTs?"
        st.rerun()
    if c2.button("🔥 How did we fix 504 timeouts?", use_container_width=True):
        st.session_state.pending_question = "How did we fix checkout API 504 timeouts before?"
        st.rerun()
    if c3.button("📉 Legacy analytics vendor status?", use_container_width=True):
        st.session_state.pending_question = "Why did we pause the legacy analytics vendor?"
        st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed_q = st.chat_input("Ask anything across your organization's memory...")
    question = st.session_state.pending_question or typed_q
    st.session_state.pending_question = None

    if question:
        if not api_key:
            st.error("Add your Gemini API key in the sidebar first.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Running semantic search & generating grounded answer..."):
                    client = genai.Client(api_key=api_key)
                    answer, ranked = ask_echo(client, question, st.session_state.memory, st.session_state.messages)
                    st.markdown(answer)
                    with st.expander("🔍 Semantic Retrieval Scores"):
                        for rec, score in ranked:
                            score_txt = f"{score:.2f}" if score is not None else "fallback"
                            st.write(f"- **[{rec['id']}] {rec['title']}** (similarity: `{score_txt}`)")
            st.session_state.messages.append({"role": "assistant", "content": answer})

with tab_radar:
    st.markdown("### ⚡ Proactive Forgotten Knowledge & Conflict Radar")
    st.caption("Describe what your team is currently debugging or proposing—Echo automatically surfaces forgotten fixes and flags conflicting past decisions.")

    p1, p2 = st.columns(2)
    if p1.button("🧪 Load Demo: 504 Timeout + Cookie Conflict", use_container_width=True):
        st.session_state.radar_text = (
            "Our new Billing API is throwing 504 timeouts under heavy load, "
            "and our team is proposing we switch back to session cookies for login."
        )
        st.rerun()
    if p2.button("🧪 Load Demo: Analytics Pipeline Proposal", use_container_width=True):
        st.session_state.radar_text = (
            "Marketing wants to renew our legacy analytics vendor contract to store next quarter's event logs."
        )
        st.rerun()

    current_work = st.text_area(
        "Current Team Activity / Issue / Proposal",
        value=st.session_state.radar_text,
        placeholder="Describe an ongoing problem, proposal, or architecture discussion...",
        height=110,
    )
    if st.button("🔎 Scan Organizational Memory", type="primary"):
        st.session_state.radar_text = current_work
        if not api_key:
            st.error("Add your Gemini API key in the sidebar first.")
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

with tab_analytics:
    st.markdown("### 📊 Knowledge Analytics & Coverage")
    st.caption("Real-time breakdown of organizational memory sources, top entities, and decision velocity.")
    render_analytics_charts(st.session_state.memory)

with tab_graph:
    st.markdown("### 🕸️ Organizational Knowledge Graph")
    st.caption("🟢 Emerald = Documents  •  🟡 Gold = People / Systems / Teams  •  🔴 Coral = Topic Tags (drag & zoom to explore)")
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
