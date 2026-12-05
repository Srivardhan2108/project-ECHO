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


def render_live_orbit_pipeline(memory_records, active_status="MONITORING MEMORY"):
    doc_labels = [r["id"] for r in memory_records[-8:]]
    ent_labels = list({e for r in memory_records for e in r.get("entities", [])})[:8]
    total_nodes = max(len(doc_labels) + len(ent_labels), 6)

    html = f"""
    <html>
      <head>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style>
          * {{ box-sizing: border-box; margin: 0; padding: 0; }}
          body {{ background: transparent; font-family: 'Inter', sans-serif; color: #ECFDF5; overflow: hidden; }}
          .wrap {{
            display: grid;
            grid-template-columns: 1.05fr 1.35fr;
            gap: 16px;
            background: linear-gradient(135deg, rgba(10, 24, 28, 0.84), rgba(5, 12, 16, 0.92));
            border: 1px solid rgba(52, 211, 153, 0.28);
            border-radius: 20px;
            padding: 16px 20px;
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255,255,255,0.08);
          }}
          .orbit-panel {{
            position: relative;
            height: 195px;
            display: flex;
            align-items: center;
            justify-content: center;
          }}
          canvas {{ width: 100%; height: 100%; display: block; }}
          .orbit-caption {{
            position: absolute;
            bottom: 4px;
            left: 6px;
            font-size: 10px;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #6EE7B7;
            opacity: 0.85;
          }}
          .pipe-panel {{
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 12px;
          }}
          .pipe-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
          }}
          .pipe-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #34D399;
          }}
          .pipe-status {{
            font-size: 11px;
            font-weight: 700;
            color: #FDE68A;
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid rgba(251, 191, 36, 0.35);
            padding: 3px 10px;
            border-radius: 999px;
          }}
          .stages {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 8px;
          }}
          .stage {{
            background: rgba(4, 10, 13, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 10px 8px;
            text-align: center;
            transition: all 0.4s ease;
          }}
          .stage.active {{
            border-color: #34D399;
            background: rgba(16, 185, 129, 0.16);
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.28);
            transform: translateY(-2px);
          }}
          .stage-step {{
            font-size: 10px;
            color: #94A3B8;
            letter-spacing: 0.08em;
            text-transform: uppercase;
          }}
          .stage-name {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 12px;
            font-weight: 700;
            color: #FFFFFF;
            margin-top: 3px;
          }}
          .stage-sub {{
            font-size: 10px;
            color: #6EE7B7;
            margin-top: 2px;
          }}
          .wave-box {{
            height: 44px;
            background: rgba(4, 10, 13, 0.55);
            border: 1px solid rgba(52, 211, 153, 0.16);
            border-radius: 10px;
            overflow: hidden;
          }}
        </style>
      </head>
      <body>
        <div class="wrap">
          <div class="orbit-panel">
            <canvas id="orbitCanvas"></canvas>
            <div class="orbit-caption">✦ Live 3D Semantic Orbit ({total_nodes} Active Nodes)</div>
          </div>
          <div class="pipe-panel">
            <div class="pipe-header">
              <div class="pipe-title">Live AI Memory Pipeline</div>
              <div class="pipe-status" id="statusBadge">● {active_status}</div>
            </div>
            <div class="stages">
              <div class="stage active" id="st0">
                <div class="stage-step">01</div>
                <div class="stage-name">Ingest</div>
                <div class="stage-sub">PDF / Text</div>
              </div>
              <div class="stage" id="st1">
                <div class="stage-step">02</div>
                <div class="stage-name">Extract</div>
                <div class="stage-sub">Entities & Tags</div>
              </div>
              <div class="stage" id="st2">
                <div class="stage-step">03</div>
                <div class="stage-name">Embed</div>
                <div class="stage-sub">768-d Vector</div>
              </div>
              <div class="stage" id="st3">
                <div class="stage-step">04</div>
                <div class="stage-name">Echo Radar</div>
                <div class="stage-sub">Alerts & Graph</div>
              </div>
            </div>
            <div class="wave-box"><canvas id="waveCanvas"></canvas></div>
          </div>
        </div>

        <script>
          const docLabels = {json.dumps(doc_labels)};
          const entLabels = {json.dumps(ent_labels)};

          // --- Rotating 3D-style Orbital Graph ---
          const oc = document.getElementById('orbitCanvas');
          const octx = oc.getContext('2d');
          function resizeOrbit() {{
            oc.width = oc.clientWidth * window.devicePixelRatio;
            oc.height = oc.clientHeight * window.devicePixelRatio;
            octx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
          }}
          resizeOrbit();

          const orbNodes = [];
          const colors = ['#10B981', '#F59E0B', '#FB7185', '#34D399'];
          const allLabels = [...docLabels, ...entLabels];
          const count = Math.max(allLabels.length, 8);
          for (let i = 0; i < count; i++) {{
            orbNodes.push({{
              angle: (Math.PI * 2 * i) / count,
              radius: i % 2 === 0 ? 64 : 42,
              speed: i % 2 === 0 ? 0.008 : -0.012,
              color: colors[i % colors.length],
              label: allLabels[i] || ('N' + (i + 1))
            }});
          }}

          // --- Live Signal Wave ---
          const wc = document.getElementById('waveCanvas');
          const wctx = wc.getContext('2d');
          function resizeWave() {{
            wc.width = wc.clientWidth * window.devicePixelRatio;
            wc.height = wc.clientHeight * window.devicePixelRatio;
            wctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
          }}
          resizeWave();

          let t = 0;
          function animate() {{
            t += 0.03;
            const w = oc.clientWidth, h = oc.clientHeight;
            const cx = w / 2, cy = h / 2 - 4;
            octx.clearRect(0, 0, w, h);

            // Subtle orbital rings
            [42, 64].forEach((r, idx) => {{
              octx.beginPath();
              octx.ellipse(cx, cy, r * 1.35, r * 0.62, idx === 0 ? 0.25 : -0.2, 0, Math.PI * 2);
              octx.strokeStyle = idx === 0 ? 'rgba(16, 185, 129, 0.28)' : 'rgba(245, 158, 11, 0.22)';
              octx.lineWidth = 1.2;
              octx.stroke();
            }});

            // Center core glow
            const coreGrad = octx.createRadialGradient(cx, cy, 2, cx, cy, 24);
            coreGrad.addColorStop(0, '#6EE7B7');
            coreGrad.addColorStop(0.5, 'rgba(16, 185, 129, 0.45)');
            coreGrad.addColorStop(1, 'rgba(16, 185, 129, 0)');
            octx.fillStyle = coreGrad;
            octx.beginPath();
            octx.arc(cx, cy, 24, 0, Math.PI * 2);
            octx.fill();

            // Orbiting nodes & beams
            orbNodes.forEach((n, idx) => {{
              n.angle += n.speed;
              const x = cx + Math.cos(n.angle) * n.radius * 1.35;
              const y = cy + Math.sin(n.angle) * n.radius * 0.62;
              const depth = (Math.sin(n.angle) + 1.4) / 2.4;

              octx.beginPath();
              octx.moveTo(cx, cy);
              octx.lineTo(x, y);
              octx.strokeStyle = 'rgba(52, 211, 153, ' + (0.12 + depth * 0.22) + ')';
              octx.lineWidth = 1;
              octx.stroke();

              octx.beginPath();
              octx.arc(x, y, 3.2 + depth * 2.5, 0, Math.PI * 2);
              octx.fillStyle = n.color;
              octx.fill();
            }});

            // Wave canvas
            const ww = wc.clientWidth, wh = wc.clientHeight;
            wctx.clearRect(0, 0, ww, wh);
            [
              {{ color: '#10B981', amp: 10, freq: 0.032, phase: t * 1.8 }},
              {{ color: '#F59E0B', amp: 7, freq: 0.045, phase: -t * 1.4 }},
              {{ color: '#FB7185', amp: 5, freq: 0.06, phase: t * 2.3 }}
            ].forEach(line => {{
              wctx.beginPath();
              for (let x = 0; x <= ww; x += 3) {{
                const y = wh / 2 + Math.sin(x * line.freq + line.phase) * line.amp * Math.sin((x / ww) * Math.PI);
                if (x === 0) wctx.moveTo(x, y); else wctx.lineTo(x, y);
              }}
              wctx.strokeStyle = line.color;
              wctx.lineWidth = 1.8;
              wctx.stroke();
            }});

            requestAnimationFrame(animate);
          }}
          animate();

          // Cycle active stage smoothly
          let activeIdx = 0;
          setInterval(() => {{
            for (let i = 0; i < 4; i++) {{
              document.getElementById('st' + i).classList.toggle('active', i === activeIdx);
            }}
            activeIdx = (activeIdx + 1) % 4;
          }}, 1700);
        </script>
      </body>
    </html>
    """
    components.html(html, height=238)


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


# --- Page Setup: Centered Layout & Elegant Animations ---
st.set_page_config(
    page_title="Project Echo",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
  }

  @keyframes auroraShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
  }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
  }
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(1.38); }
  }
  @keyframes shimmerBorder {
    0% { border-color: rgba(52, 211, 153, 0.34); }
    50% { border-color: rgba(251, 191, 36, 0.52); }
    100% { border-color: rgba(52, 211, 153, 0.34); }
  }

  .stApp {
    background:
      radial-gradient(circle at 12% 8%, rgba(16, 185, 129, 0.18) 0%, transparent 38%),
      radial-gradient(circle at 88% 10%, rgba(245, 158, 11, 0.14) 0%, transparent 36%),
      radial-gradient(circle at 50% 96%, rgba(251, 113, 133, 0.12) 0%, transparent 42%),
      #040A0D;
    color: #ECFDF5;
  }

  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 20, 24, 0.97) 0%, rgba(4, 10, 13, 0.99) 100%);
    border-right: 1px solid rgba(16, 185, 129, 0.24);
  }

  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1060px;
    margin: 0 auto;
  }

  /* Centered Hero */
  .echo-hero {
    text-align: center;
    padding: 2rem 2.2rem;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(8, 20, 24, 0.88), rgba(245, 158, 11, 0.14));
    background-size: 200% 200%;
    animation: auroraShift 12s ease infinite, shimmerBorder 6s ease-in-out infinite, fadeUp 0.6s ease both;
    border: 1px solid rgba(52, 211, 153, 0.34);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.12);
    margin-bottom: 1.15rem;
  }
  .live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(52, 211, 153, 0.38);
    padding: 0.32rem 0.9rem;
    border-radius: 999px;
    margin-bottom: 0.8rem;
  }
  .live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 12px #34D399;
    animation: pulseDot 1.8s infinite;
  }
  .echo-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 2.9rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #6EE7B7 46%, #FBBF24 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .echo-subtitle {
    color: #A7F3D0;
    opacity: 0.84;
    font-size: 1rem;
    margin: 0.5rem auto 0 auto;
    max-width: 640px;
  }

  /* 4-Card KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.95rem;
    margin: 0.35rem 0 1.25rem 0;
    animation: fadeUp 0.8s ease both;
  }
  .kpi-card {
    background: rgba(10, 24, 28, 0.72);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 1rem 1.2rem;
    text-align: center;
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
  }
  .kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(52, 211, 153, 0.5);
    box-shadow: 0 14px 30px rgba(16, 185, 129, 0.16);
  }
  .kpi-top-e { border-top: 3px solid #10B981; }
  .kpi-top-g { border-top: 3px solid #F59E0B; }
  .kpi-top-r { border-top: 3px solid #FB7185; }
  .kpi-top-t { border-top: 3px solid #14B8A6; }
  .kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #94A3B8;
  }
  .kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    margin-top: 0.2rem;
    color: #FFFFFF;
  }

  /* Centered Glass Pill Tabs */
  .stTabs [data-baseweb="tab-list"] {
    justify-content: center;
    gap: 0.45rem;
    background: rgba(10, 24, 28, 0.82);
    padding: 0.45rem;
    border-radius: 16px;
    border: 1px solid rgba(52, 211, 153, 0.24);
    margin-bottom: 1.2rem;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 11px;
    padding: 0.52rem 1rem;
    color: #94A3B8;
    font-weight: 600;
    font-size: 0.86rem;
    transition: all 0.2s ease;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #059669 0%, #10B981 60%, #F59E0B 135%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 20px rgba(16, 185, 129, 0.36);
  }
  .stTabs [data-baseweb="tab-highlight"] { display: none; }

  /* Centered Glass Form Card */
  .center-card-note {
    text-align: center;
    color: #94A3B8;
    font-size: 0.9rem;
    margin-bottom: 1rem;
  }

  /* Buttons */
  .stButton > button {
    border-radius: 12px;
    font-weight: 600;
    border: 1px solid rgba(52, 211, 153, 0.42);
    background: linear-gradient(90deg, #059669 0%, #0D9488 100%);
    color: #FFFFFF;
    transition: all 0.22s ease;
  }
  .stButton > button:hover {
    border-color: #FBBF24;
    box-shadow: 0 0 24px rgba(16, 185, 129, 0.44);
    transform: translateY(-2px);
  }

  /* Echo Alert Cards */
  .echo-alert {
    border-radius: 15px;
    padding: 1.05rem 1.3rem;
    margin-bottom: 0.9rem;
    backdrop-filter: blur(12px);
    animation: fadeUp 0.45s ease both;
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
  .echo-alert-src { font-weight: 700; color: #FFFFFF; font-size: 0.94rem; }
  .echo-alert-body { color: #E2E8F0; font-size: 0.93rem; line-height: 1.55; }

  /* Expanders, Chat & Pills */
  [data-testid="stExpander"] {
    background: rgba(10, 24, 28, 0.62);
    border: 1px solid rgba(52, 211, 153, 0.22);
    border-radius: 14px;
    margin-bottom: 0.65rem;
  }
  [data-testid="stChatMessage"] {
    background: rgba(10, 24, 28, 0.6);
    border: 1px solid rgba(52, 211, 153, 0.18);
    border-radius: 14px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.65rem;
    animation: fadeUp 0.35s ease both;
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

# --- Optional Collapsed Sidebar (API Key Override Only) ---
with st.sidebar:
    st.markdown("### ⚙️ API Settings")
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

# --- Centered Hero Banner ---
total_docs = len(st.session_state.memory)
total_decisions = sum(len(r.get("decisions", [])) for r in st.session_state.memory)
unique_entities = len({e for r in st.session_state.memory for e in r.get("entities", [])})
unique_tags = len({t for r in st.session_state.memory for t in r.get("tags", [])})

st.markdown("""
<div class="echo-hero">
  <div class="live-pill"><span class="live-dot"></span> Live Semantic Memory Engine</div>
  <h1 class="echo-title">Project Echo</h1>
  <p class="echo-subtitle">Capture scattered decisions, uncover forgotten solutions, detect conflicts, and visualize collective intelligence in real time.</p>
</div>
""", unsafe_allow_html=True)

# --- Live Rotating Orbital Graph + Animated Process Pipeline ---
render_live_orbit_pipeline(st.session_state.memory)

# --- 4 KPI Cards ---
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

if st.session_state.latest_alerts:
    st.markdown("### 🔔 Proactive Echo Alerts (from your latest upload)")
    render_echo_alerts(st.session_state.latest_alerts)

# --- Centered Main Navigation Tabs ---
tab_chat, tab_ingest, tab_radar, tab_analytics, tab_graph, tab_memory = st.tabs([
    "💬 Ask Echo",
    "📥 Add Memory",
    "⚡ Forgotten Radar",
    "📊 Analytics",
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
            st.error("API key not found. Open the top-left sidebar (>) to enter your Gemini API key.")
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

with tab_ingest:
    _, mid, _ = st.columns([1, 2.4, 1])
    with mid:
        st.markdown("<h3 style='text-align:center;'>📥 Ingest New Organizational Memory</h3>", unsafe_allow_html=True)
        st.markdown("<p class='center-card-note'>Upload a document or paste notes—Echo automatically extracts decisions, builds 768-d embeddings, and checks for forgotten solutions or conflicts.</p>", unsafe_allow_html=True)

        col_a, col_b = st.columns([1.6, 1])
        doc_title = col_a.text_input("Document / Note Title", placeholder="e.g., Billing Service Incident - Dec 2026")
        source_type = col_b.selectbox(
            "Source Type", ["Meeting Transcript", "Incident Report", "Email", "Project Doc", "Quick Note"]
        )
        uploaded = st.file_uploader("Upload .txt, .md, or .pdf", type=["txt", "md", "pdf"])
        pasted_text = st.text_area("Or paste text directly", height=140, placeholder="Paste meeting notes, post-mortems, emails, or project updates...")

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
        height=115,
    )
    if st.button("🔎 Scan Organizational Memory", type="primary"):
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
