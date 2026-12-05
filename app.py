import json
import math
import os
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
        badge = f"**{kind}** — `[{alert.get('source_id', '')}] {alert.get('source_title', '')}`"
        msg = f"{badge}\n\n{alert.get('why_it_matters', '')}"
        if kind == "Conflict":
            st.error(f"⚠️ {msg}")
        elif kind == "Forgotten Solution":
            st.warning(f"💡 {msg}")
        else:
            st.info(f"🔗 {msg}")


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
                "color": "#4F8BF9",
                "shape": "box",
                "font": {"color": "#ffffff"},
            })
            seen_nodes.add(doc_id)

        for ent in rec.get("entities", []):
            ent_id = f"ent:{ent}"
            if ent_id not in seen_nodes:
                nodes.append({
                    "id": ent_id,
                    "label": ent,
                    "color": "#10B981",
                    "shape": "ellipse",
                    "font": {"color": "#ffffff"},
                })
                seen_nodes.add(ent_id)
            edges.append({"from": doc_id, "to": ent_id, "label": "mentions"})

        for tag in rec.get("tags", []):
            tag_id = f"tag:{tag}"
            if tag_id not in seen_nodes:
                nodes.append({
                    "id": tag_id,
                    "label": f"#{tag}",
                    "color": "#F59E0B",
                    "shape": "dot",
                    "size": 12,
                    "font": {"color": "#e5e7eb"},
                })
                seen_nodes.add(tag_id)
            edges.append({"from": doc_id, "to": tag_id, "dashes": True})

    html = f"""
    <html>
      <head>
        <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
        <style>
          #graph {{ width: 100%; height: 500px; background: #0e1117; border: 1px solid #262730; border-radius: 8px; }}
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
            edges: {{ color: "#6b7280", font: {{ size: 10, color: "#9ca3af" }} }}
          }};
          new vis.Network(container, data, options);
        </script>
      </body>
    </html>
    """
    components.html(html, height=520)


# --- Page Setup ---
st.set_page_config(page_title="Project Echo", page_icon="🧠", layout="wide")
st.title("🧠 Project Echo — Organizational Memory")
st.caption("Semantic retrieval, forgotten knowledge discovery, conflict detection, and knowledge graph.")

if "memory" not in st.session_state:
    st.session_state.memory = load_memory()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_alerts" not in st.session_state:
    st.session_state.latest_alerts = []

# --- Sidebar: API Key + Knowledge Ingestion ---
with st.sidebar:
    st.header("1. Setup")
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
        help="Get a free key at aistudio.google.com",
    )

    st.header("2. Add to Memory")
    doc_title = st.text_input("Title", placeholder="e.g., Billing Service Timeout Note")
    source_type = st.selectbox(
        "Source Type", ["Meeting Transcript", "Incident Report", "Email", "Project Doc", "Quick Note"]
    )
    uploaded = st.file_uploader("Upload .txt, .md, or .pdf", type=["txt", "md", "pdf"])
    pasted_text = st.text_area("Or paste text directly", height=120)

    if st.button("Save to Organizational Memory", use_container_width=True):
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
    st.subheader("🔔 Proactive Echo Alerts (from your latest upload)")
    render_echo_alerts(st.session_state.latest_alerts)

# --- Main Area Tabs ---
tab_chat, tab_radar, tab_graph, tab_memory = st.tabs([
    "💬 Ask Echo",
    "⚡ Forgotten Knowledge Radar",
    "🕸️ Knowledge Graph",
    f"📚 Memory Bank ({len(st.session_state.memory)})",
])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask anything... e.g., 'Why did we switch to JWTs?'"):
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
    st.subheader("Surface Forgotten Knowledge & Conflicts")
    st.write("Describe what your team is currently working on, debugging, or proposing—Echo will proactively check if the organization already solved it or decided against it.")
    current_work = st.text_area(
        "Current Team Activity / Issue / Proposal",
        placeholder="e.g., Our new Billing API is throwing 504 timeouts under heavy load, and we are thinking of switching back to session cookies for auth.",
        height=110,
    )
    if st.button("Scan Organizational Memory", type="primary"):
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

with tab_graph:
    st.subheader("Organizational Knowledge Graph")
    st.caption("Blue = Documents • Green = People/Systems/Teams • Orange = Topic Tags (drag nodes to explore)")
    render_knowledge_graph(st.session_state.memory)

with tab_memory:
    for rec in reversed(st.session_state.memory):
        with st.expander(f"[{rec['id']}] {rec['title']} — {rec['source_type']} ({rec['date']})"):
            if rec.get("summary"):
                st.markdown(f"**AI Summary:** {rec['summary']}")
            if rec.get("decisions"):
                st.markdown("**Key Decisions:** " + " • ".join(rec["decisions"]))
            if rec.get("entities"):
                st.markdown("**Entities:** " + ", ".join(rec["entities"]))
            if rec.get("tags"):
                st.markdown("**Tags:** " + " ".join(f"`#{t}`" for t in rec["tags"]))
            st.markdown("---")
            st.write(rec["content"])
