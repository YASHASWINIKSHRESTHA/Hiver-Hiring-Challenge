"""
Hiver AI Reply Suggestion Engine — Streamlit app.

Four pages:
  1. Compose & Suggest — the live product: paste an incoming email, get a
     guarded, cited, evaluated suggested reply.
  2. Dataset Explorer — browse the RAG corpus, policy KB, and gold
     calibration set this whole system is grounded in.
  3. Evaluation Report — the overall system score, label distribution,
     and the metric-validation (calibration) results.
  4. How It Works — architecture + trade-off explainer for reviewers.

Run: streamlit run app.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ASSETS_DIR, DATA_DIR, REPORTS_DIR, SETTINGS
from src.evaluator import evaluate_response
from src.hallucination import generate_with_guardrail
from src.retrieval import get_index, load_email_records, load_policy_facts

st.set_page_config(
    page_title="Hiver | AI Reply Suggestion Engine",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------------------
# Theming
# --------------------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def inject_css() -> None:
    css = (ASSETS_DIR / "style.css").read_text(encoding="utf-8")
    bg_b64 = _b64(ASSETS_DIR / "hiver_banner.png")
    css = css.replace("__BG_IMAGE_B64__", bg_b64)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def badge(text: str, kind: str = "grey") -> str:
    return f'<span class="hv-badge hv-badge-{kind}">{text}</span>'


VERDICT_BADGE = {
    "grounded": ("✓ Grounded", "green"),
    "risky": ("⚠ Risky", "amber"),
    "hallucinated": ("✕ Hallucinated", "red"),
}

LABEL_BADGE = {
    "excellent": ("Excellent", "green"),
    "good": ("Good", "gold"),
    "needs_review": ("Needs Review", "amber"),
    "poor": ("Poor", "red"),
}


def kpi(label: str, value: str, sub: str = "") -> str:
    return f"""
    <div class="hv-kpi">
        <div class="hv-kpi-label">{label}</div>
        <div class="hv-kpi-value">{value}</div>
        <div class="hv-kpi-sub">{sub}</div>
    </div>
    """


# --------------------------------------------------------------------------------------
# Cached data loaders
# --------------------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading retrieval index (embedding corpus)...")
def cached_index():
    return get_index()


@st.cache_data(show_spinner=False)
def cached_email_records():
    return load_email_records()


@st.cache_data(show_spinner=False)
def cached_policy_facts():
    return load_policy_facts()


def load_json_report(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Sidebar / navigation
# --------------------------------------------------------------------------------------

def render_sidebar() -> str:
    with st.sidebar:
        st.image(str(ASSETS_DIR / "hiver_logo_lockup.png"), width=180)
        st.markdown(
            "<div style='margin-top:-0.4rem; margin-bottom:1.2rem; color:#8a8a8a; "
            "font-size:0.82rem;'>AI Reply Suggestion Engine</div>",
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigate",
            [
                "✉️  Compose & Suggest",
                "📚  Dataset Explorer",
                "📊  Evaluation Report",
                "🧭  How It Works",
            ],
            label_visibility="collapsed",
        )
        st.markdown("<hr/>", unsafe_allow_html=True)
        if SETTINGS.api_key_configured:
            st.markdown(badge("API key configured", "green"), unsafe_allow_html=True)
        else:
            st.markdown(badge("No API key — set OPENAI_API_KEY in .env", "red"), unsafe_allow_html=True)
        st.caption(f"Generation model: `{SETTINGS.generation_model}`")
        st.caption(f"Judge model: `{SETTINGS.judge_model}`")
        st.caption(f"Embedding model: `{SETTINGS.embedding_model}`")
    return page


# --------------------------------------------------------------------------------------
# Page: Compose & Suggest
# --------------------------------------------------------------------------------------

SAMPLE_EMAILS = {
    "Billing — refund request": (
        "Subject: Refund request\n\nHi, I was charged $99 for the annual Elite plan on "
        "June 20th but want to cancel within the window. Order #HV-33221.\n\nThanks,\nAlex"
    ),
    "Technical — sync error": (
        "Subject: Sync keeps failing\n\nHi, Hiver Shared Inbox keeps throwing ERR_SYNC_409 "
        "when I try to sync my inbox. Started 4 days ago. Ticket TCK-5521.\n\nThanks,\nPriya"
    ),
    "Complaint — repeated contact": (
        "Subject: Still no resolution\n\nThis is the third time I'm writing about ticket "
        "TCK-8842 with no real resolution in 6 days. I'm considering cancelling.\n\nGrace"
    ),
    "General — pricing question": (
        "Subject: Trial and integrations\n\nDoes Hiver offer a free trial, and does it "
        "integrate with Slack? Evaluating a few tools this week.\n\nThanks,\nOmar"
    ),
}


def render_compose_page() -> None:
    st.markdown(
        """
        <div class="hv-hero">
            <h1 style="margin-bottom:0.3rem;">Suggested Reply Generator</h1>
            <p style="color:#b8b8b8; font-size:1.02rem; max-width:720px;">
            Paste an incoming customer email. The system retrieves similar past tickets and
            relevant policy facts, drafts a grounded reply, fact-checks it against that
            retrieved context, and self-corrects automatically if it detects an unsupported
            claim — before you ever see it.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not SETTINGS.api_key_configured:
        st.error(
            "No OpenAI API key configured. Copy `.env.example` to `.env` and set "
            "`OPENAI_API_KEY` (or `OPEN_AI_API_KEY`), then restart the app."
        )
        return

    col_input, col_side = st.columns([2.1, 1])

    with col_input:
        sample_choice = st.selectbox("Load a sample ticket (optional)", ["— none —"] + list(SAMPLE_EMAILS.keys()))
        default_text = SAMPLE_EMAILS.get(sample_choice, "")
        incoming_email = st.text_area(
            "Incoming customer email",
            value=default_text,
            height=220,
            placeholder="Paste the customer's email here...",
        )
        agent_name = st.text_input("Sign the reply as (agent name)", value="Aditi")
        generate_clicked = st.button("Generate Suggested Reply →", type="primary")

    with col_side:
        st.markdown(
            f"""
            <div class="hv-card hv-card-tight">
            <b>Pipeline</b>
            <ol style="padding-left:1.1rem; color:#b8b8b8; font-size:0.88rem; line-height:1.7;">
                <li>Embed &amp; retrieve top {SETTINGS.retrieval_top_k} similar past tickets + policy facts</li>
                <li>Draft reply grounded only in retrieved context</li>
                <li>Deterministic entity check + LLM groundedness judge</li>
                <li>Auto self-correct on failure (up to {SETTINGS.hallucination_max_retries} retries)</li>
                <li>5-dimension accuracy scorecard</li>
            </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not generate_clicked:
        return
    if not incoming_email.strip():
        st.warning("Enter an incoming email first.")
        return

    index = cached_index()

    with st.spinner("Retrieving context, drafting, and fact-checking the reply..."):
        generation, hallucination_report, needs_review = generate_with_guardrail(
            incoming_email, agent_name=agent_name or "Support", index=index
        )
        result = evaluate_response(
            email_id="live-compose",
            incoming_email=incoming_email,
            reply_text=generation.reply_text,
            hallucination=hallucination_report,
        )

    st.session_state["last_generation"] = generation
    st.session_state["last_result"] = result
    st.session_state["last_needs_review"] = needs_review

    render_generation_result(generation, result, needs_review)


def render_generation_result(generation, result, needs_review: bool) -> None:
    st.markdown("<br/>", unsafe_allow_html=True)

    if needs_review:
        st.markdown(
            badge("⚠ NEEDS HUMAN REVIEW — automatic fact-check could not be satisfied after retries", "red"),
            unsafe_allow_html=True,
        )
        st.markdown("<br/>", unsafe_allow_html=True)

    reply_col, score_col = st.columns([1.6, 1])

    with reply_col:
        st.subheader("Suggested reply")
        if generation.attempts > 1:
            st.caption(f"↻ Self-corrected {generation.attempts - 1} time(s) before passing the fact-check.")
        st.markdown(f'<div class="hv-reply-body">{generation.reply_text}</div>', unsafe_allow_html=True)

        if generation.citations:
            chips = " ".join(badge(f"cites {c}", "gold") for c in generation.citations)
            st.markdown(f"<div style='margin-top:0.6rem;'>{chips}</div>", unsafe_allow_html=True)

        with st.expander("Show retrieved context used for grounding"):
            st.markdown("**Similar past tickets**")
            for record, score in generation.retrieval.email_matches:
                st.markdown(f"`similarity {score:.2f}` · **{record.category}** · {record.subject}")
                st.caption(record.sent_reply[:220] + ("…" if len(record.sent_reply) > 220 else ""))
            st.markdown("**Policy facts**")
            for fact, score in generation.retrieval.policy_matches:
                st.markdown(f"`similarity {score:.2f}` · **[{fact.id}]** {fact.topic}")
                st.caption(fact.statement)

        with st.expander("Show full prompt sent to the model"):
            st.code(generation.prompt_used, language="text")

    with score_col:
        verdict_text, verdict_kind = VERDICT_BADGE[result.hallucination.verdict]
        label_text, label_kind = LABEL_BADGE[result.label]

        st.markdown(
            kpi("Composite accuracy score", f"{result.composite_score:.2f}", "= groundedness × quality"),
            unsafe_allow_html=True,
        )
        st.markdown("<br/>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(badge(label_text, label_kind), unsafe_allow_html=True)
        with c2:
            st.markdown(badge(verdict_text, verdict_kind), unsafe_allow_html=True)

        st.markdown("<br/>", unsafe_allow_html=True)
        st.plotly_chart(rubric_radar_chart(result), use_container_width=True, config={"displayModeBar": False})

        if result.hallucination.unsupported_entities or result.hallucination.unsupported_claims:
            st.markdown("**Flagged during fact-check**")
            for e in result.hallucination.unsupported_entities:
                st.markdown(f"- 🔴 unsupported value: `{e}`")
            for c in result.hallucination.unsupported_claims:
                st.markdown(f"- 🟠 unsupported claim: _{c}_")
        else:
            st.caption("No unsupported entities or claims detected.")

        st.caption(result.hallucination.judge_reasoning)


def rubric_radar_chart(result) -> go.Figure:
    categories = ["Relevance", "Completeness", "Actionability", "Tone", "Groundedness"]
    values = [
        result.rubric.relevance / 5.0,
        result.rubric.completeness / 5.0,
        result.rubric.actionability / 5.0,
        result.rubric.tone / 5.0,
        result.hallucination.groundedness_score,
    ]
    values_closed = values + [values[0]]
    categories_closed = categories + [categories[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(245,197,24,0.18)",
            line=dict(color="#F5C518", width=2),
            name="score",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor="#2a2a2a"),
            angularaxis=dict(gridcolor="#2a2a2a", color="#D4D4D4"),
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=30, t=20, b=20),
        height=280,
        font=dict(color="#D4D4D4"),
    )
    return fig


# --------------------------------------------------------------------------------------
# Page: Dataset Explorer
# --------------------------------------------------------------------------------------

def render_dataset_page() -> None:
    st.title("Dataset Explorer")
    st.caption(
        "The RAG corpus, policy knowledge base, and hand-labeled calibration set this "
        "system is grounded in and validated against. See README for full provenance."
    )

    tab1, tab2, tab3 = st.tabs(["Past tickets (RAG corpus)", "Policy knowledge base", "Gold calibration set"])

    with tab1:
        records = cached_email_records()
        df = pd.DataFrame(
            [
                {
                    "id": r.id,
                    "category": r.category,
                    "sentiment": r.sentiment,
                    "subject": r.subject,
                    "customer": r.customer_name,
                    "agent": r.agent_name,
                }
                for r in records
            ]
        )
        st.markdown(kpi("Total tickets", str(len(df)), "synthetic, templated, reproducible"), unsafe_allow_html=True)
        st.markdown("<br/>", unsafe_allow_html=True)

        cats = st.multiselect("Filter by category", sorted(df["category"].unique()), default=[])
        filtered = df[df["category"].isin(cats)] if cats else df
        st.dataframe(filtered, use_container_width=True, height=320)

        cat_counts = df["category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]
        fig = go.Figure(go.Bar(x=cat_counts["category"], y=cat_counts["count"], marker_color="#F5C518"))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#D4D4D4"), height=320, margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown("**Inspect a ticket**")
        chosen_id = st.selectbox("Ticket ID", df["id"].tolist())
        chosen = next(r for r in records if r.id == chosen_id)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Incoming email**")
            st.markdown(f'<div class="hv-reply-body">{chosen.incoming_email}</div>', unsafe_allow_html=True)
        with c2:
            st.markdown("**Reply that was actually sent**")
            st.markdown(f'<div class="hv-reply-body">{chosen.sent_reply}</div>', unsafe_allow_html=True)

    with tab2:
        facts = cached_policy_facts()
        st.markdown(kpi("Policy facts", str(len(facts)), "the only facts the generator may cite"), unsafe_allow_html=True)
        st.markdown("<br/>", unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame([{"id": f.id, "topic": f.topic, "statement": f.statement} for f in facts]),
            use_container_width=True,
            height=460,
        )

    with tab3:
        gold_path = DATA_DIR / "gold_eval_set.jsonl"
        if gold_path.exists():
            rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            gdf = pd.DataFrame(
                [
                    {
                        "id": r["id"],
                        "category": r["category"],
                        "quality_tier": r["quality_tier"],
                        "human_score": r["human_score"],
                    }
                    for r in rows
                ]
            )
            st.markdown(
                kpi("Gold examples", str(len(gdf)), "hand-labeled, spans excellent → hallucinated → rude"),
                unsafe_allow_html=True,
            )
            st.markdown("<br/>", unsafe_allow_html=True)
            st.dataframe(gdf, use_container_width=True, height=320)
            st.caption(
                "Used exclusively to validate the evaluator (src/calibration.py) — never used as "
                "retrieval/generation context, to avoid leaking held-out labels into the pipeline."
            )


# --------------------------------------------------------------------------------------
# Page: Evaluation Report
# --------------------------------------------------------------------------------------

def render_evaluation_page() -> None:
    st.title("Evaluation Report")
    st.caption("Overall system score across a held-out sample, plus validation that the metric tracks human judgment.")

    system_report = load_json_report(REPORTS_DIR / "system_report.json")
    calibration_report = load_json_report(REPORTS_DIR / "calibration_report.json")

    st.subheader("Overall system score")
    if system_report is None:
        st.info("No system report yet. Run `python -m scripts.evaluate_all --n 20` to generate one.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(kpi("Overall score", f"{system_report['overall_score']:.2f}", f"n={system_report['n']} tickets"), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi("Median score", f"{system_report['median_score']:.2f}"), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi("Hallucination rate", f"{system_report['hallucination_rate']*100:.0f}%", "risky + hallucinated"), unsafe_allow_html=True)
        with c4:
            sim = system_report.get("mean_semantic_similarity")
            st.markdown(kpi("Mean similarity to actual reply", f"{sim:.2f}" if sim is not None else "—"), unsafe_allow_html=True)

        st.markdown("<br/>", unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Label distribution**")
            dist = system_report["label_distribution"]
            fig = go.Figure(go.Bar(
                x=list(dist.keys()), y=list(dist.values()),
                marker_color=["#4ADE80" if k == "excellent" else "#F5C518" if k == "good" else "#F59E0B" if k == "needs_review" else "#F87171" for k in dist.keys()],
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#D4D4D4"), height=300, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with col_b:
            st.markdown("**Mean score by category**")
            by_cat = system_report["mean_score_by_category"]
            fig = go.Figure(go.Bar(x=list(by_cat.keys()), y=list(by_cat.values()), marker_color="#F5C518"))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#D4D4D4"), height=300, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with st.expander("Per-response scores (raw)"):
            per_resp = pd.DataFrame(
                [
                    {
                        "id": r["email_id"],
                        "composite": r["composite_score"],
                        "label": r["label"],
                        "groundedness": r["hallucination"]["groundedness_score"],
                        "verdict": r["hallucination"]["verdict"],
                        "semantic_sim": r["semantic_similarity"],
                    }
                    for r in system_report["per_response"]
                ]
            )
            st.dataframe(per_resp, use_container_width=True, height=320)

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.subheader("Metric validation (calibration against hand-labeled examples)")
    st.caption(
        "How do we know the automated score means anything? We hand-labeled 20 (email, reply) "
        "pairs spanning excellent → hallucinated → rude → off-topic and checked whether the "
        "automated score agrees. See data/build_gold_set.py and src/calibration.py."
    )

    if calibration_report is None:
        st.info("No calibration report yet. Run `python -m src.calibration` to generate one.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(kpi("Pearson correlation", f"{calibration_report['pearson_r']:.2f}", "vs. human score"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi("Spearman correlation", f"{calibration_report['spearman_r']:.2f}", "rank agreement"), unsafe_allow_html=True)
    with c3:
        rec = calibration_report.get("hallucination_recall")
        st.markdown(kpi("Hallucination recall", f"{rec*100:.0f}%" if rec is not None else "—", "of hand-labeled hallucinations caught"), unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.markdown("**Human score vs. automated score**")
        rows = calibration_report["rows"]
        rdf = pd.DataFrame(rows)
        fig = go.Figure()
        tier_colors = {
            "excellent": "#4ADE80", "good": "#8BE28B", "hallucinated": "#F87171",
            "poor": "#F87171", "rude": "#F59E0B", "off_topic": "#F59E0B", "incomplete": "#F59E0B",
        }
        for tier, group in rdf.groupby("quality_tier"):
            fig.add_trace(go.Scatter(
                x=group["human_score"], y=group["auto_composite_score"], mode="markers",
                marker=dict(size=11, color=tier_colors.get(tier, "#F5C518")),
                name=tier, text=group["id"],
            ))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#555", dash="dash"), showlegend=False))
        fig.update_layout(
            xaxis_title="Human score", yaxis_title="Automated composite score",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#D4D4D4"),
            height=380, legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with col_b:
        st.markdown("**Mean automated score by human-labeled tier**")
        tier_means = calibration_report["mean_composite_by_tier"]
        order = sorted(tier_means.items(), key=lambda kv: kv[1], reverse=True)
        fig = go.Figure(go.Bar(
            x=[v for _, v in order], y=[k for k, _ in order], orientation="h",
            marker_color=[tier_colors.get(k, "#F5C518") for k, _ in order],
        ))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#D4D4D4"), height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# --------------------------------------------------------------------------------------
# Page: How It Works
# --------------------------------------------------------------------------------------

def render_how_it_works_page() -> None:
    st.title("How It Works")

    st.markdown("### Pipeline")
    cols = st.columns(5)
    steps = [
        ("1. Dataset", "120 synthetic support tickets + 16 policy facts + 20 hand-labeled calibration examples."),
        ("2. Retrieval", "Embed the incoming email, cosine-similarity search over past tickets & policy facts."),
        ("3. Generation", "LLM drafts a reply, grounded only in retrieved context, with mandatory citations."),
        ("4. Guardrail", "Deterministic entity check + LLM judge verify every claim; auto-retries on failure."),
        ("5. Scoring", "5-dimension rubric, safety-gated composite score, per-response + system-wide report."),
    ]
    for col, (title, desc) in zip(cols, steps):
        with col:
            st.markdown(f'<div class="hv-card hv-card-tight" style="height:190px;"><b>{title}</b><p style="font-size:0.83rem; margin-top:0.4rem;">{desc}</p></div>', unsafe_allow_html=True)

    st.markdown("### Why RAG + prompting, not fine-tuning")
    st.markdown(
        """
        <div class="hv-card">
        <ul style="font-size:0.94rem; line-height:1.8;">
        <li><b>Freshness</b>: new tickets influence suggestions immediately — no retraining loop.</li>
        <li><b>Traceability</b>: every fact the model uses is a specific retrieved snippet, which is
        exactly what the hallucination checker needs to verify claims against. A fine-tuned model
        bakes facts into opaque weights with no such trace.</li>
        <li><b>Trade-off accepted</b>: larger prompts (cost/latency) and quality bounded by retrieval
        quality — mitigated by the policy-fact corpus acting as a factual backstop independent of
        how good the email-similarity retrieval is for a given ticket.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Why the composite score is multiplicative, not a weighted sum")
    st.markdown(
        """
        <div class="hv-card">
        <p style="font-size:0.94rem;">
        <code>composite = groundedness_score × quality_score</code>, where
        <code>quality_score</code> is a weighted blend of relevance (0.35), completeness (0.25),
        actionability (0.20), and tone (0.20).
        </p>
        <p style="font-size:0.94rem;">
        Early testing with a flat weighted sum across all five dimensions showed the failure mode
        directly: a fluent, relevant, clearly-actionable reply that invented a feature launch date
        still scored ~0.8, because good scores on the other four dimensions "bought back" a bad
        groundedness score. That's backwards for a support tool — a confident fabrication is worse
        than an honest, clumsy answer, not "80% as good." Multiplying by groundedness means a fully
        hallucinated reply scores 0 regardless of how well-written it is, and every reply is capped by
        its own groundedness — it cannot average its way past a factual failure.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Two independent hallucination checks, not one")
    st.markdown(
        """
        <div class="hv-card">
        <p style="font-size:0.94rem;">
        <b>A. Deterministic entity check</b> (regex, no LLM) — extracts dollar amounts, day/hour
        counts, order/ticket IDs, dates from the reply and verifies each appears in the source
        material. Cannot itself hallucinate. Blind spot: only catches entities, not qualitative
        fabrications ("we'll upgrade you for free").
        </p>
        <p style="font-size:0.94rem;">
        <b>B. LLM-as-judge groundedness check</b> — a second model call identifies any claim not
        supported by the source material. Catches what the regex can't. Blind spot: it's an LLM
        checking an LLM, which is why it's validated independently (see Evaluation Report page) and
        never trusted alone — the deterministic check acts as a veto it cannot override.
        </p>
        <p style="font-size:0.94rem;">
        If either check fails, the generator automatically retries with the specific flagged issues
        fed back as hard constraints. If it still fails after retries, the reply is returned but
        flagged <code>needs_human_review</code> — never silently presented as safe.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Honest limitations")
    st.markdown(
        """
        <div class="hv-card">
        <ul style="font-size:0.94rem; line-height:1.8;">
        <li>The dataset is synthetic/templated, not real customer data (see README) — it guarantees
        category and entity coverage but won't capture every real-world phrasing quirk.</li>
        <li>The gold calibration set (n=20) is single-author labeled, not crowd-sourced — treated as
        a sanity/regression check, not a publishable psychometric validation.</li>
        <li>The LLM judge can itself be wrong; we mitigate with the independent deterministic check
        and by measuring judge-vs-human agreement rather than assuming it.</li>
        <li>Batch system evaluation uses leave-one-out retrieval (a ticket cannot retrieve its own
        historical reply) specifically to avoid inflating scores with data leakage.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> None:
    inject_css()
    page = render_sidebar()

    if page.startswith("✉️"):
        render_compose_page()
    elif page.startswith("📚"):
        render_dataset_page()
    elif page.startswith("📊"):
        render_evaluation_page()
    else:
        render_how_it_works_page()


if __name__ == "__main__":
    main()
