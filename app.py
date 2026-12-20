import os
import re
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IdeaOS — VC Idea Evaluator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

WEIGHTS = {
    "pain_urgency": 0.20,
    "founder_fit_moat": 0.20,
    "market_wedge": 0.15,
    "distribution_cac": 0.15,
    "tech_speed": 0.15,
    "risk_safety": 0.15,
}

SAMPLE_IDEAS = [
    {
        "title": "VoiceScreen PK",
        "pitch": "Browser-based 10-minute AI voice screening interview SaaS for high-volume hiring in Pakistan (call centers, retail, engineering grads). Scores English/Urdu communication and technical fit automatically.",
    },
    {
        "title": "TurboGuard Diagnostics",
        "pitch": "AI-assisted 4-20 mA industrial instrumentation and rotating-equipment fault diagnostic dashboard that helps plant engineers isolate sensor drift vs. actuator failure in seconds.",
    },
    {
        "title": "CareerPulse Blog & Toolset",
        "pitch": "Content + micro-SaaS platform combining career guides, salary calculators, and PSX dividend/compounding trackers aimed at university students and fresh graduates.",
    },
]


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class CriteriaScores(BaseModel):
    pain_urgency: int = Field(ge=0, le=100)
    founder_fit_moat: int = Field(ge=0, le=100)
    market_wedge: int = Field(ge=0, le=100)
    distribution_cac: int = Field(ge=0, le=100)
    tech_speed: int = Field(ge=0, le=100)
    risk_safety: int = Field(ge=0, le=100)


class IdeaEvaluation(BaseModel):
    title: str
    one_liner: str
    scores: CriteriaScores
    weighted_total: float = 0.0
    red_flags: List[str] = Field(default_factory=list)
    kill_switch_triggered: bool = False
    kill_switch_reason: Optional[str] = None
    verdict: str = "Explore"
    wedge_icp: str = ""
    thesis: str = ""
    bear_case: str = ""
    validation_sprint: Dict[str, str] = Field(default_factory=dict)
    falsification_metric: str = ""


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def compute_weighted_score(scores: CriteriaScores) -> float:
    total = (
        scores.pain_urgency * WEIGHTS["pain_urgency"]
        + scores.founder_fit_moat * WEIGHTS["founder_fit_moat"]
        + scores.market_wedge * WEIGHTS["market_wedge"]
        + scores.distribution_cac * WEIGHTS["distribution_cac"]
        + scores.tech_speed * WEIGHTS["tech_speed"]
        + scores.risk_safety * WEIGHTS["risk_safety"]
    )
    return round(total, 1)


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def get_secret(key: str) -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, "").strip()


def fetch_groq_models(api_key: str) -> List[str]:
    headers = {"Authorization": f"Bearer {api_key}"}
    resp = requests.get(f"{GROQ_BASE_URL}/models", headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json().get("data", [])
    models = sorted(
        [
            m["id"]
            for m in data
            if isinstance(m, dict)
            and m.get("id")
            and "whisper" not in m["id"].lower()
            and "tts" not in m["id"].lower()
        ]
    )
    return models or DEFAULT_GROQ_MODELS


def call_groq_chat(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    json_mode: bool = True,
    max_retries: int = 3,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    last_err = None
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            resp = requests.post(
                f"{GROQ_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=45,
            )
            latency = round(time.time() - t0, 2)
            if resp.status_code == 429:
                wait = 2 ** (attempt + 1)
                st.warning(f"Groq rate limit (429). Retrying in {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            return {
                "content": content,
                "latency_s": latency,
                "total_tokens": usage.get("total_tokens", 0),
                "model": model,
            }
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Groq API failed after {max_retries} attempts: {last_err}")


def mock_evaluate_idea(idea: Dict[str, str], founder_profile: Dict[str, str]) -> IdeaEvaluation:
    title = idea["title"]
    seed = sum(ord(c) for c in title)
    scores = CriteriaScores(
        pain_urgency=72 + (seed % 22),
        founder_fit_moat=65 + ((seed * 3) % 28),
        market_wedge=68 + ((seed * 7) % 24),
        distribution_cac=62 + ((seed * 5) % 26),
        tech_speed=74 + ((seed * 2) % 20),
        risk_safety=70 + ((seed * 11) % 22),
    )
    total = compute_weighted_score(scores)
    return IdeaEvaluation(
        title=title,
        one_liner=idea["pitch"][:120],
        scores=scores,
        weighted_total=total,
        red_flags=["[Demo Mode] Validate willingness-to-pay with 10 paying pilots."],
        kill_switch_triggered=False,
        verdict="Strong Bet" if total >= 80 else "Validate Wedge",
        wedge_icp=founder_profile.get("market", "B2B mid-market buyers"),
        thesis=f"{title} targets a clear operational bottleneck with fast MVP velocity and strong founder alignment.",
        bear_case="Incumbents or manual spreadsheet workflows may create switching friction if ROI is not proven inside 30 days.",
        validation_sprint={
            "Day 1-30": "Interview 15 ICP buyers and secure 3 LOIs or paid design-partner commitments.",
            "Day 31-60": "Ship narrow single-workflow MVP and run weekly usage & accuracy reviews.",
            "Day 61-90": "Convert at least 2 pilots to recurring paid contracts and measure CAC payback.",
        },
        falsification_metric="Fails if fewer than 20% of interviewed ICPs agree to a 14-day paid or data-connected pilot.",
    )


def evaluate_idea_with_llm(
    api_key: str,
    model: str,
    idea: Dict[str, str],
    founder_profile: Dict[str, str],
    interrogation_notes: str,
) -> tuple[IdeaEvaluation, Dict[str, Any]]:
    system_prompt = (
        "You are a Principal Venture Capitalist and Institutional Business Analyst. "
        "Evaluate the startup idea rigorously against the founder's profile and constraints. "
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "title": "string",\n'
        '  "one_liner": "string",\n'
        '  "scores": {\n'
        '    "pain_urgency": 0-100,\n'
        '    "founder_fit_moat": 0-100,\n'
        '    "market_wedge": 0-100,\n'
        '    "distribution_cac": 0-100,\n'
        '    "tech_speed": 0-100,\n'
        '    "risk_safety": 0-100\n'
        "  },\n"
        '  "red_flags": ["string"],\n'
        '  "kill_switch_triggered": false,\n'
        '  "kill_switch_reason": null,\n'
        '  "verdict": "Strong Bet | Validate Wedge | Pivot | Pass",\n'
        '  "wedge_icp": "string",\n'
        '  "thesis": "string",\n'
        '  "bear_case": "string",\n'
        '  "validation_sprint": {"Day 1-30": "...", "Day 31-60": "...", "Day 61-90": "..."},\n'
        '  "falsification_metric": "string"\n'
        "}"
    )
    user_prompt = (
        f"FOUNDER PROFILE:\n{json.dumps(founder_profile, indent=2)}\n\n"
        f"INTERROGATION ANSWERS:\n{interrogation_notes or 'None provided.'}\n\n"
        f"STARTUP IDEA:\nTitle: {idea['title']}\nPitch: {idea['pitch']}"
    )
    res = call_groq_chat(api_key, model, system_prompt, user_prompt, temperature=0.2, json_mode=True)
    raw = extract_json_object(res["content"])
    ev = IdeaEvaluation(**raw)
    ev.weighted_total = compute_weighted_score(ev.scores)
    return ev, res


def generate_memo_markdown(ev: IdeaEvaluation, founder_profile: Dict[str, str]) -> str:
    sprint_lines = "\n".join([f"- **{k}:** {v}" for k, v in ev.validation_sprint.items()])
    flags = "\n".join([f"- {f}" for f in ev.red_flags]) or "- None flagged"
    return f"""# IdeaOS Partner Investment Memo: {ev.title}

**Verdict:** {ev.verdict}  
**Composite Score:** {ev.weighted_total} / 100  
**Kill-Switch Triggered:** {"Yes — " + str(ev.kill_switch_reason) if ev.kill_switch_triggered else "No"}

## Executive Thesis
{ev.thesis}

## Wedge ICP & Market Context
- **Target ICP:** {ev.wedge_icp}
- **Founder Market Focus:** {founder_profile.get("market", "N/A")}

## Weighted Score Breakdown
| Criterion | Weight | Score |
|---|---|---|
| Pain Urgency & WTP | 20% | {ev.scores.pain_urgency} |
| Founder-Market Fit & Moat | 20% | {ev.scores.founder_fit_moat} |
| Market Size & Wedge Realism | 15% | {ev.scores.market_wedge} |
| Distribution & CAC Efficiency | 15% | {ev.scores.distribution_cac} |
| Tech Feasibility & Speed | 15% | {ev.scores.tech_speed} |
| Risk Safety (lower risk = higher) | 15% | {ev.scores.risk_safety} |

## Bear Case / Pre-Mortem
{ev.bear_case}

## Red Flags
{flags}

## 30-60-90 Day Validation Sprint
{sprint_lines}

## Falsification Metric
{ev.falsification_metric}
"""


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🧠 IdeaOS")
    st.caption("VC Startup Idea Evaluation Engine")

    demo_mode = st.toggle("Demo / Offline Mock Mode", value=False, help="Inspect UI and scoring math without spending API calls.")
    secret_groq = get_secret("GROQ_API_KEY")
    api_key = st.text_input(
        "Groq API Key (free tier)",
        value=secret_groq,
        type="password",
        placeholder="gsk_...",
        help="Read from st.secrets or enter here. Never logged or saved to disk.",
    )

    if "available_models" not in st.session_state:
        st.session_state.available_models = DEFAULT_GROQ_MODELS.copy()

    if st.button("🔄 Fetch Active Groq Models", use_container_width=True, disabled=not api_key or demo_mode):
        try:
            st.session_state.available_models = fetch_groq_models(api_key)
            st.success(f"Loaded {len(st.session_state.available_models)} models.")
        except Exception as e:
            st.error(f"Could not fetch models: {e}")

    selected_model = st.selectbox("Model", options=st.session_state.available_models, index=0)
    custom_model = st.text_input("Or custom model ID (optional)", placeholder="e.g. llama-3.3-70b-versatile")
    active_model = custom_model.strip() or selected_model

    st.divider()
    st.markdown("**Scoring Weights**")
    for k, w in WEIGHTS.items():
        st.caption(f"{k.replace('_', ' ').title()}: **{int(w*100)}%**")

    if st.session_state.get("telemetry"):
        st.divider()
        st.markdown("**Last Run Telemetry**")
        tel = st.session_state.telemetry
        st.caption(f"Calls: {tel['calls']} | Tokens: {tel['tokens']} | Avg Latency: {tel['avg_latency']}s")


# ---------------------------------------------------------------------------
# Main UI Tabs
# ---------------------------------------------------------------------------
st.title("IdeaOS — Venture Analyst & Idea Selector")
st.write("Stress-test multiple startup ideas against your real founder constraints and generate an IC Partner Memo for the winner.")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Founder Intake",
    "2. Ideas Input",
    "3. VC Scoring Matrix",
    "4. IC Memo & Export",
])

# --- TAB 1: FOUNDER INTAKE ---
with tab1:
    st.subheader("Founder Constraints & Unfair Advantages")
    c1, c2 = st.columns(2)
    with c1:
        expertise = st.text_area(
            "Domain Expertise & Unfair Advantages",
            value="Industrial engineering & turbomachinery, Python/Streamlit AI prototypes, emerging-market B2B insights.",
        )
        market = st.text_input("Target Market / Geography", value="Pakistan B2B & global remote SaaS")
    with c2:
        runway = st.text_input("Budget / Capital Constraint", value="Bootstrapped / low initial burn (< $500)")
        time_to_mvp = st.selectbox("Target Time to MVP", ["2 weeks", "4 weeks", "8 weeks", "3+ months"], index=1)
        risk_tolerance = st.select_slider("Risk Tolerance", options=["Low", "Moderate", "High"], value="Moderate")

    founder_profile = {
        "expertise": expertise,
        "market": market,
        "runway": runway,
        "time_to_mvp": time_to_mvp,
        "risk_tolerance": risk_tolerance,
    }
    st.session_state.founder_profile = founder_profile

    st.divider()
    st.subheader("VC Interrogation Mode (Optional)")
    st.caption("Let the AI ask 4 sharp questions before scoring to tighten your founder-market fit lens.")
    if st.button("Ask Me VC Interrogation Questions"):
        if demo_mode or not api_key:
            st.session_state.vc_questions = (
                "1. Which customer segment can you physically reach or email this week without paid ads?\n"
                "2. What recurring pain are they already paying money or staff hours to solve?\n"
                "3. What is your minimum proof-of-value that gets a paid pilot inside 30 days?\n"
                "4. What would make you kill the #1 idea after 4 weeks?"
            )
        else:
            try:
                res = call_groq_chat(
                    api_key,
                    active_model,
                    "You are a blunt early-stage VC. Ask exactly 4 concise, sharp diagnostic questions tailored to the founder profile.",
                    json.dumps(founder_profile),
                    temperature=0.4,
                    json_mode=False,
                )
                st.session_state.vc_questions = res["content"]
            except Exception as e:
                st.error(f"Error generating questions: {e}")

    if st.session_state.get("vc_questions"):
        st.info(st.session_state.vc_questions)

    interrogation_notes = st.text_area(
        "Your Answers / Extra Context for the IC Panel",
        value=st.session_state.get("interrogation_notes", ""),
        height=100,
    )
    st.session_state.interrogation_notes = interrogation_notes


# --- TAB 2: IDEAS INPUT ---
with tab2:
    st.subheader("Candidate Startup Ideas")
    if st.button("Load Sample Ideas"):
        st.session_state.ideas_text = "\n\n".join(
            [f"{item['title']}: {item['pitch']}" for item in SAMPLE_IDEAS]
        )

    default_text = st.session_state.get(
        "ideas_text",
        "\n\n".join([f"{item['title']}: {item['pitch']}" for item in SAMPLE_IDEAS]),
    )
    ideas_raw = st.text_area(
        "Paste one idea per blank-line block (Format: `Title: Pitch`)",
        value=default_text,
        height=220,
    )
    st.session_state.ideas_text = ideas_raw

    uploaded = st.file_uploader("Or upload CSV (columns: `title`, `pitch`) / JSON", type=["csv", "json"])
    parsed_ideas: List[Dict[str, str]] = []
    if uploaded is not None:
        try:
            if uploaded.name.endswith(".csv"):
                df_up = pd.read_csv(uploaded)
                for _, row in df_up.iterrows():
                    parsed_ideas.append({"title": str(row["title"]), "pitch": str(row["pitch"])})
            else:
                data_up = json.load(uploaded)
                for item in data_up:
                    parsed_ideas.append({"title": str(item["title"]), "pitch": str(item["pitch"])})
            st.success(f"Loaded {len(parsed_ideas)} ideas from {uploaded.name}.")
        except Exception as e:
            st.error(f"Failed to parse uploaded file: {e}")
    else:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", ideas_raw.strip()) if b.strip()]
        for idx, b in enumerate(blocks, start=1):
            if ":" in b:
                t, p = b.split(":", 1)
                parsed_ideas.append({"title": t.strip(), "pitch": p.strip()})
            else:
                parsed_ideas.append({"title": f"Idea {idx}", "pitch": b})

    st.caption(f"Ready to evaluate **{len(parsed_ideas)}** idea(s).")
    if st.button("🚀 Run VC Evaluation Matrix", type="primary", use_container_width=True):
        if not parsed_ideas:
            st.warning("Add at least one idea first.")
        elif not demo_mode and not api_key:
            st.error("Enter a free Groq API key in the sidebar or enable Demo Mode.")
        else:
            results: List[IdeaEvaluation] = []
            total_tokens = 0
            latencies: List[float] = []
            progress = st.progress(0)
            status = st.empty()
            for i, idea in enumerate(parsed_ideas):
                status.info(f"Evaluating ({i+1}/{len(parsed_ideas)}): **{idea['title']}**...")
                try:
                    if demo_mode:
                        ev = mock_evaluate_idea(idea, founder_profile)
                        time.sleep(0.25)
                    else:
                        ev, meta = evaluate_idea_with_llm(
                            api_key, active_model, idea, founder_profile, interrogation_notes
                        )
                        total_tokens += meta["total_tokens"]
                        latencies.append(meta["latency_s"])
                    results.append(ev)
                except Exception as e:
                    st.error(f"Failed evaluating '{idea['title']}': {e}")
                progress.progress((i + 1) / len(parsed_ideas))

            results.sort(key=lambda x: x.weighted_total, reverse=True)
            st.session_state.evaluations = results
            st.session_state.telemetry = {
                "calls": len(results),
                "tokens": total_tokens,
                "avg_latency": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            }
            status.success("Evaluation complete! Open Tab 3 & Tab 4 to inspect rankings and the IC Memo.")


# --- TAB 3: SCORING MATRIX ---
with tab3:
    evals: List[IdeaEvaluation] = st.session_state.get("evaluations", [])
    if not evals:
        st.info("Run the VC Evaluation Matrix in Tab 2 to see rankings and charts.")
    else:
        rows = []
        for rank, ev in enumerate(evals, start=1):
            rows.append({
                "Rank": rank,
                "Idea": ev.title,
                "Composite": ev.weighted_total,
                "Verdict": ev.verdict,
                "Kill-Switch": "YES" if ev.kill_switch_triggered else "No",
                "Pain (20%)": ev.scores.pain_urgency,
                "Fit/Moat (20%)": ev.scores.founder_fit_moat,
                "Wedge (15%)": ev.scores.market_wedge,
                "CAC (15%)": ev.scores.distribution_cac,
                "Speed (15%)": ev.scores.tech_speed,
                "Risk Safety (15%)": ev.scores.risk_safety,
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_bar = px.bar(
                df, x="Idea", y="Composite", color="Verdict", text="Composite",
                title="Composite VC Score (0–100)",
            )
            fig_bar.update_layout(yaxis_range=[0, 100])
            st.plotly_chart(fig_bar, use_container_width=True)

        with c2:
            cats = ["Pain", "Fit/Moat", "Wedge", "CAC", "Speed", "Risk Safety"]
            fig_radar = go.Figure()
            for ev in evals[:4]:
                vals = [
                    ev.scores.pain_urgency,
                    ev.scores.founder_fit_moat,
                    ev.scores.market_wedge,
                    ev.scores.distribution_cac,
                    ev.scores.tech_speed,
                    ev.scores.risk_safety,
                ]
                fig_radar.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself", name=ev.title))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), title="Multi-Idea Comparison")
            st.plotly_chart(fig_radar, use_container_width=True)


# --- TAB 4: IC MEMO ---
with tab4:
    evals = st.session_state.get("evaluations", [])
    if not evals:
        st.info("No evaluation results yet. Run Tab 2 first.")
    else:
        titles = [f"#{i+1} {ev.title} ({ev.weighted_total})" for i, ev in enumerate(evals)]
        pick = st.selectbox("Select Idea for Partner Memo", options=range(len(evals)), format_func=lambda i: titles[i])
        chosen = evals[pick]
        memo_md = generate_memo_markdown(chosen, st.session_state.get("founder_profile", {}))
        st.markdown(memo_md)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "📥 Download IC Memo (.md)",
                data=memo_md,
                file_name=f"IdeaOS_Memo_{re.sub(r'[^a-zA-Z0-9]+', '_', chosen.title)}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "📥 Download Full Matrix (.json)",
                data=json.dumps([e.model_dump() for e in evals], indent=2),
                file_name="IdeaOS_Matrix.json",
                mime="application/json",
                use_container_width=True,
            )
