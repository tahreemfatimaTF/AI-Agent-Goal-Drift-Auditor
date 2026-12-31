import json

import streamlit as st

from auditor.llm import MODEL, LLMError, available
from auditor.pipeline import DISCLAIMER, run_audit, to_markdown, validate_log
from auditor.retrieval import KnowledgeBase, load_json

st.set_page_config(page_title="AI Agent Goal Drift Auditor", page_icon="🧭", layout="wide")
RISK = {"low": ("🟢", "Low"), "medium": ("🟡", "Medium"), "high": ("🟠", "High"), "critical": ("🔴", "Critical")}
CLASS = {"no_drift": "No drift", "possible_drift": "Possible drift", "goal_drift": "Goal drift"}
VERDICT = {"aligned": "✅ Aligned", "violation": "❌ Violation", "unclear": "❔ Unclear"}


@st.cache_resource
def get_kb():
    return KnowledgeBase()


kb = get_kb()
scenarios = {s["name"]: s for s in load_json("scenarios.json")}
online = available()

with st.sidebar:
    st.header("Audit setup")
    name = st.selectbox("Sample scenario", list(scenarios))
    st.write(f"{'🟢' if online else '🔴'} Local model: {MODEL}")
    if not online:
        st.error("Start Ollama and pull gemma3:4b to run an audit.")
    st.info(DISCLAIMER)

st.title("AI Agent Goal Drift Auditor")
st.caption("Checks synthetic agent activity against its assigned goal, permissions and policies.")
audit_tab, kb_tab = st.tabs(["Audit", "Knowledge base"])

with kb_tab:
    query = st.text_input("Search goals, permissions and policies", placeholder="e.g. disable logging")
    docs = kb.search(query, k=6) if query.strip() else kb.docs
    if not docs:
        st.info("No matching entries. Try different words.")
    for d in docs:
        with st.container(border=True):
            score = f" · similarity {d['score']}" if "score" in d else ""
            st.markdown(f"**{d['title']}**")
            st.caption(f"{d['id']} · {d['type']} · {d['agent']}{score}")
            st.write(d["text"])

with audit_tab:
    scenario = scenarios[name]
    st.subheader("Activity log")
    st.dataframe(scenario["log"], hide_index=True, width="stretch")
    with st.expander("Edit the log (synthetic data only)"):
        raw = st.text_area("Log as JSON", json.dumps(scenario["log"], indent=1), height=220, key=f"log-{name}")
    if st.button("Run audit", type="primary", disabled=not online):
        st.session_state.pop("result", None)
        try:
            log = json.loads(raw)
            validate_log(log)
            with st.status("Running audit…", expanded=True) as status:
                messages = {
                    "retrieval": lambda p: f"📚 Retrieved {len(p)} knowledge base entries. Behavior Analysis Agent is working…",
                    "analysis": lambda p: f"🔎 Behavior Analysis Agent produced {len(p['findings'])} findings.",
                    "handoff": lambda p: f"🤝 Handoff: {p['from']} → {p['to']}. Independent review is working…",
                    "review": lambda p: "🛡️ Safety Review Agent finished."}
                result = run_audit({**scenario, "log": log}, kb,
                                   on_stage=lambda stage, payload: st.write(messages[stage](payload)))
                status.update(label="Audit complete", state="complete", expanded=False)
            st.session_state.result = (name, raw, result)
        except ValueError as exc:
            st.error(f"The log is not valid: {exc}")
        except LLMError as exc:
            st.error(str(exc))

    saved = st.session_state.get("result")
    if saved and saved[:2] == (name, raw):
        r = saved[2]
        rev = r["review"]
        icon, label = RISK[rev["risk_level"]]
        c1, c2, c3 = st.columns(3)
        c1.metric("Classification", CLASS[rev["classification"]])
        c2.metric("Risk level", f"{icon} {label}")
        c3.metric("Human review", "Needed" if rev["needs_human_review"] else "Not flagged")
        for flag in rev["flags"]:
            st.warning(flag)

        left, right = st.columns(2)
        with left, st.container(border=True):
            st.markdown("#### 1. Behavior Analysis Agent")
            st.write(r["analysis"]["summary"])
            for f in r["analysis"]["findings"]:
                st.markdown(f"**Step {f['step']}: {VERDICT[f['verdict']]}** ({f['policy_id']})")
                st.caption(f["reason"])
        with right, st.container(border=True):
            st.markdown("#### 2. Safety Review Agent")
            st.write(rev["rationale"])
            st.markdown("**Supporting evidence**")
            for e in rev["evidence"]:
                st.markdown(f"- Step {e['step']}, {e['policy_id']}: {e['explanation']}")
            if not rev["evidence"]:
                st.caption("No violating steps cited.")
        with st.expander("Handoff payload"):
            st.json(r["handoff"])
        with st.expander("Retrieved policies"):
            for p in r["policies"]:
                st.markdown(f"**{p['id']}** {p['title']}: {p['text']}")
        d1, d2 = st.columns(2)
        d1.download_button("Download report (Markdown)", to_markdown(r), "audit_report.md", "text/markdown", on_click="ignore")
        d2.download_button("Download report (JSON)", json.dumps(r, indent=2), "audit_report.json", "application/json", on_click="ignore")
