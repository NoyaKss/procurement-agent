"""Streamlit app for the procurement-control agent (three-way match).

    streamlit run app.py

Locally the API keys come from .env. On Streamlit Community Cloud they come from
the app's Secrets (same names as in .env.example). Keys are never shown in the UI.
"""
import json
import os
import sqlite3

import pandas as pd
import streamlit as st

st.set_page_config(page_title="סוכן בקרת רכש", page_icon="🧾", layout="wide")

# On Streamlit Cloud: copy Secrets into environment variables before agent.py reads them.
try:
    for k, v in st.secrets.items():
        os.environ.setdefault(k, str(v))
except Exception:
    pass  # no secrets file locally; .env is used instead

import tools  # noqa: E402
from agent import PROVIDERS, Agent  # noqa: E402

MODELS = {"gemini": "Gemini 3.5 Flash-Lite (Google AI Studio)",
          "groq": "gpt-oss-120b (Groq)"}
EXAMPLES = [  # (short button label, full question)
    ("INV-9055: מה לעשות?", "מה לעשות עם חשבונית INV-9055?"),
    ("INV-9119: לאשר?", "האם לאשר את חשבונית INV-9119?"),
    ("חסומות של Nordfilm", "כמה חשבוניות חסומות יש לספק Nordfilm, ומה הבעיות בהן?"),
    ("חסומות בינואר 2025", "הראה לי את החשבוניות החסומות מינואר 2025"),
    ("INV-9011: בדוק ורשום", "בדוק את חשבונית INV-9011 ורשום את ההחלטה"),
]
ISSUE_HE = {"price_above_po": "מחיר מעל ההזמנה", "qty_above_received": "כמות מעל מה שנקלט",
            "duplicate": "חשבונית כפולה", "no_receipt": "אין קליטה במחסן",
            "po_not_found": "הזמנה לא קיימת", "supplier_name_variant": "שם ספק שונה (לא חוסם)"}
DECISION_HE = {"approve": "לאשר", "hold": "לעכב", "reject": "לדחות"}
TOOL_HE = {"search_invoices": "חיפוש חשבוניות", "match_invoice": "התאמה משולשת",
           "get_messages": "שליפת הודעות", "record_decision": "רישום החלטה"}

st.markdown("""<style>
.stApp, [data-testid="stSidebar"], .stChatMessage, .stMarkdown, .stAlert, textarea, input
  { direction: rtl; text-align: right; }
code, pre, [data-testid="stJson"] { direction: ltr; text-align: left; }
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("chat", [])        # [{"role", "content", "steps", "error"}]
ss.setdefault("pending", None)   # record_decision waiting for "אשר"
ss.setdefault("requests", 0)
ss.setdefault("queued", None)


def get_agent(provider):
    """One agent per session; switching model keeps the conversation."""
    a = ss.get("agent")
    if a is None or a.provider != provider:
        new = Agent(provider)
        if a is not None:
            new.history = a.history
        ss.agent = new
    return ss.agent


def new_conversation():
    ss.chat, ss.pending = [], None
    if ss.get("agent"):
        ss.agent.new_conversation()


# ---------- sidebar ----------
with st.sidebar:
    st.header("הגדרות")
    available = [p for p in MODELS if os.getenv(PROVIDERS[p]["key"])]
    if not available:
        st.error("לא נמצא מפתח API. הוסיפו GEMINI_API_KEY או GROQ_API_KEY לקובץ .env או ל-Secrets.")
        st.stop()
    provider = st.selectbox("מודל", available, format_func=MODELS.get)
    if st.button("🆕 שיחה חדשה", width="stretch"):
        new_conversation()
        st.rerun()
    st.caption(f"בקשות למודל בשיחה הזו: {ss.requests}")
    st.divider()
    with st.expander("החלטות שנרשמו"):
        with sqlite3.connect(tools.DB) as con:
            dec = pd.read_sql("SELECT inv_id AS 'חשבונית', decision AS 'החלטה', reason AS 'נימוק' "
                              "FROM decisions ORDER BY rowid DESC LIMIT 20", con)
        if len(dec):
            st.dataframe(dec, hide_index=True)
        else:
            st.caption("עוד לא נרשמו החלטות.")
    st.caption("כל הנתונים סינתטיים. ההמלצה היא של הסוכן, וההחלטה הסופית של המשתמש/ת.")

# ---------- header ----------
st.title("🧾 סוכן בקרת רכש")
st.write("בודק חשבוניות ספקים מול הזמנת הרכש ומה שנקלט במחסן, קורא את המיילים וההערות, "
         "וממליץ לאשר, לעכב או לדחות.")

st.caption("שאלות לדוגמה:")
cols = st.columns(len(EXAMPLES))
for col, (label, q) in zip(cols, EXAMPLES):
    if col.button(label, help=q, width="stretch"):
        ss.queued = q


# ---------- rendering ----------
def show_table(step):
    """Results as a table: invoice lists, or the three documents side by side."""
    r = step["result"]
    if not isinstance(r, dict) or "error" in r:
        return
    if step["tool"] == "search_invoices" and r.get("invoices"):
        df = pd.DataFrame(r["invoices"])
        df["issues"] = df["issues"].apply(lambda x: ", ".join(ISSUE_HE.get(i, i) for i in x))
        df = df.rename(columns={"inv_id": "חשבונית", "supplier_id": "ספק", "inv_date": "תאריך",
                                "amount": "סכום", "currency": "מטבע", "status": "סטטוס", "issues": "בעיות"})
        st.caption(f"{r['count']} חשבוניות" + (" (מוצגות הראשונות)" if r.get("truncated") else ""))
        st.dataframe(df, hide_index=True, width="stretch")
    elif step["tool"] == "match_invoice":
        inv, po, gr = r.get("invoice") or {}, r.get("purchase_order") or {}, r.get("goods_receipt") or {}
        def cell(v):
            return "—" if v is None or v == "" else str(v)
        st.dataframe(pd.DataFrame({
            "שדה": ["מק\"ט", "כמות", "מחיר ליחידה", "תאריך"],
            "הזמנת רכש": [cell(po.get(k)) for k in ("sku", "qty_ordered", "unit_price", "po_date")],
            "קליטה במחסן": [cell(gr.get("sku")), cell(gr.get("qty_received")), "—", cell(gr.get("gr_date"))],
            "חשבונית": [cell(inv.get(k)) for k in ("sku", "qty_billed", "unit_price", "inv_date")],
        }), hide_index=True, width="stretch")
        issues = r.get("issues") or []
        status = "✅ תואמת" if r.get("status") == "matched" else "⛔ חסומה"
        st.caption(f"{r['inv_id']}: {status}" + (" | " + ", ".join(ISSUE_HE.get(i["type"], i["type"])
                                                                     for i in issues) if issues else ""))


def show_steps(steps):
    for s in steps:
        with st.expander(f"🔧 {TOOL_HE.get(s['tool'], s['tool'])} ({s['tool']})"):
            st.markdown("**ארגומנטים:**")
            try:
                st.json(json.loads(s["args"] or "{}"))
            except json.JSONDecodeError:
                st.code(s["args"])
            st.markdown("**מה הכלי החזיר:**")
            st.json(s["result"], expanded=False)
    for s in steps:
        show_table(s)


for m in ss.chat:
    with st.chat_message(m["role"]):
        if m.get("error"):
            st.error(m["error"])
        else:
            st.markdown(m["content"])
        show_steps(m.get("steps", []))

# ---------- ask ----------
question = st.chat_input("שאלו על חשבונית, ספק או תקופה...") or ss.queued
ss.queued = None
if question:
    ss.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            agent = get_agent(provider)
        except Exception as e:
            st.error(str(e))
            st.stop()
        with st.status("הסוכן בודק...", expanded=True) as status:
            res = agent.ask(question, on_step=lambda s: status.write(
                f"🔧 {TOOL_HE.get(s['tool'], s['tool'])}: `{s['args']}`"))
            status.update(label="הבדיקה הסתיימה" if not res.error else "הבדיקה נכשלה",
                          state="complete" if not res.error else "error", expanded=False)
        ss.requests += res.requests
        ss.chat.append({"role": "assistant", "content": res.answer, "steps": res.steps, "error": res.error})
        if res.pending:
            ss.pending = res.pending
    st.rerun()

# ---------- confirm before writing ----------
if ss.pending:
    p = ss.pending
    with st.container(border=True):
        st.warning(f"הסוכן מבקש לרשום החלטה: **{DECISION_HE.get(p['decision'], p['decision'])}** "
                   f"עבור **{p['inv_id']}**.\n\nנימוק: {p['reason']}\n\nשום דבר עוד לא נשמר.")
        c1, c2 = st.columns(2)
        if c1.button("✅ אשר", type="primary", width="stretch"):
            out = tools.record_decision(p["inv_id"], p["decision"], p["reason"], user_confirmed=True)
            msg = (f"✅ ההחלטה נשמרה: {p['inv_id']} → {DECISION_HE.get(p['decision'])}." if out.get("ok")
                   else f"לא הצלחתי לשמור: {out.get('error')}")
            ss.chat.append({"role": "assistant", "content": msg, "steps": [
                {"tool": "record_decision", "args": json.dumps(p, ensure_ascii=False), "result": out}]})
            ss.pending = None
            st.rerun()
        if c2.button("✖️ בטל", width="stretch"):
            ss.chat.append({"role": "assistant", "content": "ההחלטה לא נשמרה."})
            ss.pending = None
            st.rerun()
