"""Streamlit app for the procurement-control agent (three-way match).

    streamlit run app.py

Locally the API keys come from .env. On Streamlit Community Cloud they come from
the app's Secrets (same names as in .env.example). Keys are never shown in the UI.
"""
import json
import os
import re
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

MODELS = {"gemini": "Gemini 3.5 Flash-Lite",  # short, so the full name fits in the sidebar
          "groq": "gpt-oss-120b (Groq)"}
EXAMPLES = [  # (card title, full question)
    ("🔎 חשבונית עם חריגה", "מה לעשות עם חשבונית INV-9055?"),
    ("✅ לאשר או לא?", "האם לאשר את חשבונית INV-9119?"),
    ("🏢 לפי ספק", "כמה חשבוניות חסומות יש לספק Nordfilm, ומה הבעיות בהן?"),
    ("📅 לפי תקופה", "הראה לי את החשבוניות החסומות מינואר 2025"),
    ("📝 בדיקה ורישום", "בדוק את חשבונית INV-9011 ורשום את ההחלטה"),
]
ISSUE_HE = {"price_above_po": "מחיר מעל ההזמנה", "qty_above_received": "כמות מעל מה שנקלט",
            "duplicate": "חשבונית כפולה", "no_receipt": "אין קליטה במחסן",
            "po_not_found": "הזמנה לא קיימת", "supplier_name_variant": "שם ספק שונה (לא חוסם)"}
DECISION_HE = {"approve": "לאשר", "hold": "לעכב", "reject": "לדחות"}
DECISION_BTN = {"approve": "✅ אשר", "hold": "⏸️ השהה", "reject": "⛔ דחה"}
TOOL_HE = {"search_invoices": "חיפוש חשבוניות", "match_invoice": "התאמה משולשת",
           "get_messages": "שליפת הודעות", "record_decision": "רישום החלטה"}
RED, YELLOW = "background-color: rgba(220, 53, 69, 0.25)", "background-color: rgba(255, 193, 7, 0.30)"
GREEN = "background-color: rgba(40, 167, 69, 0.20)"

CODES = {**ISSUE_HE, "matched": "תואמת", "blocked": "חסומה", "approve": "לאשר", "hold": "לעכב", "reject": "לדחות"}
LATIN = re.compile(r"[A-Za-z](?:[A-Za-z0-9_.\-/=]*[A-Za-z0-9])?(?: [A-Za-z0-9](?:[A-Za-z0-9_.\-/=]*[A-Za-z0-9])?)*")


def hebrew(text):
    """Make a Hebrew answer read well: tool codes such as `price_above_po` become Hebrew words, and every
    run of English is isolated (Unicode FSI ... PDI), so it never pulls the Hebrew around it."""
    for code, he in CODES.items():
        text = re.sub(rf"\s*\(`?{code}`?\)", "", text)       # "כפילות (duplicate)" -> "כפילות"
        text = re.sub(rf"`{code}`", he, text)                 # "`price_above_po`" -> "מחיר מעל ההזמנה"
    return LATIN.sub(lambda m: "\u2068" + m.group(0) + "\u2069", text)


st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Assistant:wght@400;600;700;800&family=Rubik:wght@500;600;700;800&display=swap');
html, body, .stApp, button, input, textarea, [data-testid="stMarkdownContainer"] { font-family: 'Assistant', sans-serif; }
h1, h2, h3, .hero h1, .sec-title, .kpi .num, [data-testid="stTabs"] button p { font-family: 'Rubik', 'Assistant', sans-serif !important; }
/* right to left page: when the sidebar is closed, clip its content instead of letting it spill over the page */
section[data-testid="stSidebar"] { overflow: hidden; }
.pick-hint { background: #e6f4f5; border: 1px solid #127c86; color: #0a2f3a; border-radius: 12px;
             padding: .55rem .9rem; margin: .3rem 0 .2rem; font-size: 1rem; }
html { font-size: 17px; }
.stApp { background: #f4f7f8; }
.stApp, [data-testid="stSidebar"], .stChatMessage, .stMarkdown, .stAlert, textarea, input,
[data-testid="stTooltipContent"], [data-baseweb="popover"] { direction: rtl; text-align: right; }
h1, h2, h3, h4 { text-align: right; }
/* Hebrew mixed with INV-xxxx: let each line choose its direction, so the words don't jump around */
/* everything Hebrew reads right to left; English pieces (INV-9055, tool names) are isolated inside it */
p, li, button p, label, summary, [data-testid="stCaptionContainer"], [data-testid="stExpander"] { direction: rtl; }
code { direction: ltr; unicode-bidi: isolate; }
pre, [data-testid="stJson"] { direction: ltr; text-align: left; }
.block-container { padding-top: 2.4rem; max-width: 1500px; }
[data-testid="stHeader"] { background: transparent; }

/* header band */
.hero { background: radial-gradient(circle at 15% 20%, #1b8f99 0%, transparent 45%),
                    linear-gradient(135deg, #0a2f3a 0%, #0f5b66 60%, #127c86 100%);
        color: #fff; border-radius: 20px; padding: 2rem 2rem 1.7rem; text-align: center;
        box-shadow: 0 10px 30px rgba(10, 47, 58, .18); }
.hero .eyebrow { display: inline-block; font-size: .8rem; letter-spacing: .08em; background: rgba(255,255,255,.12);
                 border: 1px solid rgba(255,255,255,.25); padding: .2rem .8rem; border-radius: 999px; }
.hero h1 { color: #fff; text-align: center; font-size: 2.6rem; font-weight: 800; margin: .5rem 0 .2rem; padding: 0; }
.hero p { color: #e3f4f5; text-align: center; font-size: 1.1rem; margin: 0 auto; max-width: 760px; }
.flow { margin-top: 1rem; display: flex; justify-content: center; gap: .5rem; flex-wrap: wrap; align-items: center; }
.flow span.step { background: rgba(255,255,255,.14); border-radius: 10px; padding: .35rem .9rem; font-weight: 500; }
.flow span.arrow { opacity: .7; }

/* number cards */
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.1rem 0 1.3rem; }
.kpi { background: #fff; border-radius: 16px; padding: 1rem 1.2rem; border: 1px solid #e3e8eb;
       box-shadow: 0 2px 8px rgba(15, 91, 102, .05); }
.kpi .num { font-size: 2rem; font-weight: 800; color: #0f5b66; line-height: 1.1; }
.kpi .lbl { color: #5b6b77; font-size: .95rem; }
.kpi.red .num { color: #c0392b; } .kpi.amber .num { color: #b7791f; } .kpi.green .num { color: #1f8a4c; }

/* section titles */
.sec-title { font-weight: 700; font-size: 1.3rem; color: #0a2f3a; margin: .4rem 0 .7rem; }
.sec-title small { font-weight: 400; color: #5b6b77; font-size: .9rem; margin-right: .4rem; }

/* example questions as cards */
.st-key-examples button { min-height: 92px; border-radius: 14px; border: 1px solid #d6e3e6; background: #fff;
                          box-shadow: 0 2px 8px rgba(15, 91, 102, .06); transition: all .15s; }
.st-key-examples button:hover { border-color: #127c86; box-shadow: 0 8px 20px rgba(15, 91, 102, .14);
                                transform: translateY(-2px); }
.st-key-examples button p { font-size: 1rem; line-height: 1.45; }
.st-key-examples button * { white-space: normal !important; text-overflow: clip !important; overflow: visible !important; }
.st-key-examples button > div { width: 100%; }

/* white panels for the table and the chat */
.st-key-panel_table, .st-key-panel_chat { background: #fff; border-radius: 18px; padding: 1.1rem 1.2rem;
                                          border: 1px solid #e3e8eb; box-shadow: 0 2px 10px rgba(15, 91, 102, .05); }
[data-testid="stTabs"] button p { font-size: 1.1rem; font-weight: 600; }
.stChatMessage { background: #f7fafb; border-radius: 14px; }
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("chat", [])        # [{"role", "content", "steps", "error"}]
ss.setdefault("pending", None)   # decision waiting for the user's click
ss.setdefault("requests", 0)
ss.setdefault("queued", None)
ss.setdefault("last_pick", None)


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
    ss.chat, ss.pending, ss.last_pick, ss.requests = [], None, None, 0
    if ss.get("agent"):
        ss.agent.new_conversation()


# ---------- data for the invoice table ----------
@st.cache_data
def all_invoices():
    """Every invoice with its match status. Cached: the invoices never change, only decisions do."""
    r = tools.search_invoices(limit=10_000)
    with sqlite3.connect(tools.DB) as con:
        names = dict(con.execute("SELECT supplier_id, supplier FROM suppliers").fetchall())
    df = pd.DataFrame(r["invoices"])
    df["supplier"] = df["supplier_id"].map(names)
    return df


def decisions():
    with sqlite3.connect(tools.DB) as con:
        return pd.read_sql("SELECT inv_id, decision, reason, decided_at FROM decisions ORDER BY id DESC", con)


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
    st.caption("כל הנתונים סינתטיים. ההמלצה היא של הסוכן, וההחלטה הסופית של המשתמש/ת.")

# ---------- header ----------
_inv, _dec = all_invoices(), decisions()
_blocked = int((_inv["status"] == "blocked").sum())
_waiting = int(((_inv["status"] == "blocked") & ~_inv["inv_id"].isin(_dec["inv_id"])).sum())
st.markdown(f"""<div class="hero">
  <span class="eyebrow">התאמה משולשת · סוכן בינה מלאכותית</span>
  <h1>🧾 סוכן בקרת רכש</h1>
  <p>בודק כל חשבונית מול הזמנת הרכש ומה שנקלט במחסן, קורא את המיילים וההערות, וממליץ מה לעשות</p>
  <div class="flow"><span class="step">📦 הזמנת רכש</span><span class="arrow">←</span>
    <span class="step">🏭 קליטה במחסן</span><span class="arrow">←</span><span class="step">🧾 חשבונית</span>
    <span class="arrow">←</span><span class="step">✅ ⏸️ ⛔ המלצה</span></div>
</div>
<div class="kpis">
  <div class="kpi"><div class="num">{len(_inv)}</div><div class="lbl">חשבוניות במערכת</div></div>
  <div class="kpi red"><div class="num">{_blocked}</div><div class="lbl">חסומות בהתאמה</div></div>
  <div class="kpi amber"><div class="num">{_waiting}</div><div class="lbl">חסומות שמחכות להחלטה</div></div>
  <div class="kpi green"><div class="num">{len(_dec)}</div><div class="lbl">החלטות שנרשמו</div></div>
</div>""", unsafe_allow_html=True)

st.markdown('<div class="sec-title">נסו שאלה לדוגמה <small>לחיצה שולחת אותה לסוכן</small></div>',
            unsafe_allow_html=True)
with st.container(key="examples"):
    cols = st.columns(len(EXAMPLES))
    for col, (label, q) in zip(cols, EXAMPLES):
        # non-breaking hyphen in INV-9055, so the number never splits over two lines
        if col.button(hebrew(f"**{label}**  \n{q}").replace("INV-", "INV\u2011"), width="stretch"):
            ss.queued = q


# ---------- rendering ----------
def match_table(r):
    """The three documents side by side, with the fields that break the match highlighted."""
    inv, po, gr = r.get("invoice") or {}, r.get("purchase_order") or {}, r.get("goods_receipt") or {}

    def cell(v):
        if v is None or v == "":
            return "—"
        if isinstance(v, float) and v.is_integer():
            return f"{v:,.0f}"          # 3000.0 -> 3,000
        return f"{v:,}" if isinstance(v, (int, float)) else str(v)

    rows = ["מזהה", "ספק", "מק\"ט", "כמות", "מחיר ליחידה", "תאריך"]
    df = pd.DataFrame({
        "שדה": rows,
        "הזמנת רכש": [cell(po.get("po_line")), cell(po.get("supplier"))]
                     + [cell(po.get(k)) for k in ("sku", "qty_ordered", "unit_price", "po_date")],
        "קליטה במחסן": [cell(gr.get("gr_id")), "—", cell(gr.get("sku")), cell(gr.get("qty_received")),
                        "—", cell(gr.get("gr_date"))],
        "חשבונית": [cell(inv.get("inv_id")), cell(inv.get("supplier_name"))]
                   + [cell(inv.get(k)) for k in ("sku", "qty_billed", "unit_price", "inv_date")],
    })
    css = pd.DataFrame("", index=df.index, columns=df.columns)
    mark = {  # issue type -> (row, columns, colour)
        "price_above_po": ("מחיר ליחידה", ["הזמנת רכש", "חשבונית"], RED),
        "qty_above_received": ("כמות", ["קליטה במחסן", "חשבונית"], RED),
        "no_receipt": ("מזהה", ["קליטה במחסן"], RED),
        "po_not_found": ("מזהה", ["הזמנת רכש"], RED),
        "duplicate": ("מזהה", ["חשבונית"], RED),
        "supplier_name_variant": ("ספק", ["הזמנת רכש", "חשבונית"], YELLOW),
    }
    for i in r.get("issues") or []:
        if i["type"] in mark:
            row, cs, colour = mark[i["type"]]
            for c in cs:
                css.loc[rows.index(row), c] = colour
    st.dataframe(df.style.apply(lambda _: css, axis=None), hide_index=True, width="stretch")

    issues = r.get("issues") or []
    status = "✅ תואמת" if r.get("status") == "matched" else "⛔ חסומה"
    st.caption(hebrew(f"חשבונית {r['inv_id']}: {status}"))
    words = {  # the tool's English values for issues that are not numbers
        "duplicate": lambda i: f"זהה ל-{str(i.get('actual', '')).replace('same as ', '')}",
        "po_not_found": lambda i: f"שורת הזמנה {i.get('actual')} לא קיימת",
        "no_receipt": lambda i: "לא נמצאה קליטה במחסן",
    }
    for i in issues:
        detail = ISSUE_HE.get(i["type"], i["type"])
        if i["type"] in words:
            detail += ": " + words[i["type"]](i)
        elif i.get("expected") is not None or i.get("actual") is not None:
            detail += f": צפוי {cell(i.get('expected'))}, בפועל {cell(i.get('actual'))}"
            if i.get("pct") is not None:
                detail += f", {'גבוה' if i['pct'] > 0 else 'נמוך'} ב-{abs(i['pct'])}%"
        st.caption(hebrew(("🟡 " if i.get("blocking") is False else "🔴 ") + detail))


def show_table(step):
    """Results as a table: invoice lists, or the three documents side by side."""
    r = step["result"]
    if not isinstance(r, dict) or "error" in r:
        return
    if step["tool"] == "search_invoices" and r.get("invoices"):
        df = pd.DataFrame(r["invoices"])
        names = dict(zip(all_invoices()["supplier_id"], all_invoices()["supplier"]))
        df = pd.DataFrame({
            "חשבונית": df["inv_id"],
            "סטטוס": df["status"].map({"matched": "🟢 תואמת", "blocked": "🔴 חסומה"}),
            "בעיות": df["issues"].apply(lambda x: ", ".join(ISSUE_HE.get(i, i) for i in x)),
            "ספק": df["supplier_id"].map(names), "סכום": df["amount"], "תאריך": df["inv_date"]})
        st.caption(f"{r['count']} חשבוניות" + (" (מוצגות הראשונות)" if r.get("truncated") else ""))
        st.dataframe(df, hide_index=True, width="stretch")
    elif step["tool"] == "match_invoice":
        match_table(r)


BADGE = {"approve": ("✅", "לאשר", "#1f8a4c", "#e6f4ec"), "hold": ("⏸️", "לעכב", "#b7791f", "#fdf3e1"),
         "reject": ("⛔", "לדחות", "#c0392b", "#fbe9e7")}


def plain(text):
    """Short readable reason for the decisions table: Hebrew codes, no markdown signs."""
    for code, he in CODES.items():
        text = re.sub(rf"\s*\(`?{code}`?\)", "", text)
        text = re.sub(rf"`{code}`", he, text)
    text = re.sub(r"[*`#>]", "", text)
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def show_answer(text):
    """The agent's answer, with its last line 'החלטה: approve' shown as a coloured Hebrew badge."""
    m = None
    for m in re.finditer(r"החלטה\s*[:：]\s*\**\s*(approve|hold|reject)\**", text or ""):
        pass
    if m is None:
        st.markdown(hebrew(text or ""))
        return
    st.markdown(hebrew((text[:m.start()] + text[m.end():]).strip()))
    icon, word, fg, bg = BADGE[m.group(1)]
    st.markdown(f'<div style="display:inline-block;background:{bg};color:{fg};border:1px solid {fg};'
                f'border-radius:999px;padding:.3rem 1rem;font-weight:700;font-size:1.05rem">'
                f'{icon} המלצת הסוכן: {word}</div>', unsafe_allow_html=True)


def tool_error_he(err):
    """The tools' error texts (English, for the model) in plain Hebrew for the user."""
    m = re.match(r"invoice (\S+) not found", err)
    if m:
        return f"החשבונית {m.group(1)} לא נמצאה במערכת."
    if err.startswith("no invoices match"):
        return "לא נמצאו חשבוניות שמתאימות לחיפוש."
    if err.startswith("bad arguments") or err.startswith("status must") or err.startswith("give at least"):
        return "הסוכן שלח לכלי נתונים לא תקינים. הכלי לא הופעל, והסוכן קיבל הודעה על כך."
    if err.startswith("unknown tool"):
        return "הסוכן ניסה להפעיל כלי שלא קיים."
    return "הכלי לא הצליח להשלים את הפעולה."


def show_steps(steps):
    for s in steps:
        r = s["result"]
        failed = isinstance(r, dict) and "error" in r
        icon = "⚠️" if failed else "🔧"
        with st.expander(f"{icon} {TOOL_HE.get(s['tool'], s['tool'])} · `{s['tool']}`"):
            if failed:  # a clear message instead of a crash: the tool returned an error and the agent carried on
                st.warning(hebrew(tool_error_he(r["error"])))
            st.markdown("**ארגומנטים:**")
            try:
                st.json(json.loads(s["args"] or "{}"))
            except json.JSONDecodeError:
                st.code(s["args"])
            st.markdown("**מה הכלי החזיר:**")
            st.json(r, expanded=False)
    for s in steps:
        show_table(s)


def pending_from_answer(res):
    """After the agent recommends a decision on ONE invoice, offer the three decision buttons."""
    if res.pending:  # the agent itself asked to record a decision
        return dict(res.pending)
    ids = {s["result"].get("inv_id") for s in res.steps
           if s["tool"] == "match_invoice" and isinstance(s["result"], dict) and "error" not in s["result"]}
    if res.decision and len(ids) == 1:
        reason = plain(re.sub(r"החלטה\s*[:：].*$", "", res.answer or "", flags=re.DOTALL))
        return {"inv_id": ids.pop(), "decision": res.decision, "reason": reason[:400]}
    return None


def decision_box():
    """'אשר', 'השהה', 'דחה' under the recommendation. Nothing is written before a click."""
    p = ss.pending
    rec = p["decision"]
    with st.container(border=True):
        st.markdown(hebrew(f"**ההמלצה של הסוכן עבור {p['inv_id']}: {DECISION_HE.get(rec, rec)}.** "
                           "מה להחליט? שום דבר עוד לא נשמר."))
        c = st.columns(3)
        for col, d in zip(c, ("approve", "hold", "reject")):
            if col.button(DECISION_BTN[d], type="primary" if d == rec else "secondary",
                          width="stretch", key=f"dec_{d}"):
                reason = p["reason"] if d == rec else \
                    f"המשתמש/ת בחר/ה {DECISION_HE[d]} (המלצת הסוכן: {DECISION_HE.get(rec, rec)}). {p['reason']}"
                out = tools.record_decision(p["inv_id"], d, reason, user_confirmed=True)
                msg = (f"✅ ההחלטה נשמרה: {p['inv_id']} ← {DECISION_HE[d]}." if out.get("ok")
                       else f"לא הצלחתי לשמור: {out.get('error')}")
                ss.chat.append({"role": "assistant", "content": msg, "steps": [
                    {"tool": "record_decision", "args": json.dumps({**p, "decision": d}, ensure_ascii=False),
                     "result": out}]})
                ss.pending = None
                st.rerun()
        if st.button("✖️ לא עכשיו", type="tertiary"):
            ss.chat.append({"role": "assistant", "content": "ההחלטה לא נשמרה."})
            ss.pending = None
            st.rerun()


ISSUE_SHORT = {"price_above_po": "מחיר גבוה", "qty_above_received": "כמות עודפת", "duplicate": "כפולה",
               "no_receipt": "אין קליטה", "po_not_found": "אין הזמנה", "supplier_name_variant": "שם ספק"}


def issues_text(issues):
    """Full words for one issue; short words when there are several, so the cell never spills into its neighbour."""
    if len(issues) == 1:
        return ISSUE_HE.get(issues[0], issues[0])
    return " + ".join(ISSUE_SHORT.get(i, i) for i in issues)


def invoice_table():
    """Coloured status column; clicking a row sends 'בדוק את חשבונית ...' to the agent."""
    df = all_invoices()
    dec = decisions()
    status = st.segmented_control("סטטוס", ["חסומות", "תואמות", "הכל"], default="חסומות") or "הכל"
    supplier = st.selectbox("ספק", ["כל הספקים"] + sorted(df["supplier"].dropna().unique()))
    hide = st.checkbox("להסתיר חשבוניות שכבר נרשמה להן החלטה", value=True)

    view = df
    if status != "הכל":
        view = view[view["status"] == ("blocked" if status == "חסומות" else "matched")]
    if supplier != "כל הספקים":
        view = view[view["supplier"] == supplier]
    if hide:
        view = view[~view["inv_id"].isin(dec["inv_id"])]
    view = pd.DataFrame({
        "חשבונית": view["inv_id"],
        "סטטוס": view["status"].map({"matched": "🟢 תואמת", "blocked": "🔴 חסומה"}),
        "בעיות": view["issues"].apply(issues_text),
        "סכום (₪)": view["amount"],
    }).reset_index(drop=True)

    st.markdown('<div class="pick-hint">✅ <b>סמנו וי בריבוע</b> שליד חשבונית, והסוכן יבדוק אותה מיד</div>',
                unsafe_allow_html=True)
    st.caption(f"{len(view)} חשבוניות ברשימה")
    styled = view.style.map(lambda v: GREEN if "תואמת" in str(v) else RED, subset=["סטטוס"]) \
        .format({"סכום (₪)": "{:,.0f}"})
    # the key changes with the filters, so a new filter never "re-clicks" an old row
    event = st.dataframe(styled, hide_index=True, width="stretch", height=560,
                         column_config={"חשבונית": st.column_config.TextColumn(width="small"),
                                        "סטטוס": st.column_config.TextColumn(width="small"),
                                        "בעיות": st.column_config.TextColumn(width="medium")},
                         on_select="rerun", selection_mode="single-row",
                         key=f"inv_{status}_{supplier}_{hide}_{len(dec)}")
    rows = event.selection.rows
    if rows:
        inv = view.iloc[rows[0]]["חשבונית"]
        if inv != ss.last_pick:
            ss.last_pick = inv
            ss.queued = f"בדוק את חשבונית {inv}"


def chat():
    if not ss.chat:
        st.info("סמנו וי ליד חשבונית בטבלה, לחצו על אחת השאלות לדוגמה, או כתבו שאלה משלכם. "
                "כאן יוצגו כל הכלים שהסוכן הפעיל, ומה כל כלי החזיר.")
    for m in ss.chat:
        with st.chat_message(m["role"]):
            if m.get("error"):
                st.error(hebrew(m["error"]))
            else:
                show_answer(m["content"])
            show_steps(m.get("steps", []))
            if m.get("model"):  # which model answered: shows that switching the model in the sidebar really switches it
                st.caption(hebrew(f"🤖 ענה: {m['model']} · {m.get('requests', 0)} בקשות למודל"))

    if ss.pending:
        decision_box()

    question = st.chat_input("שאלו על חשבונית, ספק או תקופה...") or ss.queued
    ss.queued = None
    if question:
        ss.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(hebrew(question))
        with st.chat_message("assistant"):
            try:
                agent = get_agent(provider)
            except Exception as e:
                st.error(str(e))
                st.stop()
            with st.status("הסוכן בודק...", expanded=True) as status:
                res = agent.ask(question, on_step=lambda s: status.write(
                    f"🔧 {TOOL_HE.get(s['tool'], s['tool'])} · `{s['args']}`"))
                status.update(label="הבדיקה הסתיימה" if not res.error else "הבדיקה נכשלה",
                              state="complete" if not res.error else "error", expanded=False)
            ss.requests += res.requests
            ss.chat.append({"role": "assistant", "content": res.answer, "steps": res.steps, "error": res.error,
                            "model": MODELS[provider], "requests": res.requests})
            ss.pending = None if res.error else pending_from_answer(res)
        st.rerun()


# ---------- layout ----------
tab_main, tab_dec = st.tabs(["🧾 חשבוניות ושיחה", "📋 החלטות שנרשמו"])
with tab_main:
    left, right = st.columns([5, 7], gap="large")
    with left, st.container(key="panel_table"):
        st.markdown('<div class="sec-title">📋 חשבוניות</div>', unsafe_allow_html=True)
        invoice_table()
    with right, st.container(key="panel_chat"):
        st.markdown('<div class="sec-title">💬 שיחה עם הסוכן</div>', unsafe_allow_html=True)
        chat()

with tab_dec:
    dec = decisions()
    if len(dec):
        counts = dec["decision"].value_counts()
        c = st.columns(3)
        for col, d in zip(c, ("approve", "hold", "reject")):
            col.metric(DECISION_HE[d], int(counts.get(d, 0)))
        st.dataframe(pd.DataFrame({
            "חשבונית": dec["inv_id"], "החלטה": dec["decision"].map(DECISION_HE),
            "נימוק": dec["reason"].fillna("").map(plain),
            # SQLite stores UTC; show Israel time
            "מתי": pd.to_datetime(dec["decided_at"]).dt.tz_localize("UTC").dt.tz_convert("Asia/Jerusalem")
                     .dt.strftime("%d/%m/%Y %H:%M")}),
            hide_index=True, width="stretch",
            column_config={"נימוק": st.column_config.TextColumn(width="large")})
    else:
        st.caption("עוד לא נרשמו החלטות.")
    st.caption("בדמו החי ההחלטות נשמרות עד שהאפליקציה מופעלת מחדש.")
