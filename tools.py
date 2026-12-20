"""The agent's four tools. Each is a deterministic function over the SQLite
database that returns JSON-serialisable data, or {"error": ...}; none raises.
All arithmetic and rule checks happen here, not in the model. The model's job
is to pick tools, read the free text in messages, and explain/recommend."""
import sqlite3
from pathlib import Path

DB = Path(__file__).parent / "data" / "procurement.db"
PRICE_TOL = 0.02


def _con():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


def _row(con, sql, *a):
    r = con.execute(sql, a).fetchone()
    return dict(r) if r else None


def _check(con, inv):
    issues = []
    po = _row(con, "SELECT * FROM purchase_orders WHERE po_line=?", inv["po_line"])
    gr = _row(con, "SELECT * FROM goods_receipts WHERE gr_id=?", inv["gr_id"]) if inv["gr_id"] else None
    first = _row(con, """SELECT inv_id FROM invoices WHERE supplier_id=? AND po_line=? AND IFNULL(gr_id,'')=IFNULL(?,'')
                         AND qty_billed=? AND unit_price=? ORDER BY inv_date, inv_id LIMIT 1""",
                 inv["supplier_id"], inv["po_line"], inv["gr_id"], inv["qty_billed"], inv["unit_price"])
    if po is None:
        issues.append({"type": "po_not_found", "expected": "existing PO line", "actual": inv["po_line"]})
    if first and first["inv_id"] != inv["inv_id"]:
        issues.append({"type": "duplicate", "expected": "unique invoice", "actual": f"same as {first['inv_id']}"})
    if po is not None:
        if gr is None:
            issues.append({"type": "no_receipt", "expected": "goods receipt", "actual": "none"})
        elif inv["qty_billed"] > gr["qty_received"] + 1e-6:
            issues.append({"type": "qty_above_received", "expected": gr["qty_received"], "actual": inv["qty_billed"]})
        if po["unit_price"] > 0 and inv["unit_price"] > po["unit_price"] * (1 + PRICE_TOL):
            issues.append({"type": "price_above_po", "expected": po["unit_price"], "actual": inv["unit_price"],
                           "pct": round((inv["unit_price"] / po["unit_price"] - 1) * 100, 1)})
        sup = _row(con, "SELECT supplier FROM suppliers WHERE supplier_id=?", inv["supplier_id"])
        if sup and inv["supplier_name"] != sup["supplier"]:
            issues.append({"type": "supplier_name_variant", "expected": sup["supplier"],
                           "actual": inv["supplier_name"], "blocking": False})
    status = "blocked" if any(x.get("blocking", True) for x in issues) else "matched"
    return status, issues, po, gr


def search_invoices(supplier=None, status=None, from_date=None, to_date=None, limit=50):
    """List invoices with their three-way-match status. supplier: id or part of a name."""
    if status not in (None, "matched", "blocked"):
        return {"error": "status must be 'matched' or 'blocked'"}
    with _con() as con:
        sql, a = "SELECT i.* FROM invoices i JOIN suppliers s USING(supplier_id) WHERE 1=1", []
        if supplier:
            sql += " AND (s.supplier_id=? OR s.supplier LIKE ? OR i.supplier_name LIKE ?)"; a += [supplier, f"%{supplier}%", f"%{supplier}%"]
        if from_date:
            sql += " AND i.inv_date>=?"; a.append(from_date)
        if to_date:
            sql += " AND i.inv_date<=?"; a.append(to_date)
        out = []
        for r in con.execute(sql + " ORDER BY i.inv_date", a).fetchall():
            st, iss, *_ = _check(con, dict(r))
            if status and st != status:
                continue
            out.append({"inv_id": r["inv_id"], "supplier_id": r["supplier_id"], "inv_date": r["inv_date"],
                        "amount": round(r["qty_billed"] * r["unit_price"], 2), "currency": r["currency"],
                        "status": st, "issues": [x["type"] for x in iss]})
    if not out:
        return {"error": "no invoices match these filters"}
    return {"count": len(out), "invoices": out[:limit], "truncated": len(out) > limit}


def match_invoice(inv_id):
    """Three-way match of one invoice: status, issues (expected vs actual) and the three documents."""
    with _con() as con:
        inv = _row(con, "SELECT * FROM invoices WHERE inv_id=?", inv_id)
        if inv is None:
            return {"error": f"invoice {inv_id} not found"}
        st, iss, po, gr = _check(con, inv)
    return {"inv_id": inv_id, "status": st, "issues": iss, "invoice": inv, "purchase_order": po, "goods_receipt": gr}


def get_messages(inv_id=None, po_line=None, supplier_id=None, keyword=None, limit=20):
    """Free-text e-mails and receiving notes. Finds a message by its link fields
    or when the id/keyword appears in its text. The model reads and interprets the text."""
    if not any([inv_id, po_line, supplier_id, keyword]):
        return {"error": "give at least one of inv_id, po_line, supplier_id, keyword"}
    sql, a = "SELECT * FROM messages WHERE 1=1", []
    for col, v in (("inv_id", inv_id), ("po_line", po_line)):
        if v:
            sql += f" AND ({col}=? OR text LIKE ?)"; a += [v, f"%{v}%"]
    if supplier_id:
        sql += " AND supplier_id=?"; a.append(supplier_id)
    if keyword:
        sql += " AND text LIKE ?"; a.append(f"%{keyword}%")
    with _con() as con:
        rows = [dict(r) for r in con.execute(sql + " ORDER BY msg_date DESC LIMIT ?", a + [limit])]
    return {"count": len(rows), "messages": rows}


def record_decision(inv_id, decision, reason, user_confirmed=False):
    """Write a decision. The UI sets user_confirmed=True only after the user clicks Approve."""
    if not user_confirmed:
        return {"error": "user has not confirmed this decision"}
    if decision not in ("approve", "hold", "reject"):
        return {"error": "decision must be approve, hold or reject"}
    with _con() as con:
        if _row(con, "SELECT 1 x FROM invoices WHERE inv_id=?", inv_id) is None:
            return {"error": f"invoice {inv_id} not found"}
        cur = con.execute("INSERT INTO decisions(inv_id, decision, reason) VALUES(?,?,?)", (inv_id, decision, reason))
    return {"ok": True, "decision_id": cur.lastrowid, "inv_id": inv_id, "decision": decision}
