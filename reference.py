"""Reference (ground-truth) rules. The agent's tools should reuse these
functions; the evaluation compares the agent's answer to their output."""
import csv
from collections import defaultdict
from pathlib import Path

D = Path(__file__).parent / "data"
PRICE_TOL, QTY_TOL, LATE_DAYS = 0.02, 0.10, 7


def load(name):
    with open(D / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


POS = {p["po_line"]: p for p in load("purchase_orders.csv")}
GRS = load("goods_receipts.csv")
INVS = load("invoices.csv")
SUP = {s["supplier_id"]: s for s in load("suppliers.csv")}
GR_BY_ID = {g["gr_id"]: g for g in GRS}
GR_BY_LINE = defaultdict(list)
for g in GRS:
    GR_BY_LINE[g["po_line"]].append(g)


def _dup_key(i):
    return (i["supplier_id"], i["po_line"], i["gr_id"], i["qty_billed"], i["unit_price"])


_seen, DUPLICATE_OF = {}, {}
for i in sorted(INVS, key=lambda x: (x["inv_date"], x["inv_id"])):
    k = _dup_key(i)
    if k in _seen:
        DUPLICATE_OF[i["inv_id"]] = _seen[k]
    else:
        _seen[k] = i["inv_id"]


def match_invoice(inv_id):
    inv = next((i for i in INVS if i["inv_id"] == inv_id), None)
    if inv is None:
        return {"error": f"invoice {inv_id} not found"}
    issues = []
    po = POS.get(inv["po_line"])
    if po is None:
        issues.append({"type": "po_not_found", "expected": "existing PO line", "actual": inv["po_line"]})
    if inv_id in DUPLICATE_OF:
        issues.append({"type": "duplicate", "expected": "unique invoice", "actual": f"same as {DUPLICATE_OF[inv_id]}"})
    if po is not None:
        gr = GR_BY_ID.get(inv["gr_id"])
        if gr is None:
            issues.append({"type": "no_receipt", "expected": "goods receipt", "actual": "none"})
        else:
            qb, qr = float(inv["qty_billed"]), float(gr["qty_received"])
            if qb > qr + 1e-6:
                issues.append({"type": "qty_above_received", "expected": qr, "actual": qb})
        pp, ip = float(po["unit_price"]), float(inv["unit_price"])
        if pp > 0 and ip > pp * (1 + PRICE_TOL):
            issues.append({"type": "price_above_po", "expected": pp, "actual": ip,
                           "pct": round((ip / pp - 1) * 100, 1)})
        if inv["supplier_name"] != SUP[inv["supplier_id"]]["supplier"]:
            issues.append({"type": "supplier_name_variant", "expected": SUP[inv["supplier_id"]]["supplier"],
                           "actual": inv["supplier_name"], "blocking": False})
    blocking = [x for x in issues if x.get("blocking", True)]
    return {"inv_id": inv_id, "status": "blocked" if blocking else "matched", "issues": issues}


def reconcile_po_line(po_line):
    from datetime import date
    po = POS.get(po_line)
    if po is None:
        return {"error": f"PO line {po_line} not found"}
    grs = GR_BY_LINE.get(po_line, [])
    qo, qr = float(po["qty_ordered"]), sum(float(g["qty_received"]) for g in grs)
    issues = []
    tol = 0 if po["uom"] == "PCE" else QTY_TOL
    if not grs:
        issues.append({"type": "open_no_receipt"})
    elif qr < qo * (1 - tol) - 1e-6:
        issues.append({"type": "short", "expected": qo, "actual": qr})
    elif qr > qo * (1 + tol) + 1e-6:
        issues.append({"type": "gross_qty_error" if qr >= 2 * qo else "over", "expected": qo, "actual": qr})
    if not po["promised_date"]:
        issues.append({"type": "missing_promised_date"})
    elif grs:
        delay = (date.fromisoformat(min(g["gr_date"] for g in grs)) - date.fromisoformat(po["promised_date"])).days
        if delay > LATE_DAYS:
            issues.append({"type": "late", "days": delay})
    if float(po["unit_price"]) == 0:
        issues.append({"type": "zero_price"})
    if grs and min(g["gr_date"] for g in grs) < po["po_date"]:
        issues.append({"type": "receipt_before_po"})
    return {"po_line": po_line, "qty_ordered": qo, "qty_received": qr, "receipts": len(grs), "issues": issues}
