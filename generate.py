"""Synthetic procurement data for the three-way-match agent.

All names, SKUs, order numbers and prices are invented. Only aggregate
rates (share of short/over receipts, delays, price drift, data errors)
were taken from a real factory report, which is NOT part of this repo.

Run:  python generate.py            -> writes data/*.csv
Same seed -> identical files.
"""
import csv, random, datetime as dt
from pathlib import Path

SEED = 42
OUT = Path(__file__).parent / "data"
START, END = dt.date(2025, 1, 1), dt.date(2026, 10, 31)
PRICE_TOL = 0.02          # invoice price may exceed PO price by up to 2%
QTY_TOL_KG = 0.10         # receipt within +-10% of order counts as complete (KG / RM)
LATE_DAYS = 7

SUPPLIERS = [  # id, name, currency, median delay days, share missing promised date
    ("S01", "פלסטו-טק תעשיות בע\"מ", "ILS", 6, 0.6),
    ("S02", "Nordfilm Packaging GmbH", "EUR", 25, 0.05),
    ("S03", "SunPack Films Ltd", "USD", 45, 0.05),
    ("S04", "כימיקלי העמק בע\"מ", "ILS", 4, 0.7),
    ("S05", "Polyline Iberia SA", "EUR", 18, 0.05),
    ("S06", "צבעי גליל בע\"מ", "ILS", 10, 0.3),
    ("S07", "Delta Adhesives BV", "EUR", 30, 0.1),
    ("S08", "משטחי הנגב בע\"מ", "ILS", 90, 0.1),
    ("S09", "Labelix Print Ltd", "ILS", 8, 0.4),
]
# family, uom, price range per unit, suppliers
FAMILIES = [
    ("FILM", "KG", (2.0, 6.5), ["S02", "S03", "S05"], 22),
    ("INK", "KG", (8.0, 25.0), ["S06", "S01"], 12),
    ("ADH", "KG", (5.0, 12.0), ["S07", "S06"], 6),
    ("SOLV", "KG", (3.0, 7.0), ["S04", "S01"], 6),
    ("LBL", "RM", (40.0, 120.0), ["S09"], 5),
    ("PAL", "PCE", (25.0, 60.0), ["S08"], 3),
]

rnd = random.Random(SEED)


def rdate(a, b):
    return a + dt.timedelta(days=rnd.randint(0, (b - a).days))


def build_skus():
    skus = []
    for fam, uom, (lo, hi), sups, n in FAMILIES:
        for i in range(1, n + 1):
            k = rnd.choice([1, 1, 2]) if len(sups) > 1 else 1
            skus.append({"sku": f"{fam}-{i:03d}", "family": fam, "uom": uom,
                         "base_price": round(rnd.uniform(lo, hi), 2),
                         "suppliers": rnd.sample(sups, k)})
    return skus


def qty_for(uom):
    if uom == "PCE":
        return rnd.choice([50, 100, 150, 200, 300])
    if uom == "RM":
        return rnd.choice([10, 20, 30, 50])
    return rnd.choice([250, 500, 1000, 1500, 2000, 3000, 5000])


def main():
    OUT.mkdir(exist_ok=True)
    skus = build_skus()
    sup = {s[0]: s for s in SUPPLIERS}
    last_price = {}
    pos, grs, invs, truth = [], [], [], []
    po_no, gr_no, inv_no = 1000, 5000, 9000

    # ---------- purchase orders ----------
    po_dates = sorted(rdate(dt.date(2024, 12, 1), dt.date(2026, 9, 30)) for _ in range(340))
    for d in po_dates:
        po_no += 1
        s_id = rnd.choice([s[0] for s in SUPPLIERS])
        cand = [k for k in skus if s_id in k["suppliers"]]
        if not cand:
            continue
        lead = rnd.randint(21, 60)
        promised = d + dt.timedelta(days=lead)
        for ln, k in enumerate(rnd.sample(cand, min(len(cand), rnd.choice([1, 1, 2, 3, 4]))), 1):
            years = (d - dt.date(2025, 1, 1)).days / 365
            price = k["base_price"] * (1 + 0.04 * years) * rnd.uniform(0.98, 1.02)
            prev = last_price.get((s_id, k["sku"]))
            flags = []
            if prev and rnd.random() < 0.06:                       # planted price jump
                price = prev * rnd.uniform(1.08, 1.20); flags.append("price_jump")
            price = round(price, 3)
            if rnd.random() < 0.007:                               # data error
                price = 0.0; flags.append("zero_price")
            last_price[(s_id, k["sku"])] = price or prev
            missing = rnd.random() < sup[s_id][4]
            if missing:
                flags.append("missing_promised_date")
            pos.append({"po_line": f"PO-{po_no}-{ln*10}", "po_id": f"PO-{po_no}", "po_date": d.isoformat(),
                        "supplier_id": s_id, "supplier": sup[s_id][1], "sku": k["sku"], "family": k["family"],
                        "uom": k["uom"], "qty_ordered": qty_for(k["uom"]), "unit_price": price,
                        "currency": sup[s_id][2], "promised_date": "" if missing else promised.isoformat(),
                        "_promised": promised, "_flags": flags})

    # ---------- goods receipts ----------
    for p in pos:
        s = sup[p["supplier_id"]]
        delay = int(rnd.gauss(s[3], max(3, s[3] * 0.6)))
        if rnd.random() < 0.1:
            delay = -rnd.randint(1, 15)                          # early
        first = p["_promised"] + dt.timedelta(days=delay)
        if first > END:
            p["_flags"].append("open_no_receipt"); continue       # not received yet
        r = rnd.random()
        if r < 0.10:   ratio = rnd.uniform(0.3, 0.9); p["_flags"].append("short")
        elif r < 0.16: ratio = rnd.uniform(1.11, 1.5); p["_flags"].append("over")
        elif r < 0.165: ratio = rnd.choice([10, 20]); p["_flags"].append("gross_qty_error")
        elif p["uom"] == "PCE": ratio = 1.0
        else: ratio = rnd.uniform(0.95, 1.08)
        total = round(p["qty_ordered"] * ratio, 1 if p["uom"] == "KG" else 0)
        parts = 1 if rnd.random() > 0.05 else rnd.choice([2, 3])
        if parts > 1: p["_flags"].append("partial_receipts")
        if rnd.random() < 0.012:
            first = dt.date.fromisoformat(p["po_date"]) - dt.timedelta(days=rnd.randint(1, 30))
            p["_flags"].append("receipt_before_po")
        left = total
        for i in range(parts):
            q = left if i == parts - 1 else round(total * rnd.uniform(0.3, 0.6), 1)
            left = round(left - q, 1)
            gd = first + dt.timedelta(days=i * rnd.randint(7, 25))
            if gd > END: break
            gr_no += 1
            grs.append({"gr_id": f"GR-{gr_no}", "po_line": p["po_line"], "sku": p["sku"],
                        "qty_received": q, "gr_date": gd.isoformat()})

    # ---------- invoices (one per receipt, then planted problems) ----------
    po_by_line = {p["po_line"]: p for p in pos}
    for g in grs:
        p = po_by_line[g["po_line"]]
        inv_no += 1
        inv = {"inv_id": f"INV-{inv_no}", "supplier_id": p["supplier_id"], "supplier_name": p["supplier"],
               "po_line": p["po_line"], "gr_id": g["gr_id"], "sku": p["sku"], "qty_billed": g["qty_received"],
               "unit_price": p["unit_price"], "currency": p["currency"],
               "inv_date": (dt.date.fromisoformat(g["gr_date"]) + dt.timedelta(days=rnd.randint(0, 10))).isoformat(),
               "_planted": []}
        r = rnd.random()
        if r < 0.08 and p["unit_price"] > 0:
            inv["unit_price"] = round(p["unit_price"] * rnd.uniform(1.03, 1.12), 3); inv["_planted"].append("price_above_po")
        elif r < 0.12 and p["unit_price"] > 0:
            inv["unit_price"] = round(p["unit_price"] * rnd.uniform(1.001, 1.019), 3); inv["_planted"].append("price_within_tolerance")
        elif r < 0.18:
            inv["qty_billed"] = round(g["qty_received"] * rnd.uniform(1.05, 1.3), 1); inv["_planted"].append("qty_above_received")
        elif r < 0.20:
            v = inv["supplier_name"].replace("בע\"מ", "בעמ").replace(" Ltd", " LTD.").replace("GmbH", "Gmbh").replace(" SA", " S.A.").replace(" BV", " B.V.")
            if v != inv["supplier_name"]:
                inv["supplier_name"] = v; inv["_planted"].append("supplier_name_variant")
        invs.append(inv)
        if rnd.random() < 0.03:                                   # duplicate invoice
            inv_no += 1
            dup = dict(inv, inv_id=f"INV-{inv_no}", _planted=inv["_planted"] + ["duplicate"],
                       inv_date=(dt.date.fromisoformat(inv["inv_date"]) + dt.timedelta(days=rnd.randint(3, 20))).isoformat())
            invs.append(dup)
    # invoices without receipt (on open PO lines) and with non-existent PO
    open_lines = [p for p in pos if "open_no_receipt" in p["_flags"]] + rnd.sample(pos, 15)
    for p in rnd.sample(open_lines, min(20, len(open_lines))):
        if any(g["po_line"] == p["po_line"] for g in grs): continue
        inv_no += 1
        invs.append({"inv_id": f"INV-{inv_no}", "supplier_id": p["supplier_id"], "supplier_name": p["supplier"],
                     "po_line": p["po_line"], "gr_id": "", "sku": p["sku"], "qty_billed": p["qty_ordered"],
                     "unit_price": p["unit_price"], "currency": p["currency"],
                     "inv_date": min(END, dt.date.fromisoformat(p["po_date"]) + dt.timedelta(days=30)).isoformat(),
                     "_planted": ["no_receipt"]})
    for _ in range(12):
        p = rnd.choice(pos); inv_no += 1
        invs.append({"inv_id": f"INV-{inv_no}", "supplier_id": p["supplier_id"], "supplier_name": p["supplier"],
                     "po_line": f"PO-{rnd.randint(1500, 1999)}-10", "gr_id": "", "sku": p["sku"], "qty_billed": qty_for(p["uom"]),
                     "unit_price": p["unit_price"], "currency": p["currency"], "inv_date": rdate(START, END).isoformat(),
                     "_planted": ["po_not_found"]})
    invs.sort(key=lambda x: x["inv_date"])

    # ---------- write ----------
    def write(name, rows, cols):
        with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    write("suppliers.csv", [dict(supplier_id=s[0], supplier=s[1], currency=s[2]) for s in SUPPLIERS], ["supplier_id", "supplier", "currency"])
    write("purchase_orders.csv", pos, ["po_line", "po_id", "po_date", "supplier_id", "supplier", "sku", "family", "uom", "qty_ordered", "unit_price", "currency", "promised_date"])
    write("goods_receipts.csv", grs, ["gr_id", "po_line", "sku", "qty_received", "gr_date"])
    write("invoices.csv", invs, ["inv_id", "supplier_id", "supplier_name", "po_line", "gr_id", "sku", "qty_billed", "unit_price", "currency", "inv_date"])
    # planted labels (answer key for the evaluation set, never shown to the agent)
    write("planted_po_lines.csv", [dict(po_line=p["po_line"], planted=";".join(p["_flags"])) for p in pos if p["_flags"]], ["po_line", "planted"])
    write("planted_invoices.csv", [dict(inv_id=i["inv_id"], planted=";".join(i["_planted"])) for i in invs if i["_planted"]], ["inv_id", "planted"])
    print(f"{len(pos)} PO lines, {len(grs)} receipts, {len(invs)} invoices")


if __name__ == "__main__":
    main()
