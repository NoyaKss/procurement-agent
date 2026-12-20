"""Load data/*.csv into SQLite (data/procurement.db). Answer-key files
(planted_*, expected_decisions) are NOT loaded: the agent never sees them."""
import csv, sqlite3
from pathlib import Path

D = Path(__file__).parent / "data"
SCHEMA = """
CREATE TABLE suppliers(supplier_id TEXT PRIMARY KEY, supplier TEXT, currency TEXT);
CREATE TABLE purchase_orders(po_line TEXT PRIMARY KEY, po_id TEXT, po_date TEXT, supplier_id TEXT REFERENCES suppliers,
  supplier TEXT, sku TEXT, family TEXT, uom TEXT, qty_ordered REAL, unit_price REAL, currency TEXT, promised_date TEXT);
CREATE TABLE goods_receipts(gr_id TEXT PRIMARY KEY, po_line TEXT, sku TEXT, qty_received REAL, gr_date TEXT);
CREATE TABLE invoices(inv_id TEXT PRIMARY KEY, supplier_id TEXT, supplier_name TEXT, po_line TEXT, gr_id TEXT, sku TEXT,
  qty_billed REAL, unit_price REAL, currency TEXT, inv_date TEXT);
CREATE TABLE messages(msg_id TEXT PRIMARY KEY, msg_date TEXT, channel TEXT, sender TEXT, supplier_id TEXT,
  po_line TEXT, inv_id TEXT, text TEXT);
CREATE TABLE decisions(id INTEGER PRIMARY KEY AUTOINCREMENT, inv_id TEXT REFERENCES invoices, decision TEXT
  CHECK(decision IN ('approve','hold','reject')), reason TEXT, decided_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX ix_gr_line ON goods_receipts(po_line);
CREATE INDEX ix_inv_sup ON invoices(supplier_id, inv_date);
CREATE INDEX ix_msg_sup ON messages(supplier_id);
"""


def main(path=D / "procurement.db"):
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    for t in ("suppliers", "purchase_orders", "goods_receipts", "invoices", "messages"):
        rows = list(csv.DictReader(open(D / f"{t}.csv", encoding="utf-8-sig")))
        cols = list(rows[0])
        con.executemany(f"INSERT INTO {t}({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                        [[r[c] if r[c] != "" else None for c in cols] for r in rows])
    con.commit()
    print({t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in
           ("suppliers", "purchase_orders", "goods_receipts", "invoices", "messages")})


if __name__ == "__main__":
    main()
