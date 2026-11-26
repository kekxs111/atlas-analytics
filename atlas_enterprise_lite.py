"""ATLAS Enterprise-Lite: Anfänger-Version von OMS, Compliance, Privatmärkte, Faktoren, Multi-Depots."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timedelta

PRIVATE_MARKETS: dict[str, dict[str, Any]] = {
    "PM-WOHN": {
        "name": "Wohnimmobilien (Übung)",
        "text": "Vereinfachtes Immobilien-Paket. Geld ist länger gebunden.",
        "risk": "Mittel", "lockup_months": 12, "expected_return": 0.05,
        "liquidity": "niedrig", "asset_class": "Real Estate", "demo_price": 100.0,
    },
    "PM-PE": {
        "name": "Unternehmensbeteiligung (Übung)",
        "text": "Wie private Firmen-Anteile. Sehr langfristig gedacht.",
        "risk": "Hoch", "lockup_months": 36, "expected_return": 0.08,
        "liquidity": "sehr niedrig", "asset_class": "Private Equity", "demo_price": 100.0,
    },
    "PM-INFRA": {
        "name": "Infrastruktur (Übung)",
        "text": "Straßen, Energie, Netze – ruhiger, aber gebunden.",
        "risk": "Mittel", "lockup_months": 24, "expected_return": 0.055,
        "liquidity": "niedrig", "asset_class": "Infrastructure", "demo_price": 100.0,
    },
}

FACTOR_LABELS = {
    "equity": "Aktien", "rates": "Zinsen", "credit": "Kredit",
    "commodity": "Rohstoffe", "fx": "Währung",
}

FACTOR_MAP: dict[str, dict[str, float]] = {
    "Equity": {"equity": 1.0, "rates": 0.1, "credit": 0.1, "commodity": 0.0, "fx": 0.3},
    "Fixed Income": {"equity": 0.05, "rates": 1.0, "credit": 0.5, "commodity": 0.0, "fx": 0.2},
    "Commodity": {"equity": 0.1, "rates": 0.1, "credit": 0.0, "commodity": 1.0, "fx": 0.2},
    "Real Estate": {"equity": 0.4, "rates": 0.5, "credit": 0.2, "commodity": 0.0, "fx": 0.1},
    "Private Equity": {"equity": 0.9, "rates": 0.2, "credit": 0.3, "commodity": 0.0, "fx": 0.2},
    "Infrastructure": {"equity": 0.3, "rates": 0.6, "credit": 0.3, "commodity": 0.1, "fx": 0.1},
    "Other": {"equity": 0.5, "rates": 0.2, "credit": 0.2, "commodity": 0.1, "fx": 0.2},
}

DEFAULT_BOOKS = ["Haupt-Depot", "Sparziel", "Spielwiese"]
DEFAULT_RULES: dict[str, Any] = {
    "max_single_pct": 40.0, "max_equity_pct": 90.0, "max_private_pct": 25.0,
    "min_cash_pct": 0.0, "block_on_red": False,
}


def ensure_enterprise(state: dict) -> dict:
    if not isinstance(state, dict):
        return state
    books = state.get("books")
    if not isinstance(books, dict) or not books:
        books = {
            "Haupt-Depot": {
                "cash": float(state.get("cash", 10000) or 10000),
                "holdings": dict(state.get("holdings") or {}),
                "trades": list(state.get("trades") or []),
                "realized": float(state.get("realized") or 0),
            },
            "Sparziel": {"cash": 0.0, "holdings": {}, "trades": [], "realized": 0.0},
            "Spielwiese": {"cash": 0.0, "holdings": {}, "trades": [], "realized": 0.0},
        }
        state["books"] = books
        state["active_book"] = "Haupt-Depot"
    if state.get("active_book") not in state["books"]:
        state["active_book"] = next(iter(state["books"]))
    if "orders" not in state or not isinstance(state["orders"], list):
        state["orders"] = []
    if "rules" not in state or not isinstance(state["rules"], dict):
        state["rules"] = dict(DEFAULT_RULES)
    else:
        for k, v in DEFAULT_RULES.items():
            state["rules"].setdefault(k, v)
    if "lockups" not in state or not isinstance(state["lockups"], dict):
        state["lockups"] = {}
    return state


def sync_active_from_book(state: dict) -> None:
    ensure_enterprise(state)
    book = state["books"][state["active_book"]]
    state["cash"] = float(book.get("cash", 0) or 0)
    state["holdings"] = dict(book.get("holdings") or {})
    state["trades"] = list(book.get("trades") or [])
    state["realized"] = float(book.get("realized") or 0)


def sync_book_from_active(state: dict) -> None:
    ensure_enterprise(state)
    name = state["active_book"]
    state["books"][name] = {
        "cash": float(state.get("cash", 0) or 0),
        "holdings": dict(state.get("holdings") or {}),
        "trades": list(state.get("trades") or []),
        "realized": float(state.get("realized") or 0),
    }


def switch_book(state: dict, name: str):
    ensure_enterprise(state)
    if name not in state["books"]:
        return False, f"Depot „{name}“ gibt es nicht."
    sync_book_from_active(state)
    state["active_book"] = name
    sync_active_from_book(state)
    return True, f"Aktives Depot: {name}"


def add_book(state: dict, name: str, seed_cash: float = 0.0):
    ensure_enterprise(state)
    name = (name or "").strip()[:40]
    if not name:
        return False, "Name fehlt."
    if name in state["books"]:
        return False, "Name schon vergeben."
    if len(state["books"]) >= 8:
        return False, "Maximal 8 Übungs-Depots."
    sync_book_from_active(state)
    state["books"][name] = {"cash": float(seed_cash), "holdings": {}, "trades": [], "realized": 0.0}
    state["active_book"] = name
    sync_active_from_book(state)
    return True, f"Neues Depot „{name}“ angelegt."


def compliance_check(state, values_eur, cash, asset_class, proposed_ticker=None, proposed_eur=0.0):
    rules = {**DEFAULT_RULES, **(state.get("rules") or {})}
    total = cash + sum(values_eur.values())
    if proposed_ticker and proposed_eur > 0:
        values_eur = dict(values_eur)
        values_eur[proposed_ticker] = values_eur.get(proposed_ticker, 0.0) + proposed_eur
        cash = max(0.0, cash - proposed_eur)
        total = cash + sum(values_eur.values())
    if total <= 0:
        return {"level": "green", "ok": True, "messages": ["Noch kein Bestand."], "details": {}}
    max_single = 0.0
    max_name = ""
    equity = private = 0.0
    for t, v in values_eur.items():
        share = v / total * 100
        if share > max_single:
            max_single, max_name = share, t
        ac = asset_class.get(t, "Other")
        if ac == "Equity":
            equity += share
        if t in PRIVATE_MARKETS or ac in ("Private Equity", "Infrastructure"):
            private += share
    msgs = []
    level = "green"
    if max_single > float(rules["max_single_pct"]):
        level = "red"
        msgs.append(f"Zu viel in einem Titel: {max_name} ≈ {max_single:.0f} % (Limit {rules['max_single_pct']:.0f} %).")
    elif max_single > float(rules["max_single_pct"]) * 0.85:
        level = "yellow"
        msgs.append(f"Ein Titel ist schon groß: {max_name} ≈ {max_single:.0f} %.")
    if equity > float(rules["max_equity_pct"]):
        level = "red"
        msgs.append(f"Aktien-Anteil ≈ {equity:.0f} % (Limit {rules['max_equity_pct']:.0f} %).")
    if private > float(rules["max_private_pct"]):
        level = "red"
        msgs.append(f"Privatmärkte ≈ {private:.0f} % (Limit {rules['max_private_pct']:.0f} %).")
    elif private > float(rules["max_private_pct"]) * 0.8 and level == "green":
        level = "yellow"
        msgs.append(f"Privatmärkte schon spürbar: ≈ {private:.0f} %.")
    if not msgs:
        msgs.append("Alles im grünen Bereich der Übungs-Regeln.")
    return {
        "level": level,
        "ok": level != "red" or not rules.get("block_on_red", False),
        "messages": msgs,
        "details": {"max_single_pct": max_single, "max_single_name": max_name,
                    "equity_pct": equity, "private_pct": private, "cash_pct": cash / total * 100},
    }


def factor_exposures(values_eur, asset_class):
    total = sum(values_eur.values())
    if total <= 0:
        return [{"Faktor": FACTOR_LABELS[k], "Exposure %": 0.0, "key": k} for k in FACTOR_LABELS]
    acc = {k: 0.0 for k in FACTOR_LABELS}
    for t, v in values_eur.items():
        w = v / total
        ac = asset_class.get(t, "Other")
        if t in PRIVATE_MARKETS:
            ac = PRIVATE_MARKETS[t].get("asset_class", ac)
        fmap = FACTOR_MAP.get(ac, FACTOR_MAP["Other"])
        for fk, fw in fmap.items():
            acc[fk] = acc.get(fk, 0.0) + w * fw
    s = sum(acc.values()) or 1.0
    rows = [{"Faktor": label, "Exposure %": round(acc.get(k, 0.0) / s * 100, 1), "key": k}
            for k, label in FACTOR_LABELS.items()]
    rows.sort(key=lambda r: -r["Exposure %"])
    return rows


def place_order(state, side, ticker, name, euro, when):
    ensure_enterprise(state)
    side = "buy" if side.lower().startswith("k") or side.lower() == "buy" else "sell"
    if euro <= 0:
        return False, "Betrag muss positiv sein."
    oid = f"O{len(state['orders'])+1:04d}"
    state["orders"].append({
        "id": oid, "side": side, "ticker": ticker, "name": name,
        "euro": float(euro), "status": "wartend", "created": when,
        "filled_at": "", "book": state.get("active_book", "Haupt-Depot"),
    })
    state["orders"] = state["orders"][-50:]
    return True, f"Order {oid} liegt bereit (noch nicht ausgeführt)."


def execute_order(state, order_id, price_fn, buy_fn, sell_fn, when):
    ensure_enterprise(state)
    order = None
    for o in state["orders"]:
        if o.get("id") == order_id and o.get("status") == "wartend":
            order = o
            break
    if not order:
        return False, "Order nicht gefunden oder schon erledigt."
    book = order.get("book") or state.get("active_book")
    if book != state.get("active_book") and book in state.get("books", {}):
        switch_book(state, book)
    t = order["ticker"]
    euro = float(order["euro"])
    px = float(price_fn(t))
    if px != px or px <= 0:
        if t in PRIVATE_MARKETS:
            px = float(PRIVATE_MARKETS[t]["demo_price"])
        else:
            return False, "Kurs fehlt – Order bleibt wartend."
    if order["side"] == "buy":
        qty = euro / px
        ok, msg = buy_fn(state, t, qty, px, order.get("name") or t, when)
        if ok and t in PRIVATE_MARKETS:
            months = int(PRIVATE_MARKETS[t].get("lockup_months") or 0)
            if months > 0:
                unlock = (datetime.utcnow() + timedelta(days=30 * months)).strftime("%Y-%m-%d")
                state.setdefault("lockups", {})[t] = unlock
    else:
        h = (state.get("holdings") or {}).get(t, {})
        qty_have = float(h.get("qty") or 0)
        qty = min(qty_have, euro / px) if px > 0 else 0
        if t in PRIVATE_MARKETS:
            unlock = (state.get("lockups") or {}).get(t)
            if unlock and unlock > when[:10]:
                return False, f"Sperre bis {unlock} – Privatmarkt darf noch nicht verkauft werden."
        ok, msg = sell_fn(state, t, qty, px, order.get("name") or t, when)
    if ok:
        order["status"] = "ausgeführt"
        order["filled_at"] = when
        sync_book_from_active(state)
    return ok, msg


def cancel_order(state, order_id):
    ensure_enterprise(state)
    for o in state["orders"]:
        if o.get("id") == order_id and o.get("status") == "wartend":
            o["status"] = "storniert"
            return True, f"Order {order_id} storniert."
    return False, "Nichts zu stornieren."


def private_price(ticker: str) -> float:
    if ticker in PRIVATE_MARKETS:
        return float(PRIVATE_MARKETS[ticker]["demo_price"])
    return float("nan")
