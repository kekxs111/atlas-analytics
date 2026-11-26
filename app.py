"""ATLAS \u2013 \u00dcbungsdepot, Aladdin-inspiriert."""
from __future__ import annotations
import base64, json, warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from atlas_config import ALL_UNIVERSE, ASSET_CLASS
from atlas_risk import (
    average_pairwise_correlation, clear_market_caches, component_risk, equity_beta,
    get_last_price, historical_var_cvar, holdings_to_weights, max_drawdown,
    monte_carlo_portfolio, package_stats, portfolio_returns, prefetch_prices,
    stress_test, volatility_band, what_if_trade, HISTORICAL_EVENTS,
)
warnings.filterwarnings("ignore", category=FutureWarning)
st.set_page_config(page_title="ATLAS", page_icon="\U0001f310", layout="wide", initial_sidebar_state="expanded")
TZ = ZoneInfo("Europe/Berlin")
NOW = datetime.now(TZ)
SAVE_PATH = Path(__file__).resolve().parent / "atlas_save.json"
PRODUCTS = [
    {"ticker": "EUNL.DE", "name": "Welt-Aktien", "text": "Viele Firmen weltweit.", "risk": "Mittel"},
    {"ticker": "SPY", "name": "USA-Aktien", "text": "S&P 500.", "risk": "Mittel"},
    {"ticker": "QQQ", "name": "Tech-Aktien", "text": "Nasdaq-100.", "risk": "H\u00f6her"},
    {"ticker": "AGG", "name": "Anleihen", "text": "Ruhiger.", "risk": "Niedrig"},
    {"ticker": "GLD", "name": "Gold", "text": "Beimischung.", "risk": "Mittel"},
    {"ticker": "AAPL", "name": "Apple", "text": "Einzelaktie.", "risk": "H\u00f6her"},
    {"ticker": "MSFT", "name": "Microsoft", "text": "Einzelaktie.", "risk": "H\u00f6her"},
    {"ticker": "NVDA", "name": "NVIDIA", "text": "Einzelaktie.", "risk": "Hoch"},
]
PRODUCT_BY_T = {p["ticker"]: p for p in PRODUCTS}
NAMES = {**ALL_UNIVERSE, **{p["ticker"]: p["name"] for p in PRODUCTS}}
PACKAGES = {
    "Ruhig starten": {"desc": "Mehr Stabilit\u00e4t.", "parts": [("AGG", 0.5), ("EUNL.DE", 0.4), ("GLD", 0.1)]},
    "Ausgewogen (Empfehlung)": {"desc": "Welt + Anleihen + Gold.", "parts": [("EUNL.DE", 0.6), ("AGG", 0.25), ("GLD", 0.15)]},
    "Mehr Wachstum": {"desc": "Mehr Aktien.", "parts": [("EUNL.DE", 0.5), ("SPY", 0.3), ("QQQ", 0.2)]},
}
CLASS_SHOCKS = {
    "B\u00f6rse -20 %": {"Equity": -0.2, "Fixed Income": 0.02, "Commodity": -0.05, "Real Estate": -0.15, "Other": -0.1},
    "Crash -35 %": {"Equity": -0.35, "Fixed Income": 0.05, "Commodity": -0.15, "Real Estate": -0.3, "Other": -0.2},
    "Zinsen steigen": {"Equity": -0.05, "Fixed Income": -0.08, "Commodity": 0.0, "Real Estate": -0.1, "Other": -0.03},
    "Gold +15 %": {"GLD": 0.15, "IAU": 0.15},
}
def euro(x, d=2, signed=False):
    try: v = float(x)
    except Exception: return "\u2013"
    if v != v: return "\u2013"
    s = f"{v:,.{d}f} \u20ac".replace(",", "X").replace(".", ",").replace("X", ".")
    return ("+" + s) if signed and v > 0 else s
def aname(t): return NAMES.get(t, t)
def loss(f, b):
    if f != f or b != b: return "\u2013"
    return euro(-abs(f) * b, 0)
def export_state():
    return {"version": 3, "cash": float(st.session_state.get("cash", 10000)), "holdings": st.session_state.get("holdings", {}),
            "trades": st.session_state.get("trades", []), "seen_welcome": bool(st.session_state.get("seen_welcome", False)),
            "price_cache": st.session_state.get("price_cache", {})}
def apply_state(data):
    try: st.session_state.cash = float(data.get("cash", 10000))
    except Exception: st.session_state.cash = 10000.0
    clean = {}
    for t, h in (data.get("holdings") or {}).items():
        if isinstance(h, dict):
            try:
                q, a = float(h.get("qty", 0) or 0), float(h.get("avg_cost", 0) or 0)
                if q > 0: clean[str(t)] = {"qty": q, "avg_cost": a}
            except Exception: pass
    st.session_state.holdings = clean
    st.session_state.trades = data.get("trades") if isinstance(data.get("trades"), list) else []
    st.session_state.seen_welcome = bool(data.get("seen_welcome", False))
    if "price_cache" not in st.session_state: st.session_state.price_cache = {}
def persist():
    try: SAVE_PATH.write_text(json.dumps(export_state(), ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception: pass
def init_state():
    defaults = {"price_cache": {}, "holdings": {}, "cash": 10000.0, "trades": [], "seen_welcome": False}
    if "holdings" not in st.session_state:
        try:
            if SAVE_PATH.exists(): apply_state(json.loads(SAVE_PATH.read_text(encoding="utf-8")))
            else: raise FileNotFoundError
        except Exception:
            for k, v in defaults.items():
                st.session_state[k] = dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)
def snapshot():
    cash = float(st.session_state.cash); rows = []; prices = {}; invested = cost = 0.0
    for t, h in st.session_state.holdings.items():
        q = float(h.get("qty", 0) or 0); avg = float(h.get("avg_cost", 0) or 0)
        if q <= 0: continue
        px = get_last_price(t)
        if not (px == px and px > 0) and avg > 0: px = avg
        prices[t] = px; mv = q * px if px == px and px > 0 else float("nan")
        c = q * avg; pnl = (mv - c) if mv == mv else float("nan")
        invested += mv if mv == mv else 0; cost += c
        rows.append({"Was": aname(t), "K\u00fcrzel": t, "St\u00fcck": q, "Kurs": px, "Wert \u20ac": mv, "G/V \u20ac": pnl, "Anteil %": 0.0})
    nav = cash + invested
    for r in rows:
        if nav > 0 and r["Wert \u20ac"] == r["Wert \u20ac"]: r["Anteil %"] = r["Wert \u20ac"] / nav * 100
    df = pd.DataFrame(rows)
    if not df.empty: df = df.sort_values("Wert \u20ac", ascending=False)
    return cash, df, invested, nav, cost, prices
def do_buy(t, qty, px):
    n = qty * px; cash = float(st.session_state.cash)
    if n > cash + 1e-6: return False, f"Nur {cash:,.2f} \u20ac frei."
    h = st.session_state.holdings.get(t, {"qty": 0.0, "avg_cost": 0.0})
    oq, oc = float(h["qty"]), float(h["avg_cost"]); nq = oq + qty
    st.session_state.holdings[t] = {"qty": nq, "avg_cost": ((oq * oc) + n) / nq if nq else px}
    st.session_state.cash = cash - n
    st.session_state.trades.append({"Zeit": NOW.strftime("%d.%m.%Y %H:%M"), "Art": "Kauf", "Was": aname(t), "K\u00fcrzel": t, "St\u00fcck": qty, "Preis": px, "Betrag \u20ac": n})
    persist(); return True, f"Gekauft: {aname(t)} f\u00fcr {n:,.2f} \u20ac."
def do_sell(t, qty, px):
    h = st.session_state.holdings.get(t, {"qty": 0.0, "avg_cost": 0.0}); oq = float(h["qty"])
    if qty > oq + 1e-9: return False, f"Nur {oq:.4g} St\u00fcck."
    n = qty * px; nq = oq - qty
    if nq < 1e-9: st.session_state.holdings.pop(t, None)
    else: st.session_state.holdings[t] = {"qty": nq, "avg_cost": float(h["avg_cost"])}
    st.session_state.cash = float(st.session_state.cash) + n
    st.session_state.trades.append({"Zeit": NOW.strftime("%d.%m.%Y %H:%M"), "Art": "Verkauf", "Was": aname(t), "K\u00fcrzel": t, "St\u00fcck": qty, "Preis": px, "Betrag \u20ac": n})
    persist(); return True, f"Verkauft: {aname(t)}."
def buy_package(name, euro):
    parts = PACKAGES[name]["parts"]; prices = {}
    for t, _ in parts:
        px = get_last_price(t)
        if px != px or px <= 0: return False, f"Kurs {t} fehlt."
        prices[t] = px
    cash = float(st.session_state.cash)
    if euro > cash + 1e-6: return False, f"Nur {cash:,.2f} \u20ac frei."
    orders = []; total = 0.0
    for t, w in parts:
        q = (euro * w) / prices[t]; orders.append((t, q, prices[t])); total += q * prices[t]
    if total > cash + 1e-6: return False, f"Nur {cash:,.2f} \u20ac frei."
    for t, q, px in orders:
        ok, msg = do_buy(t, q, px)
        if not ok: return False, msg
    persist(); return True, f"Paket {name} f\u00fcr {euro:,.2f} \u20ac."
def div_status(df, nav):
    if df is None or df.empty or nav <= 0: return "\u26aa noch nichts", "Lege etwas an."
    m = float(df["Anteil %"].max()); n = len(df)
    if m >= 80: return "\U0001f534 zu einseitig", "\u00dcber 80 % in einer Sache."
    if m >= 50 and n <= 2: return "\U0001f7e1 etwas einseitig", "Gro\u00dfer Brocken."
    if n >= 3 and m < 50: return "\U0001f7e2 gut gestreut", "Mehrere Bausteine."
    return "\U0001f7e1 okay", "In Ordnung."
def commentary(nav, cash, invested, upnl, dl, w, vol=None, beta=None):
    if invested <= 0: return "Noch nichts angelegt. Starte mit dem ausgewogenen Paket."
    lines = [f"Etwa {invested/nav*100:.0f} % angelegt, {cash/nav*100:.0f} % Bargeld."]
    if upnl > 50: lines.append(f"Offener Gewinn ca. {upnl:,.0f} \u20ac.".replace(",", "."))
    elif upnl < -50: lines.append(f"Offener Verlust ca. {abs(upnl):,.0f} \u20ac.".replace(",", "."))
    else: lines.append("G/V nah an null.")
    lines.append(f"Streuung: {dl}.")
    if w:
        top = max(w, key=w.get); lines.append(f"Gr\u00f6\u00dfter Baustein: {aname(top)} ({w[top]*100:.0f} %).")
    if vol == vol and vol is not None:
        band = "ruhig" if vol < 0.12 else ("mittel" if vol < 0.22 else "unruhig")
        lines.append(f"Schwankung eher {band} (\u00b1{vol*100:.0f} % p.a.).")
    if beta == beta and beta is not None: lines.append(f"Beta S&P 500 ca. {beta:.2f}.")
    lines.append("\u00dcbungsdepot \u2013 keine Beratung.")
    return " ".join(lines)
init_state()
pref = list(st.session_state.holdings.keys()) + [p["ticker"] for p in PRODUCTS]
for p in PACKAGES.values(): pref.extend(t for t, _ in p["parts"])
if "prices_warmed" not in st.session_state:
    with st.spinner("Kurse \u2026"): prefetch_prices(pref)
    st.session_state.prices_warmed = True
cash, pos_df, invested, nav, cost_total, prices = snapshot()
upnl = invested - cost_total if cost_total else 0.0
has = not pos_df.empty
dl, dt = div_status(pos_df, nav)
weights = holdings_to_weights(st.session_state.holdings, prices)
with st.sidebar:
    st.title("\U0001f310 ATLAS"); st.caption("\u00dcbung \u2013 kein echtes Geld")
    page = st.radio("Men\u00fc", ["\U0001f3e0 Start", "\U0001f6d2 Anlegen", "\U0001f4c9 Risiko", "\u2696 Vergleich", "\u2753 Hilfe"], label_visibility="collapsed")
    st.divider(); st.metric("Gesamtwert", euro(nav)); st.caption(f"Bargeld: {euro(cash)}")
    if has: st.caption(("\U0001f7e2 " if upnl >= 0 else "\U0001f534 ") + f"G/V: {euro(upnl, signed=True)}")
    st.caption(f"Streuung: {dl}")
    if st.button("\U0001f504 Kurse"):
        clear_market_caches(); st.session_state.price_cache = {}; st.session_state.pop("prices_warmed", None); st.rerun()
    st.divider(); st.markdown("### \U0001f4be Speichern")
    st.download_button("Datei speichern", data=json.dumps(export_state(), ensure_ascii=False, indent=2),
                       file_name="atlas_depot.json", mime="application/json", use_container_width=True, type="primary")
    up = st.file_uploader("Datei laden", type=["json"], label_visibility="collapsed")
    if up is not None:
        sig = f"{up.name}:{getattr(up,'size',0)}"
        if st.session_state.get("_us") != sig:
            try:
                data = json.loads(up.getvalue().decode("utf-8"))
                if isinstance(data, dict) and "cash" in data:
                    apply_state(data); persist(); st.session_state._us = sig; st.success("Geladen."); st.rerun()
                else: st.error("Ung\u00fcltig.")
            except Exception: st.error("Fehler.")
    st.caption(NOW.strftime("%d.%m.%Y %H:%M"))
if page == "\U0001f3e0 Start":
    st.header("\u00dcbungs-Depot"); st.write("**10.000 \u20ac Spielgeld.**")
    a,b,c,d = st.columns(4)
    a.metric("Gesamt", euro(nav)); b.metric("Bargeld", euro(cash)); c.metric("Investiert", euro(invested)); d.metric("G/V", euro(upnl, signed=True))
    st.progress(min(1.0, max(0.0, (invested/nav if nav else 0))), text=f"Angelegt {(invested/nav*100 if nav else 0):.0f} %")
    st.caption(f"**Streuung:** {dl} \u2014 {dt}")
    vol = beta = None
    if weights:
        try:
            pr, _ = portfolio_returns(weights, "3y")
            if pr is not None and not getattr(pr, "empty", True) and len(pr) > 40:
                vol = float(pr.std(ddof=1) * (252 ** 0.5))
            beta = equity_beta(weights, "SPY", "3y")
        except Exception: pass
    with st.container(border=True):
        st.markdown("**\U0001f4cb Depot-Kommentar**")
        st.write(commentary(nav, cash, invested, upnl, dl, weights, vol, beta))
    if not has:
        amt = min(2000.0, max(100.0, cash)); c1,c2,c3 = st.columns(3)
        if c1.button(f"Ausgewogen \u00b7 {amt:,.0f} \u20ac", type="primary", use_container_width=True):
            ok, msg = buy_package("Ausgewogen (Empfehlung)", amt); (st.success if ok else st.error)(msg)
            if ok: st.balloons(); st.rerun()
        if c2.button(f"Ruhig \u00b7 {amt:,.0f} \u20ac", use_container_width=True):
            ok, msg = buy_package("Ruhig starten", amt); (st.success if ok else st.error)(msg)
            if ok: st.rerun()
        if c3.button(f"Wachstum \u00b7 {amt:,.0f} \u20ac", use_container_width=True):
            ok, msg = buy_package("Mehr Wachstum", amt); (st.success if ok else st.error)(msg)
            if ok: st.rerun()
    else:
        st.dataframe(pos_df, use_container_width=True, hide_index=True)
elif page == "\U0001f6d2 Anlegen":
    st.header("Anlegen"); st.write(f"Frei: **{euro(cash)}**")
    t1,t2,t3 = st.tabs(["Paket", "Einzeltitel", "Verkaufen"])
    with t1:
        euro_amt = st.number_input("Betrag \u20ac", min_value=100.0, max_value=max(100.0, float(cash)), value=min(2000.0, max(100.0, float(cash))), step=100.0) if cash >= 100 else 0.0
        for name, info in PACKAGES.items():
            with st.container(border=True):
                st.markdown(f"**{name}**"); st.write(info["desc"])
                if cash >= 100 and st.button(f"Kaufen: {name}", key=f"p_{name}"):
                    ok, msg = buy_package(name, euro_amt); (st.success if ok else st.error)(msg)
                    if ok: st.rerun()
    with t2:
        for p in PRODUCTS:
            if st.button(f"{p['name']} ({p['ticker']})", key=f"s_{p['ticker']}"):
                st.session_state.pick = p["ticker"]; st.rerun()
        t = st.session_state.get("pick")
        if t:
            px = get_last_price(t)
            if px == px and px > 0:
                e = st.number_input("\u20ac", min_value=1.0, max_value=max(1.0, cash), value=min(500.0, max(1.0, cash)), key="be")
                if st.button("Kaufen", type="primary"):
                    ok, msg = do_buy(t, e/px, px); (st.success if ok else st.error)(msg)
                    if ok: st.rerun()
    with t3:
        owned = [t for t,h in st.session_state.holdings.items() if float(h.get("qty",0))>0]
        if not owned: st.info("Nichts zu verkaufen.")
        else:
            t = st.selectbox("Titel", owned, format_func=lambda x: f"{aname(x)} ({st.session_state.holdings[x]['qty']:.4g})")
            px = get_last_price(t); mq = float(st.session_state.holdings[t]["qty"])
            if px == px:
                step = 0.01 if mq >= 0.02 else max(mq/10, 1e-6)
                qty = st.slider("St\u00fcck", float(step), float(mq), float(mq), float(step))
                if st.button("Verkaufen", type="primary"):
                    ok, msg = do_sell(t, qty, px); (st.success if ok else st.error)(msg)
                    if ok: st.rerun()
elif page == "\U0001f4c9 Risiko":
    st.header("Risiko (Aladdin-Stil)"); st.caption(f"{dl} \u2014 {dt}")
    if not weights or invested <= 0: st.warning("Lege zuerst etwas an.")
    else:
        with st.spinner("Rechne \u2026"):
            pr, rm = portfolio_returns(weights, "3y")
        if pr is not None and not getattr(pr, "empty", True):
            vol = float(pr.std(ddof=1)*(252**0.5)); hv, hc = historical_var_cvar(pr, 0.05); mdd = max_drawdown(pr)
            st.subheader(f"Ampel: {volatility_band(vol)}")
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Schwankung", f"\u00b1 {vol*100:.0f} %"); m2.metric("Schlechter Tag", loss(hv, invested))
            m3.metric("Sehr schlecht", loss(hc, invested))
            ac = average_pairwise_correlation(rm); m4.metric("\u00d8 Korrelation", f"{ac:.2f}" if ac==ac else "\u2013")
            try: beta = equity_beta(weights, "SPY", "3y")
            except Exception: beta = float("nan")
            if beta == beta: st.metric("Beta S&P 500", f"{beta:.2f}")
            ctr = component_risk(weights, rm)
            if not ctr.empty:
                st.subheader("Risiko-Beitrag")
                st.dataframe(pd.DataFrame({"Was":[aname(str(x)) for x in ctr["Ticker"]], "Geld %":ctr["Gewicht %"].round(1), "Risiko %":ctr["Risk Contribution %"].round(1)}), use_container_width=True, hide_index=True)
            mc = monte_carlo_portfolio(pr, 3000, 252)
            if not mc.empty:
                fr = mc["Final Return"].dropna()
                st.subheader("Monte-Carlo 1 Jahr")
                c1,c2,c3 = st.columns(3)
                c1.metric("5 %", f"{fr.quantile(0.05)*100:+.0f} %"); c2.metric("50 %", f"{fr.quantile(0.5)*100:+.0f} %"); c3.metric("95 %", f"{fr.quantile(0.95)*100:+.0f} %")
        st.subheader("Szenarien")
        rows = [{"Szenario": lab, "Wirkung %": round(float(stress_test(weights, sh)["portfolio_impact"])*100,1)} for lab, sh in CLASS_SHOCKS.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.subheader("Historische Krisen")
        hrows = [{"Krise": lab, "Wirkung %": round(float(stress_test(weights, sh)["portfolio_impact"])*100,1), "Euro": euro(float(stress_test(weights, sh)["portfolio_impact"])*invested, 0, True)} for lab, sh in HISTORICAL_EVENTS.items()]
        hdf = pd.DataFrame(hrows).sort_values("Wirkung %")
        st.dataframe(hdf, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(hdf, x="Krise", y="Wirkung %"), use_container_width=True)
        st.subheader("What-if Order")
        wi_t = st.selectbox("Titel", sorted(set(list(weights)+[p["ticker"] for p in PRODUCTS])), format_func=lambda x: f"{aname(x)} ({x})")
        wi_d = st.radio("Richtung", ["Kaufen", "Verkaufen"], horizontal=True)
        wi_p = st.slider("% vom Depot", 1, 30, 10)/100.0
        if st.button("Berechnen"):
            wi = what_if_trade(weights, wi_t, wi_p if wi_d=="Kaufen" else -wi_p, "3y")
            c1,c2 = st.columns(2)
            with c1:
                st.markdown("**Vorher**")
                if wi["vol_before"]==wi["vol_before"]: st.write(f"\u00b1 {wi['vol_before']*100:.0f} %")
            with c2:
                st.markdown("**Nachher**")
                if wi["vol_after"]==wi["vol_after"]: st.write(f"\u00b1 {wi['vol_after']*100:.0f} %")
elif page == "\u2696 Vergleich":
    st.header("Vergleich")
    names = list(PACKAGES)
    if has: names = ["Mein Depot"] + names
    l,r = st.columns(2); left = l.selectbox("Links", names, index=min(1,len(names)-1)); right = r.selectbox("Rechts", names, index=0)
    def mix(n):
        return weights if n=="Mein Depot" else {t:w for t,w in PACKAGES[n]["parts"]}
    if st.button("Vergleichen", type="primary"):
        for col, name in ((l,left),(r,right)):
            with col:
                st.subheader(name); w = mix(name)
                st.write(" + ".join(f"{int(v*100)}% {aname(t)}" for t,v in w.items()))
                s = package_stats(w, "5y")
                if s["ann"]==s["ann"]: st.metric("Rendite p.a.", f"{s['ann']*100:.1f} %")
                if s["vol"]==s["vol"]: st.metric("Schwankung", f"\u00b1 {s['vol']*100:.0f} %")
else:
    st.header("Hilfe")
    st.markdown("""
**Aladdin-Ideen in ATLAS:** Risiko-Ampel, VaR/CVaR, Monte-Carlo, historische Krisen (2008, COVID, Zinswende),
What-if vor Orders, Risiko-Beitrag, Depot-Kommentar, Beta.\n\nKein echtes Geld. Speichern: Datei links herunterladen.
""")
    if st.button("Zur\u00fccksetzen", type="primary"):
        st.session_state.holdings={}; st.session_state.cash=10000.0; st.session_state.trades=[]; st.session_state.price_cache={}
        st.session_state.pop("prices_warmed", None); persist(); st.rerun()
st.caption("ATLAS \u00b7 Aladdin-inspiriert \u00b7 kein echtes Geld")
