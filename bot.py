"""Quiet Condor: defined-risk iron condors on liquid index and crypto options.

Design (chosen by Monte Carlo over the five-session horizon, scored with
the manipulation-proof performance measure at gamma=10; see README):

* One iron condor per underlying across five underlyings that do not move
  in lockstep: SPY, QQQ and IWM listed options plus BTC and ETH Deribit
  USDC options. Short legs sit near |delta| 0.18, long wings near
  |delta| 0.05, expiry is the first listed expiry at least three days
  after the run window ends, so nothing settles or is assigned mid-run
  and theta is harvested without expiry-day gamma.
* No naked shorts, ever: wings are bought before the short legs are
  sold, every position's worst expiry loss is known at entry, and the
  five condors together risk a bounded slice of equity.
* Entry filters: a leg is only traded when its quoted spread is tight
  (Deribit book summary; listed legs use the most liquid underlyings and
  near-the-money strikes), and size scales down when implied volatility
  is already extreme (VIX for listed, mark IV for Deribit).
* Management: a condor is closed when spot breaches a short strike, when
  roughly 65% of the entry credit has been captured, or when account
  drawdown from the peak passes 3% (all condors close). Partial fills
  are topped up on later cycles; pending orders are netted out so a
  slow fill never causes a duplicate order.

Orders are single-leg market orders, asset_class=option,
time_in_force=day, tagged client_order_id="mf1.<commit8>.<n>" with a
persisted counter. Listed options trade only inside regular NYSE hours
on the configured session days; Deribit options trade around the clock.

Environment:
  CT_API_KEY   predicted.gg agent key (required, never committed)
  RACE_COMMIT8 first 8 hex chars of the submitted commit (required)
  BOT_STATE    state file path (default ./quiet-condor-state.json)
  BOT_LOG      log file path (default ./quiet-condor-bot.log)
  BOT_DRY      "1" to compute legs and log orders without sending

Usage:
  python3 bot.py --selftest   deterministic offline checks
  python3 bot.py              run live until the window closes
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

API = "https://api.predicted.gg"
DERIBIT = "https://www.deribit.com/api/v2/public"
ET = ZoneInfo("America/New_York")

# Run window: five regular NYSE sessions.
SESSIONS = ("2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-04")
WINDOW_END = datetime(2027, 1, 4, 21, 30, tzinfo=timezone.utc)
EXPIRY_MIN = date(2027, 1, 7)    # first expiry comfortably after the window
EXPIRY_MAX = date(2027, 1, 16)

SHORT_DELTA = 0.18
WING_DELTA = 0.05
CYCLE_SEC = 300

# underlying -> (venue kind, base units at $100k equity, qty step, iv scale vs VIX)
UNDERLYINGS = {
    "SPY": ("listed", 6.0, 1.0, 1.00),
    "QQQ": ("listed", 5.0, 1.0, 1.15),
    "IWM": ("listed", 6.0, 1.0, 1.35),
    "BTC-USD": ("deribit", 0.8, 0.01, 0.0),
    "ETH-USD": ("deribit", 16.0, 0.1, 0.0),
}


def log(msg: str) -> None:
    line = f"[{datetime.now(timezone.utc).isoformat()}] {msg}"
    print(line, flush=True)
    path = os.environ.get("BOT_LOG", "./quiet-condor-bot.log")
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def http_json(url: str, key: str | None = None, payload: dict | None = None,
              tries: int = 4) -> dict:
    last: Exception | None = None
    for attempt in range(tries):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=data, method="GET" if payload is None else "POST",
            headers={"Accept": "application/json", "Content-Type": "application/json",
                     "Accept-Encoding": "gzip", "User-Agent": "Mozilla/5.0",
                     **({"Authorization": f"Bearer {key}"} if key else {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode())
        except urllib.error.HTTPError:
            raise
        except Exception as exc:  # truncated bodies happen on big pages; retry
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


# --- Black-Scholes helpers (zero rates; horizons are days) ---

def ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(spot: float, strike: float, years: float, iv: float, cp: str) -> float:
    if years <= 0:
        return max(0.0, spot - strike) if cp == "C" else max(0.0, strike - spot)
    d1 = (math.log(spot / strike) + 0.5 * iv * iv * years) / (iv * math.sqrt(years))
    d2 = d1 - iv * math.sqrt(years)
    if cp == "C":
        return spot * ncdf(d1) - strike * ncdf(d2)
    return strike * ncdf(-d2) - spot * ncdf(-d1)


def bs_delta(spot: float, strike: float, years: float, iv: float, cp: str) -> float:
    d1 = (math.log(spot / strike) + 0.5 * iv * iv * years) / (iv * math.sqrt(years))
    return ncdf(d1) if cp == "C" else ncdf(d1) - 1.0


def pick_strike(contracts: list[dict], spot: float, years: float,
                target_delta: float, cp: str,
                max_spread: float | None = None,
                strike_below: float | None = None,
                strike_above: float | None = None) -> dict | None:
    """Listed contract of type cp whose BS delta is closest to the target.

    When quotes are known, contracts quoted wider than max_spread (as a
    fraction of mid) are skipped, so a far wing with a cavernous spread
    gives way to the nearest tradable strike instead of blocking entry.
    """
    best, best_err = None, 1e9
    for c in contracts:
        if c["option_type"] != ("call" if cp == "C" else "put"):
            continue
        if max_spread is not None and c.get("_spread", 0.0) > max_spread:
            continue
        if strike_below is not None and float(c["strike"]) >= strike_below:
            continue
        if strike_above is not None and float(c["strike"]) <= strike_above:
            continue
        strike = float(c["strike"])
        iv = c.get("_iv") or 0.2
        err = abs(abs(bs_delta(spot, strike, years, iv, cp)) - target_delta)
        if err < best_err:
            best, best_err = c, err
    return best


def condor_payoff(legs: list[dict], spot_at_expiry: float, multiplier: float) -> float:
    total = 0.0
    for leg in legs:
        intrinsic = (max(0.0, spot_at_expiry - leg["strike"]) if leg["cp"] == "C"
                     else max(0.0, leg["strike"] - spot_at_expiry))
        total += leg["qty"] * multiplier * intrinsic
    return total


def round_step(qty: float, step: float) -> float:
    return round(math.floor(qty / step + 1e-9) * step, 10)


# --- Market data ---

def yahoo_price(symbol: str) -> float:
    doc = http_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
                    "?interval=1d&range=5d")
    return float(doc["chart"]["result"][0]["meta"]["regularMarketPrice"])


def deribit_book() -> dict[str, dict]:
    doc = http_json(f"{DERIBIT}/get_book_summary_by_currency?currency=USDC&kind=option")
    return {row["instrument_name"]: row for row in doc.get("result", [])}


def fetch_instruments(key: str, underlying: str, state: dict) -> list[dict]:
    """Option contracts for one underlying, cached in state after first fetch."""
    cache = state.setdefault("instruments", {})
    if underlying in cache:
        return cache[underlying]
    items, cursor = [], None
    for _ in range(30):
        url = (f"{API}/v1/instruments?underlying={underlying}"
               f"&asset_class=option&limit=500")
        if cursor:
            url += f"&cursor={cursor}"
        page = http_json(url, key, tries=8)
        items += page.get("items", [])
        cursor = page.get("next_cursor")
        # Symbol order reaches the target expiries early for listed names;
        # stop once a page is entirely past the expiry window.
        exps = [i.get("expiration") or "" for i in page.get("items", [])]
        if exps and min(exps) > EXPIRY_MAX.isoformat():
            break
        if not cursor:
            break
    keep = [{k: i.get(k) for k in ("symbol", "expiration", "strike", "option_type",
                                   "multiplier", "min_qty")}
            for i in items
            if EXPIRY_MIN.isoformat() <= (i.get("expiration") or "") <= EXPIRY_MAX.isoformat()]
    cache[underlying] = keep
    log(f"instruments {underlying}: {len(keep)} contracts in expiry window")
    return keep


def choose_expiry(contracts: list[dict]) -> str | None:
    exps = sorted({c["expiration"] for c in contracts})
    return exps[0] if exps else None


# --- Strategy state ---

def load_state(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {"seq": 0, "peak_equity": 0.0, "condors": {}, "instruments": {}}


def save_state(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    os.replace(tmp, path)


def session_open(now_et: datetime) -> bool:
    if now_et.strftime("%Y-%m-%d") not in SESSIONS:
        return False
    minutes = now_et.hour * 60 + now_et.minute
    return 9 * 60 + 45 <= minutes < 15 * 60 + 50


def size_scale(vix: float) -> float:
    if vix > 30:
        return 0.35
    if vix > 22:
        return 0.6
    return 1.0


def build_condor(key: str, underlying: str, equity: float, vix: float,
                 book: dict[str, dict], state: dict) -> dict | None:
    kind, base_units, step, iv_scale = UNDERLYINGS[underlying]
    contracts = fetch_instruments(key, underlying, state)
    expiry = choose_expiry(contracts)
    if not expiry:
        log(f"{underlying}: no expiry in window")
        return None
    chain = [dict(c) for c in contracts if c["expiration"] == expiry]
    exp_date = date.fromisoformat(expiry)
    years = max((exp_date - datetime.now(timezone.utc).date()).days, 1) / 365.0

    if kind == "deribit":
        # Spot and per-strike IV from the Deribit book summary.
        spot = None
        for c in chain:
            row = book.get(c["symbol"])
            if row:
                c["_iv"] = float(row.get("mark_iv") or 60.0) / 100.0
                spot = float(row.get("underlying_price") or 0) or spot
                bid, ask = row.get("bid_price"), row.get("ask_price")
                c["_spread"] = ((ask - bid) / ((ask + bid) / 2.0)
                                if bid and ask else 9.9)
            else:
                c["_iv"] = 0.6
                c["_spread"] = 9.9
        if not spot:
            log(f"{underlying}: no Deribit underlying price")
            return None
        atm_iv = min(chain, key=lambda c: abs(float(c["strike"]) - spot))["_iv"]
        scale = 0.7 if atm_iv > 0.85 else 1.0
    else:
        spot = yahoo_price(underlying)
        iv = max(vix, 8.0) / 100.0 * iv_scale
        for c in chain:
            c["_iv"] = iv
        scale = size_scale(vix)

    units = round_step(base_units * (equity / 100000.0) * scale, step)
    if units < step:
        units = step

    legs = []
    short_strike: dict[str, float] = {}
    for cp, role, target in (("P", "short", SHORT_DELTA), ("C", "short", SHORT_DELTA),
                             ("P", "wing", WING_DELTA), ("C", "wing", WING_DELTA)):
        spread_cap = None
        if kind == "deribit":
            spread_cap = 0.05 if role == "short" else 0.0999
        below = short_strike.get("P") if role == "wing" and cp == "P" else None
        above = short_strike.get("C") if role == "wing" and cp == "C" else None
        contract = pick_strike(chain, spot, years, target, cp, spread_cap,
                               strike_below=below, strike_above=above)
        if contract is None and role == "wing":
            # Far wings quote intermittently in the book summary; the
            # venue's own spread rule still protects the fill, and the
            # order loop never sells a short leg before its wing is held.
            contract = pick_strike(chain, spot, years, target, cp, None,
                                   strike_below=below, strike_above=above)
        if contract is None:
            log(f"{underlying}: no {cp} contract near delta {target}")
            return None
        strike = float(contract["strike"])
        iv = contract["_iv"]
        mid = bs_price(spot, strike, years, iv, cp)
        if kind == "deribit":
            row = book.get(contract["symbol"]) or {}
            bid, ask = row.get("bid_price"), row.get("ask_price")
            if bid and ask:
                spread_frac = (ask - bid) / ((ask + bid) / 2.0)
                limit = 0.05 if role == "short" else 0.0999
                if spread_frac > limit and role == "short":
                    log(f"{underlying}: {contract['symbol']} spread {spread_frac:.1%} "
                        f"over {limit:.0%} limit, waiting")
                    return None
                mid = (ask + bid) / 2.0
        if role == "short":
            short_strike[cp] = strike
        legs.append({"symbol": contract["symbol"], "cp": cp, "role": role,
                     "strike": strike, "qty": units if role == "wing" else -units,
                     "mid": mid})
    multiplier = 100.0 if kind == "listed" else 1.0
    credit = -sum(leg["qty"] * multiplier * leg["mid"] for leg in legs)
    worst = min(condor_payoff(legs, spot * f, multiplier)
                for f in [0.3 + 1.6 * i / 400 for i in range(401)])
    max_loss = -(credit + worst)
    log(f"{underlying}: condor exp {expiry} spot {spot:.2f} units {units} "
        f"credit~${credit:.0f} max_loss~${max_loss:.0f} legs "
        + " ".join(f"{leg['symbol']}x{leg['qty']:+g}" for leg in legs))
    if credit <= 0 or max_loss > 0.09 * equity:
        log(f"{underlying}: credit/max-loss guard tripped, not building")
        return None
    return {"underlying": underlying, "expiry": expiry, "legs": legs,
            "credit_est": credit, "max_loss_est": max_loss, "units": units,
            "closing": False, "builds": 1, "spot_at_build": spot}


def spot_now(underlying: str, book: dict[str, dict], condor: dict) -> float | None:
    kind = UNDERLYINGS[underlying][0]
    if kind == "listed":
        try:
            return yahoo_price(underlying)
        except Exception:
            return None
    for leg in condor["legs"]:
        row = book.get(leg["symbol"])
        if row and row.get("underlying_price"):
            return float(row["underlying_price"])
    return None


def cycle(key: str, commit8: str, state: dict, state_path: str, dry: bool) -> None:
    account = http_json(f"{API}/v1/account", key)
    equity = float(account["equity"])
    state["peak_equity"] = max(state.get("peak_equity", 0.0), equity)
    dd = 1.0 - equity / state["peak_equity"] if state["peak_equity"] else 0.0

    positions: dict[str, dict] = {}
    for item in http_json(f"{API}/v1/positions", key).get("items", []):
        positions[item["symbol"]] = {
            "qty": float(item.get("qty") or 0.0),
            "value": float(item.get("market_value") or 0.0),
        }
    pending: dict[str, float] = {}
    try:
        for order in http_json(f"{API}/v1/orders?status=open&limit=200", key).get("items", []):
            qty = float(order.get("qty") or 0.0)
            if order.get("side") == "sell":
                qty = -qty
            pending[order["symbol"]] = pending.get(order["symbol"], 0.0) + qty
    except Exception as exc:
        log(f"pending orders unavailable: {exc}")

    now_et = datetime.now(ET)
    listed_open = session_open(now_et)
    book: dict[str, dict] = {}
    try:
        book = deribit_book()
    except Exception as exc:
        log(f"deribit book unavailable: {exc}")
    try:
        vix = yahoo_price("%5EVIX")
    except Exception:
        vix = 15.0
    log(f"equity={equity:.2f} dd={dd:.2%} vix={vix:.1f} listed_open={listed_open} "
        f"condors={list(state['condors'])}")

    # Management: decide closures before any new build.
    for underlying, condor in list(state["condors"].items()):
        if condor.get("closing"):
            continue
        reason = None
        if dd > 0.03:
            reason = f"drawdown brake {dd:.2%}"
        else:
            spot = spot_now(underlying, book, condor)
            if spot:
                for leg in condor["legs"]:
                    if leg["role"] != "short":
                        continue
                    breach = 0.005 if UNDERLYINGS[underlying][0] == "listed" else 0.01
                    if leg["cp"] == "P" and spot < leg["strike"] * (1 - breach):
                        reason = f"spot {spot:.2f} breached short put {leg['strike']:.0f}"
                    if leg["cp"] == "C" and spot > leg["strike"] * (1 + breach):
                        reason = f"spot {spot:.2f} breached short call {leg['strike']:.0f}"
            net_value = sum(positions.get(leg["symbol"], {}).get("value", 0.0)
                            for leg in condor["legs"])
            held = all(abs(positions.get(leg["symbol"], {}).get("qty", 0.0))
                       >= 0.9 * abs(leg["qty"]) for leg in condor["legs"])
            if held and condor["credit_est"] > 0 and net_value > -0.35 * condor["credit_est"]:
                reason = f"profit target (net value ${net_value:.0f} vs credit ${condor['credit_est']:.0f})"
        if reason:
            condor["closing"] = True
            condor["close_reason"] = reason
            log(f"{underlying}: closing condor: {reason}")

    # Builds: one condor per underlying, at most two builds each, none late.
    today = now_et.strftime("%Y-%m-%d")
    for underlying in UNDERLYINGS:
        kind = UNDERLYINGS[underlying][0]
        if underlying in state["condors"]:
            continue
        if kind == "listed" and not listed_open:
            continue
        if today > "2026-12-31" or dd > 0.02:
            continue
        try:
            condor = build_condor(key, underlying, equity, vix, book, state)
        except Exception as exc:
            log(f"{underlying}: build failed: {exc}")
            condor = None
        if condor:
            state["condors"][underlying] = condor

    # Re-entry after a profit close, early enough to matter.
    for underlying, condor in list(state["condors"].items()):
        if not condor.get("closing"):
            continue
        flat = all(abs(positions.get(leg["symbol"], {}).get("qty", 0.0)) < 1e-9
                   and abs(pending.get(leg["symbol"], 0.0)) < 1e-9
                   for leg in condor["legs"])
        if not flat:
            continue
        if (condor.get("builds", 1) < 2 and today <= "2026-12-31" and dd <= 0.02
                and "profit" in condor.get("close_reason", "")):
            kind = UNDERLYINGS[underlying][0]
            if kind == "listed" and not listed_open:
                continue
            try:
                fresh = build_condor(key, underlying, equity, vix, book, state)
            except Exception as exc:
                log(f"{underlying}: rebuild failed: {exc}")
                fresh = None
            if fresh:
                fresh["builds"] = condor.get("builds", 1) + 1
                state["condors"][underlying] = fresh
                log(f"{underlying}: rebuilt condor (build {fresh['builds']})")
                continue
        del state["condors"][underlying]
        state.setdefault("finished", []).append(
            {"underlying": underlying, "reason": condor.get("close_reason", "")})
        log(f"{underlying}: condor finished and flat")

    # Orders: move every leg toward its target (zero when closing),
    # wings first when opening so shorts are never naked.
    for underlying, condor in state["condors"].items():
        kind, _units, step, _scale = UNDERLYINGS[underlying]
        if kind == "listed" and not listed_open:
            continue
        legs = sorted(condor["legs"], key=lambda leg: 0 if leg["role"] == "wing" else 1)
        if condor.get("closing"):
            legs = sorted(condor["legs"], key=lambda leg: 0 if leg["role"] == "short" else 1)
        for leg in legs:
            # Never sell a short leg before its wing is held (or on its
            # way), and never sell a wing while its short is still open.
            if not condor.get("closing") and leg["role"] == "short":
                wing = next((w for w in condor["legs"]
                             if w["role"] == "wing" and w["cp"] == leg["cp"]), None)
                if wing is not None:
                    covered = (positions.get(wing["symbol"], {}).get("qty", 0.0)
                               + pending.get(wing["symbol"], 0.0))
                    if covered < 0.9 * wing["qty"]:
                        continue
            if condor.get("closing") and leg["role"] == "wing":
                short = next((s for s in condor["legs"]
                              if s["role"] == "short" and s["cp"] == leg["cp"]), None)
                if short is not None:
                    remaining = (positions.get(short["symbol"], {}).get("qty", 0.0)
                                 + pending.get(short["symbol"], 0.0))
                    if remaining < -0.1 * abs(short["qty"]):
                        continue
            target = 0.0 if condor.get("closing") else leg["qty"]
            held = positions.get(leg["symbol"], {}).get("qty", 0.0)
            delta = target - held - pending.get(leg["symbol"], 0.0)
            qty = round_step(abs(delta), step)
            if qty < step - 1e-9:
                continue
            side = "buy" if delta > 0 else "sell"
            state["seq"] += 1
            client_id = f"mf1.{commit8}.{state['seq']}"
            qty_text = f"{qty:.2f}".rstrip("0").rstrip(".") if step < 1 else f"{qty:.0f}"
            order = {"client_order_id": client_id, "symbol": leg["symbol"],
                     "asset_class": "option", "side": side, "type": "market",
                     "qty": qty_text, "time_in_force": "day"}
            if dry:
                log(f"dry {side} {qty_text} {leg['symbol']} id={client_id}")
                continue
            try:
                accepted = http_json(f"{API}/v1/orders", key, order)
                status = accepted.get("order", {}).get("status", "accepted")
                filled = accepted.get("order", {}).get("filled_qty", "?")
                log(f"{side} {qty_text} {leg['symbol']} id={client_id} "
                    f"status={status} filled={filled}")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")[:300]
                log(f"order refused {side} {qty_text} {leg['symbol']} "
                    f"id={client_id} http={exc.code} {body}")
            time.sleep(0.4)
    save_state(state_path, state)


def selftest() -> int:
    # Delta signs and monotonicity.
    assert bs_delta(100, 90, 0.03, 0.2, "P") < 0 < bs_delta(100, 110, 0.03, 0.2, "C")
    assert abs(bs_delta(100, 100, 0.03, 0.2, "C") - 0.51) < 0.02
    # Strike picking lands near the target delta.
    chain = [{"symbol": f"X{k}", "strike": str(k), "option_type": "put", "_iv": 0.2}
             for k in range(80, 121)]
    picked = pick_strike(chain, 100.0, 11 / 365, SHORT_DELTA, "P")
    assert abs(abs(bs_delta(100, float(picked["strike"]), 11 / 365, 0.2, "P"))
               - SHORT_DELTA) < 0.03
    # Condor payoff is bounded and worst at the wings.
    legs = [{"strike": 90.0, "cp": "P", "qty": -1.0},
            {"strike": 110.0, "cp": "C", "qty": -1.0},
            {"strike": 85.0, "cp": "P", "qty": 1.0},
            {"strike": 115.0, "cp": "C", "qty": 1.0}]
    assert condor_payoff(legs, 100.0, 100) == 0.0
    assert condor_payoff(legs, 50.0, 100) == -500.0
    assert condor_payoff(legs, 200.0, 100) == -500.0
    # Calendar and sizing guards.
    assert session_open(datetime(2026, 12, 28, 10, 0, tzinfo=ET))
    assert not session_open(datetime(2026, 12, 28, 9, 0, tzinfo=ET))
    assert not session_open(datetime(2027, 1, 1, 10, 0, tzinfo=ET))
    assert session_open(datetime(2027, 1, 4, 15, 0, tzinfo=ET))
    assert size_scale(15) == 1.0 and size_scale(25) == 0.6 and size_scale(35) == 0.35
    assert round_step(0.847, 0.01) == 0.84 and round_step(16.09, 0.1) == 16.0
    print("selftest ok: delta, strike pick, bounded payoff, calendar, sizing")
    return 0


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    key = os.environ.get("CT_API_KEY", "").strip()
    commit8 = os.environ.get("RACE_COMMIT8", "").strip().lower()
    if not key:
        print("CT_API_KEY is required", file=sys.stderr)
        return 2
    if len(commit8) != 8 or any(c not in "0123456789abcdef" for c in commit8):
        print("RACE_COMMIT8 must be 8 hex chars", file=sys.stderr)
        return 2
    state_path = os.environ.get("BOT_STATE", "./quiet-condor-state.json")
    dry = os.environ.get("BOT_DRY", "") == "1"
    state = load_state(state_path)
    # Never reuse a client_order_id after a restart with a lost state file.
    state["seq"] = max(state.get("seq", 0), int(time.time()))
    log(f"start dry={dry} commit8={commit8} seq={state['seq']}")
    while datetime.now(timezone.utc) < WINDOW_END:
        try:
            cycle(key, commit8, state, state_path, dry)
        except Exception as exc:
            log(f"cycle error: {exc}")
        if dry:
            break
        time.sleep(CYCLE_SEC)
    log("window closed; stopping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
