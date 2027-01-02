"""Persistent paper-position lifecycle and idempotent Telegram event delivery.

Runs on closed Kraken 4H candles only. This module never places exchange orders.
"""
from __future__ import annotations
import json, os, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any
from atlas5.research import Bar, _dt
from atlas5.trade_engine import manage_open_trade

class PaperError(RuntimeError): pass

class Store:
    def __init__(self):
        self.base=os.environ["SUPABASE_URL"].rstrip("/")+"/rest/v1"
        self.key=os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    def request(self, table:str, query:str="", method:str="GET", body:Any=None, prefer:str=""):
        url=f"{self.base}/{table}"+(f"?{query}" if query else "")
        data=None if body is None else json.dumps(body).encode()
        req=urllib.request.Request(url,data=data,method=method,headers={
          "apikey":self.key,"Authorization":f"Bearer {self.key}",
          "Content-Type":"application/json","Prefer":prefer or "return=representation"})
        try:
            with urllib.request.urlopen(req,timeout=30) as res:
                raw=res.read().decode()
                return json.loads(raw) if raw else []
        except Exception as exc: raise PaperError(f"Supabase {table} request failed: {exc}") from exc
    def rows(self,table,filters):
        return self.request(table,urllib.parse.urlencode(filters,doseq=True))
    def patch(self,table,filters,body):
        return self.request(table,urllib.parse.urlencode(filters,doseq=True),"PATCH",body)
    def insert(self,table,body):
        return self.request(table,"","POST",body,"resolution=ignore-duplicates,return=representation")

def _telegram(text:str)->bool:
    token=os.getenv("TELEGRAM_BOT_TOKEN"); chat=os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat: return False
    data=urllib.parse.urlencode({"chat_id":chat,"text":text,"disable_web_page_preview":"true"}).encode()
    req=urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage",data=data)
    try:
        with urllib.request.urlopen(req,timeout=20) as res:
            payload=json.loads(res.read().decode())
            return bool(payload.get("ok"))
    except Exception: return False

def _event(db:Store, position:dict, kind:str, bar_time:str, reason:str,
           price:float|None=None, fraction:float|None=None, net:float|None=None,
           payload:dict|None=None)->None:
    key=f"{position['position_key']}:{kind}:{bar_time}"
    rows=db.insert("atlas5_paper_events",{"position_id":position["id"],"event_key":key,
      "event_type":kind,"event_time":bar_time,"price":price,"quantity_fraction":fraction,
      "net_return":net,"reason":reason,"payload":payload or {}})
    # Retry Telegram if the idempotent event exists but its prior alert failed.
    event = rows[0] if rows else next(iter(db.rows("atlas5_paper_events",{
      "event_key":f"eq.{key}","select":"id,alert_sent_at","limit":"1"})),None)
    if event and not event.get("alert_sent_at"):
        message=f"Atlas5 PAPER {kind} | {position['symbol']} {position['side']}\\n{reason}\\nPrice: {price if price is not None else '—'}"
        if _telegram(message):
            db.patch("atlas5_paper_events",{"event_key":f"eq.{key}"},{"alert_sent_at":datetime.now(timezone.utc).isoformat()})

def _bars(db:Store,symbol:str)->list[Bar]:
    pair=("XBT" if symbol=="BTC" else symbol)+"/USD"
    rows=db.rows("market_candles",{"venue":"eq.kraken","pair":f"eq.{pair}",
      "interval_minutes":"eq.240","select":"open_time,open,high,low,close,volume",
      "order":"open_time.desc","limit":"120"})
    rows.reverse()
    return [Bar(_dt(x["open_time"]),float(x["open"]),float(x["high"]),float(x["low"]),
                float(x["close"]),float(x["volume"])) for x in rows]

def run_paper()->dict[str,Any]:
    db=Store(); symbols=(os.getenv("ATLAS5_PAIRS") or "XBT/USD,ETH/USD,SOL/USD,SUI/USD,HYPE/USD,NEAR/USD,DOGE/USD,LINK/USD").split(",")
    summary={"opened":0,"managed":0,"events":0,"skipped":{}}
    for pair in [x.strip() for x in symbols if x.strip()]:
        symbol=pair.split("/")[0]; symbol="BTC" if symbol=="XBT" else symbol
        bars=_bars(db,symbol)
        if len(bars)<20: summary["skipped"][symbol]="insufficient_closed_candles"; continue
        latest=bars[-1]; bar_time=latest.time.isoformat()
        # Kraken can omit zero-trade intervals. Never open or manage a paper
        # position from a candle that is too old to represent the current market.
        candle_close_time = latest.time + timedelta(hours=4)
        if datetime.now(timezone.utc) - candle_close_time > timedelta(hours=6):
            summary["skipped"][symbol]="stale_4h_data"
            continue
        opened=db.rows("atlas5_paper_positions",{"symbol":f"eq.{symbol}","status":"in.(OPEN,PARTIAL)",
          "select":"*","order":"opened_at.desc","limit":"1"})
        if opened:
            pos=opened[0]
            # Recover an ENTRY event/alert if a prior run persisted the position
            # but stopped before recording its first event. The event key makes
            # this safe on every subsequent pass.
            _event(db, pos, "ENTRY", pos.get("opened_at") or bar_time,
                   "Promoted signal filled at next 4H candle open",
                   float(pos["entry_price"]), 1, None, pos.get("plan") or {})
            if pos.get("last_managed_bar")==bar_time: continue
            managed=manage_open_trade(bars,""+pos["side"],float(pos["entry_price"]),
              float(pos["current_stop"]),float(pos["target1"]),
              float(pos["target2"]) if pos.get("target2") is not None else None,
              float(pos["peak_price"]) if pos.get("peak_price") is not None else None,
              bool(pos["partial_taken"]))
            updates={"last_managed_bar":bar_time,"updated_at":datetime.now(timezone.utc).isoformat()}
            action=managed["action"]
            if action=="EXIT":
                if managed["reason"]=="protective_or_trailing_stop_touched":
                    exit_price=float(managed["stop"])
                    gapped=(latest.open<=exit_price if pos["side"]=="LONG" else latest.open>=exit_price)
                    if gapped: exit_price=float(latest.open)
                elif managed["reason"]=="empirical_second_target_reached":
                    exit_price=float(managed.get("exit_price") or pos["target2"])
                else:
                    exit_price=float(latest.close)
                direction=1 if pos["side"]=="LONG" else -1
                gross=(exit_price/float(pos["entry_price"])-1)*direction
                net=gross-float(pos["plan"].get("round_trip_cost_bps",60))/10000
                remaining=float(pos["remaining_fraction"])
                realised=float(pos["realised_net_return"])+net*remaining
                updates.update({"status":"CLOSED","closed_at":bar_time,"exit_price":exit_price,
                  "realised_net_return":realised,"unrealised_net_return":0,"remaining_fraction":0})
                _event(db,pos,"EXIT",bar_time,managed["reason"],exit_price,remaining,net,managed)
                summary["events"]+=1
            else:
                if action=="TAKE_PARTIAL":
                    frac=float(managed.get("fraction",0.5)); direction=1 if pos["side"]=="LONG" else -1
                    partial_price=float(pos["target1"])
                    gross=(partial_price/float(pos["entry_price"])-1)*direction
                    net=gross-float(pos["plan"].get("round_trip_cost_bps",60))/10000
                    updates.update({"partial_taken":True,"remaining_fraction":max(0,float(pos["remaining_fraction"])-frac),
                      "status":"PARTIAL","realised_net_return":float(pos["realised_net_return"])+net*frac})
                    _event(db,pos,"PARTIAL_PROFIT",bar_time,managed["reason"],partial_price,frac,net,managed)
                    summary["events"]+=1
                if managed.get("stop") is not None and float(managed["stop"])!=float(pos["current_stop"]):
                    updates["current_stop"]=managed["stop"]
                    _event(db,pos,"STOP_UPDATE",bar_time,managed["reason"],float(managed["stop"]),None,None,managed)
                    summary["events"]+=1
                if managed.get("peak_price") is not None: updates["peak_price"]=managed["peak_price"]
                direction=1 if pos["side"]=="LONG" else -1
                gross=(latest.close/float(pos["entry_price"])-1)*direction
                cost=float(pos["plan"].get("round_trip_cost_bps",60))/10000
                updates["unrealised_net_return"]=gross-cost
            db.patch("atlas5_paper_positions",{"id":f"eq.{pos['id']}"},updates); summary["managed"]+=1
            continue
        decisions=db.rows("atlas5_decisions",{"symbol":f"eq.{symbol}","timeframe":"eq.4h",
          "action":"in.(LONG,SHORT)","select":"id,decision_time,bar_open_time,action,model_revision,evidence_for,proposed_entry,proposed_stop,proposed_target",
          "order":"decision_time.desc","limit":"1"})
        if not decisions: continue
        decision=decisions[0]; plan=(decision.get("evidence_for") or {}).get("trade_plan") or {}
        if not plan.get("ready") or decision.get("proposed_entry") is None: continue
        # A paper fill is recorded at the first subsequent candle open, never at the signal candle close.
        decision_time=_dt(decision["decision_time"])
        if latest.time < decision_time: continue
        if latest.time != decision_time:
            summary["skipped"][symbol]="missed_first_subsequent_candle_open"; continue
        ref=float(plan["entry"]); fill=float(latest.open); atr=float(plan.get("atr") or 0)
        adverse=(fill-ref) if decision["action"]=="LONG" else (ref-fill)
        if atr<=0 or adverse>0.25*atr:
            summary["skipped"][symbol]="entry_gap_exceeded"; continue
        direction=1 if decision["action"]=="LONG" else -1
        shift=fill-ref
        stop=float(plan["stop"])+shift
        target1=float(plan["target1"])+shift
        target2=(float(plan["target2"])+shift) if plan.get("target2") is not None else None
        key=f"{symbol}:4h:{decision['decision_time']}:{decision['model_revision']}"
        rows=db.insert("atlas5_paper_positions",{"position_key":key,"symbol":symbol,"side":decision["action"],
          "entry_price":fill,"initial_stop":stop,"current_stop":stop,"target1":target1,"target2":target2,
          "peak_price":fill,"opened_at":bar_time,"last_managed_bar":bar_time,
          "decision_id":decision["id"],"model_revision":decision["model_revision"],
          "plan":{**plan,"round_trip_cost_bps":plan.get("round_trip_cost_bps",60)},
          "state":{"fill_assumption":"first_subsequent_4h_open","entry_reference":ref}})
        if rows:
            _event(db,rows[0],"ENTRY",bar_time,"Promoted signal filled at next 4H candle open",fill,1,None,plan)
            summary["opened"]+=1; summary["events"]+=1
    return summary


def run_telegram_test()->dict[str,Any]:
    """Send one explicit diagnostic message; never reads or mutates paper-trading state."""
    if not os.getenv("TELEGRAM_BOT_TOKEN") or not os.getenv("TELEGRAM_CHAT_ID"):
        raise PaperError("Telegram test requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
    stamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    message=f"Atlas5 TEST notification\nTelegram delivery is working.\nSent: {stamp}\nNo trade was opened and no trading data was changed."
    if not _telegram(message):
        raise PaperError("Telegram API did not confirm delivery. Check the GitHub Actions secrets and that the bot chat has been started.")
    return {"telegram_test":"sent","sent_at":stamp,"paper_state_changed":False}
