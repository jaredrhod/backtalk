"""SMS -> mission bridge. Polls the owner's inbound texts and steers missions.

Off unless sms_owner_number, sms_reader_script and sms_twilio_module are set
in backtalk.json (see config.py).

Routing: "8: text" / "mission 8 text" / "m8 text" goes to that mission;
otherwise it goes to the newest running mission. The mission gets it as a
live instruction and the owner gets a short SMS ack. Seen message sids persist
in .voice_mission/sms_seen.json so a restart never replays old texts.
"""
import json
import os
import re
import subprocess
import threading
import time

from backtalk import mission, signals
from backtalk.config import CFG
from backtalk.vlog import log

READER = CFG.get("sms_reader_script", "")
OWNER = CFG.get("sms_owner_number", "")
TWILIO_MODULE = CFG.get("sms_twilio_module", "")
NAME = CFG.get("owner_name", "the user")
SEEN = os.path.join(mission.DIR, "sms_seen.json")
POLL_S = 15
_PFX = re.compile(r"^\s*(?:mission\s*|m\s*|#)?(\d{1,3})\s*[:\-,.]\s*(.+)$",
                  re.I | re.S)


def _load_seen():
    try:
        with open(SEEN, encoding="utf-8") as f:
            return set(json.load(f))
    except Exception:
        return None


def _save_seen(s):
    with open(SEEN, "w", encoding="utf-8") as f:
        json.dump(sorted(s)[-300:], f)


def _pwsh(args, timeout=60):
    return subprocess.run(
        ["pwsh.exe", "-NoProfile", "-File", *args],
        capture_output=True, text=True, timeout=timeout,
        creationflags=0x08000000).stdout


def _fetch(minutes):
    out = _pwsh([READER, "-SinceMinutes", str(minutes), "-From", OWNER,
                 "-Json"])
    for line in reversed(out.splitlines()):
        if line.startswith("@@JSON@@"):
            return json.loads(line[8:])
    return []


def _ack(text):
    cmd = ("Import-Module $env:SMS_MODULE -Force -WarningAction "
           "SilentlyContinue *>$null; Connect-TwilioService *>$null;"
           " Send-TwilioSms -To $env:SMS_TO -Message $env:SMS_ACK | Out-Null")
    env = dict(os.environ, SMS_ACK=text, SMS_MODULE=TWILIO_MODULE,
               SMS_TO=OWNER)
    subprocess.run(["pwsh.exe", "-NoProfile", "-Command", cmd], env=env,
                   capture_output=True, timeout=60, creationflags=0x08000000)


def route(body):
    """Return (mission_id, number, text) or None when no mission is running."""
    m = _PFX.match(body)
    if m:
        mid, status = mission.num_to_id(int(m.group(1)))
        if mid and status == "running":
            return mid, int(m.group(1)), m.group(2).strip()
    running = [e for e in mission.registry() if e["status"] == "running"]
    if not running:
        return None
    e = max(running, key=lambda x: x["num"])
    return e["id"], e["num"], body.strip()


def _handle(msg):
    body = (msg.get("body") or "").strip()
    if not body:
        return
    r = route(body)
    if not r:
        log("smsbridge: no running mission for: " + body[:60])
        _ack("Jarvis: got your text but no mission is running right now.")
        return
    mid, num, text = r
    ok = mission.tell(mid, "New instruction from %s by SMS: %s" % (NAME, text))
    log("smsbridge: mission %s <- %s (ok=%s)" % (num, text[:60], ok))
    signals.feed("mission", "SMS from %s to mission %d: %s" % (NAME, num, text[:120]))
    _ack("Jarvis: passed to mission %d." % num if ok
         else "Jarvis: mission %d would not take it." % num)


def _loop():
    seen = _load_seen()
    if seen is None:
        # First run: mark everything recent as seen so old texts are not replayed.
        seen = {m["sid"] for m in _safe_fetch(60 * 24)}
        _save_seen(seen)
    while True:
        time.sleep(POLL_S)
        for msg in _safe_fetch(10):
            if msg["sid"] in seen:
                continue
            seen.add(msg["sid"])
            _save_seen(seen)
            try:
                _handle(msg)
            except Exception as e:
                log("smsbridge: handle failed: %r" % (e,))


def _safe_fetch(minutes):
    try:
        return _fetch(minutes)
    except Exception as e:
        log("smsbridge: fetch failed: %r" % (e,))
        return []


def start():
    if not (OWNER and READER and TWILIO_MODULE):
        log("smsbridge: off (set sms_owner_number, sms_reader_script and "
            "sms_twilio_module in backtalk.json to enable)")
        return
    threading.Thread(target=_loop, name="smsbridge", daemon=True).start()
    log("smsbridge: started")
