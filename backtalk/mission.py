# backtalk: talk to your agent out loud.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mission runner: hand a long task to a Copilot agent and stream everything
it does (thinking, tool calls, replies, plain-English explanations) to
.voice_mission/<id>/mission.json, which the visualizer draws as a live canvas.
Any number of missions run in parallel; at most one may edit Jarvis itself.

  python -m backtalk.mission run <id>   runs .voice_mission/<id>/task.json
  python -m backtalk.mission stop [id]  stops one mission, or all running

From code: mission.launch(task, title, model, max_s, then) -> (id, reason),
mission.stop(id=None), mission.mark_solved(id), mission.resume(id, note).
max_s is a hard time cap; `then` ({"model", "max_s"}) starts a follow-up
mission when the cap is hit.
"""
import asyncio
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time

from copilot import CopilotClient
from copilot._generated.rpc import PermissionDecisionApproveOnce
from copilot.session_events import (AssistantIntentData, AssistantMessageData,
                                    AssistantMessageDeltaData,
                                    AssistantReasoningData,
                                    AssistantReasoningDeltaData,
                                    SessionErrorData, SessionIdleData,
                                    ToolExecutionCompleteData,
                                    ToolExecutionStartData)

from backtalk.brain_copilot import _github_token
from backtalk.config import CFG, popen_window_kwargs

DIR = os.path.join(CFG["signals_dir"], ".voice_mission")
MAX_EVENTS = 400
EXPLAIN_EVERY_S = int(CFG.get("mission_explain_s", 300))
CLOSE_AFTER_S = 600   # a finished mission leaves the list after this long
# Only one mission at a time may edit Jarvis itself (this repo and the
# vault); research and every other kind can run in unlimited numbers.
SELF_WORDS = re.compile(r"\b(jarvis|backtalk|visualizer|voice line|"
                        r"vault|barehands)\b", re.I)
_SECRET = re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|"
                     r"(?i:(?:token|password|secret|api[_-]?key)\s*[=:]\s*)"
                     r"\S+)")


def _clip(s, n):
    s = _SECRET.sub("[redacted]", str(s or "")).strip()
    return s if len(s) <= n else s[:n - 1] + "\u2026"


def mdir(mid):
    return os.path.join(DIR, mid)


def read(mid):
    try:
        with open(os.path.join(mdir(mid), "mission.json"),
                  encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None
    if m.get("status") == "running" and time.time() - m.get(
            "updated", 0) > 45:
        m["status"] = "lost"
    return m


def all_missions(recent_s=24 * 3600):
    out = []
    try:
        names = os.listdir(DIR)
    except OSError:
        return out
    for n in names:
        m = read(n)
        if m and (m["status"] == "running"
                  or time.time() - m.get("updated", 0) < recent_s):
            out.append(m)
    out.sort(key=lambda m: m.get("started", 0))
    return out


def running_list():
    return [m for m in all_missions() if m["status"] == "running"]


# ---- registry: the live list of missions, numbered ----------------------
# registry.json is the first file to read for mission state. A mission is
# added when launched and removed when it finishes ("done"). Stopped, failed
# and lost ones stay until the close button is pressed (the face drops a
# `dismissed` marker in the mission's folder, picked up by the next sync) or
# CLOSE_AFTER_S passes.
REG = os.path.join(DIR, "registry.json")
_REG_LOCK = REG + ".lock"


def _entry(num, mid, title, task, status, started):
    return {"num": num, "id": mid, "title": title, "task": _clip(task, 300),
            "status": status, "started": started}


def _seed():
    """First run: number the missions already on disk by start order."""
    found = []
    try:
        names = os.listdir(DIR)
    except OSError:
        names = []
    for n in names:
        try:
            with open(os.path.join(mdir(n), "task.json"),
                      encoding="utf-8") as f:
                t = json.load(f)
        except (OSError, ValueError):
            continue
        m = read(n) or {}
        found.append((m.get("started") or os.path.getmtime(
            os.path.join(mdir(n), "task.json")), n, t, m))
    found.sort()
    reg = {"next": len(found) + 1, "missions": []}
    for i, (st, n, t, m) in enumerate(found, 1):
        status = m.get("status", "lost")
        if status != "done":
            reg["missions"].append(_entry(
                i, n, t.get("title") or _title(t["task"]), t["task"],
                status, st))
    return reg


def _sync(reg):
    keep = []
    for e in reg["missions"]:
        if os.path.exists(os.path.join(mdir(e["id"]), "dismissed")):
            continue
        m = read(e["id"])
        if m is None:
            if time.time() - e.get("started", 0) < 120:
                keep.append(e)   # runner has not written mission.json yet
            continue
        if m["status"] == "done":
            continue
        if m["status"] != "running" and time.time() - m.get(
                "updated", 0) > CLOSE_AFTER_S:
            continue   # finished more than ten minutes ago: auto-close
        e["status"] = m["status"]
        e["title"] = m.get("title") or e["title"]
        keep.append(e)
    known = {e["id"] for e in keep} | {e["id"] for e in reg["missions"]}
    for m in running_list():
        if m["id"] not in known and not os.path.exists(
                os.path.join(mdir(m["id"]), "dismissed")):
            keep.append(_entry(reg["next"], m["id"], m.get("title", ""),
                               m.get("task", ""), "running",
                               m.get("started", time.time())))
            reg["next"] += 1
    reg["missions"] = sorted(keep, key=lambda e: e["num"])


def _reg_edit(fn):
    os.makedirs(DIR, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            os.close(os.open(_REG_LOCK, os.O_CREAT | os.O_EXCL))
            break
        except FileExistsError:
            if time.time() - t0 > 3:   # a crashed holder left it behind
                try:
                    os.remove(_REG_LOCK)
                except OSError:
                    pass
                t0 = time.time()
            time.sleep(0.05)
    try:
        try:
            with open(REG, encoding="utf-8") as f:
                reg = json.load(f)
            if not isinstance(reg.get("missions"), list):
                raise ValueError
        except (OSError, ValueError, AttributeError):
            reg = _seed()
        fn(reg)
        tmp = REG + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(reg, f, indent=2)
        os.replace(tmp, REG)
        return reg["missions"]
    finally:
        try:
            os.remove(_REG_LOCK)
        except OSError:
            pass


def registry():
    """Synced registry entries (also the startup read)."""
    return _reg_edit(_sync)


def _register(mid, title, task):
    def add(reg):
        if not any(e["id"] == mid for e in reg["missions"]):
            reg["missions"].append(_entry(reg["next"], mid, title, task,
                                          "running", time.time()))
            reg["next"] += 1
    _reg_edit(add)


def resume_brief():
    """Plain-English 'where we left off' for every mission in the registry,
    built from the narrator's last explanation (else the last intent)."""
    parts = []
    for e in registry():
        m = read(e["id"]) or {}
        last = next((ev["text"] for ev in reversed(m.get("events", []))
                     if ev.get("kind") == "explain"), "") or m.get("intent", "")
        last = re.sub(r"\s+", " ", last).strip()
        if len(last) > 260:
            last = last[:260].rsplit(" ", 1)[0] + "..."
        state = {"running": "is still running", "lost": "lost contact when we quit",
                 "stopped": "was stopped", "failed": "failed"}.get(
                     e["status"], e["status"])
        parts.append(f"Mission {e['num']} {state}."
                     + (f" Last I knew: {last}" if last else ""))
    return " ".join(parts)


def num_to_id(num):
    for e in registry():
        if e["num"] == num:
            return e["id"], e["status"]
    return None, None


def is_self_task(task: str) -> bool:
    return bool(SELF_WORDS.search(task))


def _self_running() -> bool:
    """A self-edit mission is live, including one launched seconds ago whose
    runner has not written mission.json yet."""
    try:
        names = os.listdir(DIR)
    except OSError:
        return False
    for n in names:
        m = read(n)
        if m:
            if m["status"] == "running" and m.get("self"):
                return True
            continue
        try:
            tp = os.path.join(mdir(n), "task.json")
            if time.time() - os.path.getmtime(tp) < 60:
                with open(tp, encoding="utf-8") as f:
                    if json.load(f).get("self"):
                        return True
        except (OSError, ValueError):
            pass
    return False


def _title(task):
    first = re.split(r"[.\n]", task.strip(), 1)[0]
    return _clip(first, 44)


def launch(task: str, title: str = "", model: str = "", max_s: int = 0,
           then: dict = None):
    """Start a detached runner. Returns (id, None) or (None, reason).

    model: override the deep model for this mission.
    max_s: hard time cap in seconds; at the cap the mission is aborted (and
      force-exited if it will not die).
    then: {"model": ..., "max_s": ..., "task": optional brief}; if the cap
      is hit and mark_solved(id) was not called, a follow-up mission with
      these settings starts from the same task and PROGRESS notes.
    """
    selfish = is_self_task(task)
    if selfish and _self_running():
        return None, "self"
    mid = f"{int(time.time())}{secrets.randbelow(10**4):04d}"
    _register(mid, title or _title(task), task)
    os.makedirs(mdir(mid), exist_ok=True)
    with open(os.path.join(mdir(mid), "task.json"), "w",
              encoding="utf-8") as f:
        json.dump({"task": task, "title": title or _title(task),
                   "self": selfish, "model": model, "max_s": max_s,
                   "then": then}, f)
    flags = 0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # the runner's stderr is kept: a runner that dies silently is how a
    # mission ends up "lost" with no explanation
    errlog = open(os.path.join(mdir(mid), "runner.log"), "ab")
    popen = [sys.executable, "-m", "backtalk.mission", "run", mid]
    kw = dict(cwd=root, close_fds=True, stdin=subprocess.DEVNULL,
              stdout=errlog, stderr=errlog)
    if os.name == "nt":
        # NOT DETACHED_PROCESS: a runner with no console at all makes every
        # console child it spawns without flags open a brand-new visible
        # window. CREATE_NO_WINDOW gives it an invisible console those
        # children inherit; minimized/normal give it a window of its own.
        wkw = popen_window_kwargs()
        flags = wkw.pop("creationflags") | subprocess.CREATE_NEW_PROCESS_GROUP
        kw.update(wkw)
    try:
        # leave the caller's job object, or the runner dies when a tool
        # call that spawned it is interrupted
        subprocess.Popen(popen, creationflags=flags
                         | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB",
                                   0), **kw)
    except OSError:
        subprocess.Popen(popen, creationflags=flags, **kw)
    errlog.close()
    return mid, None


def resume(mid, note="", model="", max_s=0, then=None):
    """Start a new mission that continues a dead/stopped one, seeded with its
    original task, its recent activity and its runner.log tail."""
    old = mdir(mid)
    try:
        with open(os.path.join(old, "task.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None, "unknown mission"
    m = read(mid) or {}
    lines = []
    for ev in m.get("events", [])[-60:]:
        k = ev.get("kind")
        if k in ("say", "explain", "you", "error", "status"):
            lines.append(f"[{k}] {_clip(ev.get('text', ''), 500)}")
        elif k == "tool" and ev.get("detail"):
            lines.append(f"[tool {ev.get('tool', '')}] "
                         f"{_clip(ev['detail'], 200)}")
    try:
        with open(os.path.join(old, "runner.log"), encoding="utf-8",
                  errors="replace") as f:
            crash = f.read()[-800:]
    except OSError:
        crash = ""
    brief = (
        f"RESUME of mission {mid} (it ended with status "
        f"'{m.get('status', 'unknown')}'). Continue where it stopped, do not "
        "start over: inspect the project folder and its progress notes "
        "first, keep what works.\n"
        + (f"Extra instructions: {note}\n" if note else "")
        + "\nORIGINAL BRIEF:\n" + meta["task"]
        + "\n\nRECENT ACTIVITY OF THE PREVIOUS RUN (oldest first):\n"
        + "\n".join(lines)
        + ("\n\nPREVIOUS RUNNER LOG TAIL:\n" + crash if crash.strip() else ""))
    return launch(brief, meta.get("title") or "Mission", model or
                  meta.get("model", ""), max_s or meta.get("max_s", 0),
                  then if then is not None else meta.get("then"))


def stop(mid=None):
    """Stop one mission by id, or every running one when mid is None."""
    ids = [mid] if mid else [m["id"] for m in running_list()]
    for i in ids:
        with open(os.path.join(mdir(i), "stop"), "w") as f:
            f.write("stop")
    return len(ids)


def mark_solved(mid):
    """Cancel a mission's pending time-cap follow-up (the goal was reached)."""
    with open(os.path.join(mdir(mid), "solved"), "w") as f:
        f.write("solved")


def tell(mid, text):
    """Queue a message for a running mission's agent; the runner steers it
    into the live session within about a second."""
    text = _clip(text, 2000)
    m = read(mid)
    if not text or not m or m["status"] != "running":
        return False
    with open(os.path.join(mdir(mid), "feedback.jsonl"), "a",
              encoding="utf-8") as f:
        f.write(json.dumps({"text": text}) + "\n")
    return True


def _take_feedback(mid):
    src = os.path.join(mdir(mid), "feedback.jsonl")
    taking = src + ".taking"
    try:
        os.replace(src, taking)
    except OSError:
        return []
    out = []
    try:
        with open(taking, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line)["text"])
                except (ValueError, KeyError, TypeError):
                    pass
        os.remove(taking)
    except OSError:
        pass
    return out


class Mission:
    def __init__(self, mid: str, meta: dict, loop):
        self.loop = loop
        self.idle = asyncio.Event()
        self.lock = threading.Lock()
        self.seq = 0
        self.m = {"id": mid, "task": _clip(meta["task"], 600),
                  "title": meta.get("title") or _title(meta["task"]),
                  "self": bool(meta.get("self")),
                  "status": "running",
                  "model": meta.get("model") or CFG["deep_model"],
                  "started": time.time(), "updated": time.time(),
                  "intent": "", "live": None, "events": [],
                  "tools": 0, "explanations": 0}
        self._tool_idx = {}
        self._think = {}
        self._msg = ""
        self._dirty = True
        self._last_write = 0.0

    # ---- state ---------------------------------------------------------

    def add(self, kind, text, **extra):
        with self.lock:
            self.seq += 1
            ev = {"n": self.seq, "t": time.time(), "kind": kind,
                  "text": _clip(text, 2500), **extra}
            self.m["events"].append(ev)
            del self.m["events"][:-MAX_EVENTS]
            self._dirty = True
            return ev

    def flush(self, force=False):
        now = time.time()
        with self.lock:
            since = now - self._last_write
            # write on change (throttled), and as a heartbeat every 3 s
            if not force and not (self._dirty and since >= 0.4) \
                    and since < 3:
                return
            self.m["updated"] = now
            self._last_write = now
            self._dirty = False
            data = json.dumps(self.m)
        os.makedirs(mdir(self.m["id"]), exist_ok=True)
        path = os.path.join(mdir(self.m["id"]), "mission.json")
        tmp = path + ".tmp"
        # Windows refuses os.replace while a reader (face server, antivirus,
        # a shell) holds the file open; that once killed a runner and left
        # its mission "lost". Retry, then fall back to a direct write, and
        # never let a state write take the mission down.
        for attempt in range(8):
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(data)
                os.replace(tmp, path)
                return
            except OSError as e:
                err = e
                time.sleep(0.05 * (attempt + 1))
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        except OSError:
            pass
        print(time.strftime("%Y-%m-%d %H:%M:%S"),
              f"flush: replace kept failing, wrote directly: {err}",
              file=sys.stderr, flush=True)

    # ---- SDK events (may arrive on another thread) -----------------------

    def on_event(self, ev):
        d = ev.data
        who = getattr(ev, "agent_id", None)
        extra = {"agent": str(who)[:24]} if who else {}
        if isinstance(d, AssistantReasoningDeltaData):
            rid = d.reasoning_id or "r"
            self._think[rid] = self._think.get(rid, "") + (
                d.delta_content or "")
            self._live("thought", self._think[rid])
        elif isinstance(d, AssistantReasoningData):
            txt = d.content or self._think.pop(d.reasoning_id or "r", "")
            self._think.pop(d.reasoning_id or "r", None)
            self._live(None, "")
            if txt.strip():
                self.add("thought", txt, **extra)
        elif isinstance(d, AssistantMessageDeltaData):
            self._msg += d.delta_content or ""
            self._live("say", self._msg)
        elif isinstance(d, AssistantMessageData):
            self._msg = ""
            self._live(None, "")
            if (d.content or "").strip():
                self.add("say", d.content, **extra)
        elif isinstance(d, AssistantIntentData):
            with self.lock:
                self.m["intent"] = _clip(d.intent, 200)
                self._dirty = True
        elif isinstance(d, ToolExecutionStartData):
            args = d.arguments if isinstance(d.arguments, dict) else {}
            detail = (args.get("command") or args.get("path")
                      or args.get("url") or args.get("query")
                      or args.get("pattern") or args.get("description")
                      or (json.dumps(args)[:300] if args else ""))
            e = self.add("tool", d.tool_title or d.tool_name,
                         tool=d.tool_name, detail=_clip(detail, 400),
                         status="running", id=d.tool_call_id, **extra)
            with self.lock:
                self._tool_idx[d.tool_call_id] = e
                self.m["tools"] += 1
        elif isinstance(d, ToolExecutionCompleteData):
            with self.lock:
                e = self._tool_idx.pop(d.tool_call_id, None)
                if e is not None:
                    e["status"] = "ok" if d.success else "failed"
                    res = getattr(d.result, "content", None) or d.result
                    err = getattr(d.error, "message", None) or d.error
                    snip = _clip(err if not d.success else res, 300)
                    if snip and snip != "None":
                        e["result"] = snip
                    self._dirty = True
        elif isinstance(d, SessionErrorData):
            self.add("error", f"{d.error_type}: {d.message}")
        elif isinstance(d, SessionIdleData):
            self.loop.call_soon_threadsafe(self.idle.set)

    def _live(self, kind, text):
        with self.lock:
            self.m["live"] = ({"kind": kind, "text": _clip(text[-1800:],
                                                           1800)}
                              if kind and text else None)
            self._dirty = True

    def digest(self, since_n):
        with self.lock:
            evs = [e for e in self.m["events"] if e["n"] > since_n]
        lines = []
        for e in evs:
            if e["kind"] == "tool":
                lines.append(f"TOOL {e['text']}: {e.get('detail', '')} "
                             f"-> {e.get('status')}")
            else:
                lines.append(f"{e['kind'].upper()}: {e['text'][:1800]}")
        return "\n".join(lines)[-9000:], (evs[-1]["n"] if evs else since_n)


async def _oneshot(client, prompt, model):
    """A short throwaway session for the explanations."""
    sess = await client.create_session(
        model=model, working_directory=CFG["agent_dir"],
        permissions={"on_request": _approve},
        events={"streaming": False})
    done = asyncio.Event()
    out = []
    loop = asyncio.get_running_loop()

    def on(ev):
        d = ev.data
        if isinstance(d, AssistantMessageData):
            out.append(d.content or "")
        elif isinstance(d, (SessionIdleData, SessionErrorData)):
            loop.call_soon_threadsafe(done.set)
    sess.on(on)
    try:
        await sess.send(prompt)
        await asyncio.wait_for(done.wait(), 120)
    finally:
        try:
            await sess.disconnect()
        except Exception:
            pass
    return "".join(out).strip()


async def _approve(req, invocation):
    return PermissionDecisionApproveOnce()


EXPLAIN_PROMPT = (
    "You are the narrator for a live mission dashboard. Below is what a "
    "coding agent did recently. Explain, in plain English for a smart "
    "non-specialist, in 3 to 5 short sentences: what it tried, what it "
    "learned, what failed, and what it will do next. No markdown, no "
    "lists, no preamble.\n\nMISSION: {task}\n\nACTIVITY:\n{digest}")


def _follow_up(mid, meta, mi):
    """After a time-capped mission ran out: start its `then` mission unless
    the goal was marked solved."""
    then = meta.get("then")
    if not then or os.path.exists(os.path.join(mdir(mid), "solved")):
        return
    brief = then.get("task") or (
        f"FOLLOW-UP RUN: the previous run (mission {mid}) hit its time cap "
        "before the goal was reached. Read the project's progress notes "
        "first, keep what works, and push on. You have a hard time cap and "
        "will be killed at it. Original brief: " + meta["task"])
    nid, why = launch(brief, (meta.get("title") or "Mission") + " (follow-up)",
                      then.get("model", ""), int(then.get("max_s") or 0))
    mi.add("status", f"Follow-up mission {nid} launched." if nid
           else f"Follow-up not launched: {why}")
    mi.flush(force=True)


async def run(mid):
    with open(os.path.join(mdir(mid), "task.json"), encoding="utf-8") as f:
        meta = json.load(f)
    task = meta["task"].strip()
    stop_file = os.path.join(mdir(mid), "stop")
    mi = Mission(mid, meta, asyncio.get_running_loop())
    tok = _github_token()
    client = CopilotClient(mode="coding-agent", github=(
        {"token": tok} if tok else {"use_logged_in_user": True}))
    model = meta.get("model") or CFG["deep_model"]
    mi.add("status", f"Mission started on {model}.")
    mi.flush(force=True)
    await client.start()
    opts = dict(model=model, working_directory=CFG["agent_dir"],
                permissions={"on_request": _approve},
                events={"streaming": True})
    if CFG.get("extra_dirs"):
        opts["filesystem"] = {"additional_directories":
                              list(CFG["extra_dirs"])}
    sess = await client.create_session(**opts)

    sess.on(mi.on_event)

    last_n, last_explain, aborted = 0, time.time(), False
    max_s = int(meta.get("max_s") or 0)
    deadline = time.time() + max_s if max_s else None
    timed_out = False

    async def explain(final=False):
        nonlocal last_n, last_explain
        dg, last_n2 = mi.digest(last_n)
        last_explain = time.time()
        if not dg.strip():
            return
        try:
            txt = await _oneshot(client, EXPLAIN_PROMPT.format(
                task=task, digest=dg), CFG["model"])
        except Exception as e:
            txt = ""
            mi.add("status", f"(explainer failed: {_clip(e, 120)})")
        if txt:
            mi.add("explain", txt, final=final)
            with mi.lock:
                mi.m["explanations"] += 1
        last_n = last_n2

    try:
        mi.idle.clear()
        await sess.send(task)
        while not mi.idle.is_set():
            try:
                await asyncio.wait_for(mi.idle.wait(), 1.0)
            except asyncio.TimeoutError:
                pass
            if deadline and time.time() > deadline and not timed_out:
                timed_out = True
            if (os.path.exists(stop_file) or timed_out) and not aborted:
                aborted = True
                mi.add("status", "Time limit reached, aborting." if timed_out
                       else "Stop requested, aborting.")
                try:
                    await sess.abort()
                except Exception:
                    pass
            if timed_out and time.time() > deadline + 30:
                # kill switch: the agent did not die on abort
                mi.add("status", "Did not stop in time, force-exiting.")
                with mi.lock:
                    mi.m["status"] = "stopped"
                    mi.m["live"] = None
                mi.flush(force=True)
                _follow_up(mid, meta, mi)
                os._exit(0)
            if time.time() - last_explain >= EXPLAIN_EVERY_S:
                await explain()
            for msg in _take_feedback(mid):
                mi.add("you", msg)
                try:
                    await sess.send(msg, mode="immediate")
                except Exception as e:
                    mi.add("error", f"Feedback not delivered: {_clip(e, 120)}")
            mi.flush()
        await explain(final=True)
        with mi.lock:
            mi.m["status"] = "stopped" if aborted else "done"
            mi.m["live"] = None
        mi.add("status", "Mission stopped." if aborted
               else "Mission complete.")
        if timed_out:
            _follow_up(mid, meta, mi)
    except Exception as e:
        with mi.lock:
            mi.m["status"] = "failed"
            mi.m["live"] = None
        mi.add("error", f"Runner crashed: {e}")
    finally:
        mi.flush(force=True)
        try:
            registry()
        except Exception:
            pass
        try:
            await sess.disconnect()
            await client.stop()
        except Exception:
            pass


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run" and len(sys.argv) > 2:
        import faulthandler
        faulthandler.enable()
        print(f"runner start {time.ctime()} pid {os.getpid()}", flush=True)
        try:
            asyncio.run(run(sys.argv[2]))
        finally:
            print(f"runner exit {time.ctime()}", flush=True)
    elif cmd == "stop":
        stop(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        print(__doc__)
