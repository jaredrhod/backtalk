# backtalk: talk to your agent out loud.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The warm brain, GitHub Copilot edition.

A drop-in alternative to brain.WarmBrain that thinks with GitHub Copilot
(the Copilot SDK driving the Copilot CLI runtime) instead of Claude Code.
Billed to the signed-in GitHub account's Copilot subscription.

Select it with "brain": "copilot" in backtalk.json. Same public surface
as WarmBrain (start / ask_stream / command / interrupt / reset_turn /
set_permission_mode / context_usage / stop), so main.py is unchanged.

Auth: a token from `gh auth token` when the GitHub CLI is signed in,
otherwise the Copilot runtime's own logged-in user. Override with the
COPILOT_GITHUB_TOKEN environment variable.
"""
import asyncio
import os
import re
import shutil
import subprocess
from types import SimpleNamespace

from copilot import CopilotClient
from copilot._generated.rpc import (PermissionDecisionApproveOnce,
                                    PermissionDecisionReject)
from copilot.session_events import (AssistantMessageData,
                                    AssistantMessageDeltaData,
                                    AssistantUsageData, SessionErrorData,
                                    SessionIdleData, SessionUsageInfoData)

from backtalk.config import CFG, DISCIPLINE, NO_WINDOW
from backtalk.vlog import log

_SENTENCE_END = re.compile(r"(?<=[.!?])\s")

SESSION_FILE = os.path.join(CFG["signals_dir"], ".backtalk_copilot_session")

# backtalk's spoken effort levels -> Copilot reasoning_effort values
_EFFORT = {"low": "low", "medium": "medium", "high": "high", "max": "xhigh"}


def _github_token() -> str | None:
    tok = os.environ.get("COPILOT_GITHUB_TOKEN")
    if tok:
        return tok
    gh = shutil.which("gh")
    if not gh:
        return None
    try:
        out = subprocess.run([gh, "auth", "token"], capture_output=True,
                             text=True, timeout=15, creationflags=NO_WINDOW)
        return out.stdout.strip() or None
    except Exception:
        return None


def _to_gate_call(req):
    """Translate a Copilot permission request into the (tool, input, ctx)
    shape main.make_permission_gate speaks about (Claude Code names)."""
    kind = getattr(req, "kind", "") or type(req).__name__
    intent = getattr(req, "intention", "") or ""
    if kind == "shell":
        return ("Bash", {"command": req.full_command_text,
                         "description": intent}, None)
    if kind == "write":
        return ("Write", {"file_path": req.resolved_path or req.file_name},
                None)
    if kind == "url":
        return ("WebFetch", {"url": req.url}, None)
    if kind == "read":
        ctx = SimpleNamespace(display_name="file reader",
                              description=f"read {req.path}")
        return ("Read", {"file_path": req.path}, ctx)
    if kind == "mcp":
        ctx = SimpleNamespace(
            display_name=req.server_display_name or req.server_name,
            description=req.tool_title or req.tool_name)
        return (req.tool_name, req.args or {}, ctx)
    name = (getattr(req, "tool_name", None) or getattr(req, "name", None)
            or kind or "a tool")
    return (str(name), {}, SimpleNamespace(display_name=str(name),
                                           description=intent))


class CopilotBrain:
    def __init__(self, model: str | None = None, can_use_tool=None,
                 resume_id: str | None = None):
        self.model = model or CFG["model"]
        self._current_model = self.model
        self._can_use_tool = can_use_tool
        self.session = {"turns": 0, "out_tokens": 0, "in_tokens": 0,
                        "cost": 0.0}
        self._resume_id = resume_id
        self._client: CopilotClient | None = None
        self._session = None
        self._unsub = None
        self._q: asyncio.Queue | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._idle = asyncio.Event()
        self._idle.set()
        self._dirty = False
        self._ctx_tokens = None

    # ---- plumbing ------------------------------------------------------

    def _on_event(self, ev):
        # Sub-agent chatter is not the voice's reply.
        if getattr(ev, "agent_id", None):
            return
        d = ev.data
        if isinstance(d, SessionUsageInfoData):
            self._ctx_tokens = d.current_tokens
        elif isinstance(d, AssistantUsageData):
            s = self.session
            s["out_tokens"] += int(d.output_tokens or 0)
            s["in_tokens"] += (int(d.input_tokens or 0)
                               + int(d.cache_read_tokens or 0))
        if isinstance(d, SessionIdleData):
            self._loop.call_soon_threadsafe(self._idle.set)
        q = self._q
        if q is not None and isinstance(
                d, (AssistantMessageDeltaData, AssistantMessageData,
                    SessionIdleData, SessionErrorData)):
            self._loop.call_soon_threadsafe(q.put_nowait, d)

    async def _on_permission(self, req, invocation):
        if self._can_use_tool is None:
            return PermissionDecisionApproveOnce()
        tool, tool_input, ctx = _to_gate_call(req)
        try:
            res = await self._can_use_tool(tool, tool_input, ctx)
        except Exception as e:
            log(f"[brain] permission gate failed: {e!r}")
            return PermissionDecisionReject(feedback="Permission check "
                                                     "failed.")
        if getattr(res, "behavior", "") == "allow":
            return PermissionDecisionApproveOnce()
        return PermissionDecisionReject(
            feedback=getattr(res, "message", None) or "Denied by the user.")

    def _session_opts(self):
        opts = dict(
            model=self._current_model,
            working_directory=CFG["agent_dir"],
            system_message={"mode": "append", "content": DISCIPLINE},
            permissions={"on_request": self._on_permission},
            events={"streaming": True},
        )
        if CFG.get("extra_dirs"):
            opts["filesystem"] = {
                "additional_directories": list(CFG["extra_dirs"])}
        effort = _EFFORT.get(str(CFG.get("effort") or "").lower())
        if effort:
            opts["inference"] = {"reasoning_effort": effort}
        return opts

    async def _open_session(self, resume: str | None = None):
        opts = self._session_opts()
        if resume:
            opts.pop("filesystem", None)
            self._session = await self._client.resume_session(resume,
                                                              **opts)
        else:
            self._session = await self._client.create_session(**opts)
        self._unsub = self._session.on(self._on_event)

    async def _close_session(self):
        if self._unsub:
            try:
                self._unsub()
            except Exception:
                pass
            self._unsub = None
        if self._session:
            try:
                await self._session.disconnect()
            except Exception:
                pass
            self._session = None

    def _remember_session(self):
        if not CFG.get("resume_last_session") or not self._session:
            return
        try:
            with open(SESSION_FILE, "w") as f:
                f.write(self._session.session_id)
        except OSError:
            pass

    # ---- public surface (mirrors brain.WarmBrain) ------------------------

    async def start(self):
        self._loop = asyncio.get_running_loop()
        tok = _github_token()
        gh_opts = {"token": tok} if tok else {"use_logged_in_user": True}
        self._client = CopilotClient(mode="coding-agent", github=gh_opts)
        await self._client.start()
        resume, self._resume_id = self._resume_id, None
        if resume:
            try:
                await self._open_session(resume)
                log(f"[brain] resumed copilot session {resume[:8]}")
                return
            except Exception as e:
                log(f"[brain] resume failed ({str(e)[:80]}), "
                    f"starting fresh")
                await self._close_session()
        await self._open_session()
        log(f"[brain] copilot session up, model={self._current_model}")

    async def set_permission_mode(self, backtalk_mode: str):
        # Every request already flows through the spoken gate, which
        # checks main's live auto-approve flag first. Nothing to do here.
        return

    async def context_usage(self):
        if not self._ctx_tokens:
            return None
        return {"categories": [{"name": "conversation",
                                "tokens": self._ctx_tokens}]}

    async def command(self, cmd: str) -> str:
        """The voice console's slash commands, mapped onto the SDK."""
        parts = cmd.strip().split(None, 1)
        verb = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        try:
            if verb == "/clear":
                await self._close_session()
                await self._open_session()
                self._ctx_tokens = None
                self._remember_session()
                return "cleared"
            if verb == "/compact":
                await asyncio.wait_for(
                    self._session.rpc.history.compact(), 120)
                return "compacted"
            if verb == "/model" and arg:
                await self._session.set_model(arg)
                self._current_model = arg
                return f"model set to {arg}"
            if verb == "/effort" and arg:
                lvl = _EFFORT.get(arg.lower())
                if not lvl:
                    return f"error: unknown effort {arg}"
                await self._session.set_model(self._current_model,
                                              reasoning_effort=lvl)
                return f"effort set to {arg}"
        except Exception as e:
            log(f"[brain] console command {cmd!r} failed: {e!r}")
            return f"error: {e}"
        return f"error: unsupported command {cmd}"

    async def interrupt(self):
        if self._session:
            try:
                await self._session.abort()
            except Exception:
                pass

    async def reset_turn(self, timeout: float = 8.0):
        """Make sure an interrupted turn is fully over before the next
        one goes out, so its leftovers can never answer the new question."""
        if not self._session or not self._dirty:
            return
        await self.interrupt()
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
            log("[brain] interrupted turn settled")
        except asyncio.TimeoutError:
            log("[brain] turn would not settle, rebuilding the session "
                "(conversation memory for this session resets)")
            await self._close_session()
            await self._open_session()
            self._idle.set()
        self._q = None
        self._dirty = False

    async def stop(self):
        await self._close_session()
        if self._client:
            try:
                await self._client.stop()
            except Exception:
                pass
            self._client = None

    async def ask_stream(self, utterance: str):
        """Yield complete sentences as they stream out of the model."""
        q: asyncio.Queue = asyncio.Queue()
        self._q = q
        self._dirty = True
        self._idle.clear()
        await self._session.send(utterance)
        buf = ""
        try:
            while True:
                d = await q.get()
                if isinstance(d, AssistantMessageDeltaData):
                    buf += d.delta_content or ""
                    while True:
                        m = _SENTENCE_END.search(buf)
                        if not m:
                            break
                        sentence, buf = (buf[:m.end()].strip(),
                                         buf[m.end():])
                        if sentence:
                            yield sentence
                elif isinstance(d, AssistantMessageData):
                    # One assistant message is complete (often right
                    # before a tool call): flush so pre-tool filler is
                    # spoken now, not glued to the final answer.
                    tail = buf.strip()
                    buf = ""
                    if tail:
                        yield tail
                elif isinstance(d, SessionErrorData):
                    log(f"[brain] copilot error: {d.error_type}: "
                        f"{d.message[:200]}")
                elif isinstance(d, SessionIdleData):
                    self._dirty = False
                    if not d.aborted:
                        self.session["turns"] += 1
                    self._remember_session()
                    break
        finally:
            if self._q is q:
                self._q = None
        tail = buf.strip()
        if tail:
            yield tail


if __name__ == "__main__":
    import time

    async def demo():
        b = CopilotBrain()
        await b.start()
        for prompt in ("Voice check: greet me in one sentence, and tell "
                       "me your name.",
                       "And what's two plus two, spoken like yourself?"):
            t0 = time.time()
            async for s in b.ask_stream(prompt):
                print(f"  ({time.time()-t0:4.1f}s) {s}", flush=True)
        await b.stop()

    asyncio.run(demo())
