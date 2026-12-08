"""Run a stdio MCP server command in its own session and wait for it.

Codex kills its MCP server processes when the session ends. MCPGuard v2 (frozen) writes its
state file only on a clean exit, so the gate decisions of the episode were lost. Run through
this wrapper, the proxy is not in the client's process group: it ends when the client closes
stdin, exits cleanly and saves its state. The wrapper adds nothing to the protocol path
(the child inherits stdin and stdout).
"""
import signal
import subprocess
import sys

child = subprocess.Popen(sys.argv[1:], start_new_session=True)
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, lambda *_: None)
sys.exit(child.wait())
