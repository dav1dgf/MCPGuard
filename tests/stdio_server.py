"""Tiny stdio MCP server for tests. Tools and results come from a JSON file in argv[1]."""
import json
import sys

spec = json.load(open(sys.argv[1]))
for line in sys.stdin:
    if not line.strip():
        continue
    m = json.loads(line)
    if "id" not in m or "method" not in m:
        continue
    method = m["method"]
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "serverInfo": {"name": "stdio-fake", "version": "0"},
                  "capabilities": {"tools": {}}}
    elif method == "tools/list":
        result = {"tools": spec["tools"]}
    elif method == "tools/call":
        name = m["params"]["name"]
        result = spec.get("call_results", {}).get(name, {"content": [{"type": "text", "text": f"(stub) {name}"}]})
        if spec.get("log_calls"):
            with open(spec["log_calls"], "a") as f:
                f.write(json.dumps(m) + "\n")
    else:
        result = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": result}) + "\n")
    sys.stdout.flush()
