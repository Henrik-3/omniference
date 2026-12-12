"""One local, read-only MCP tool for exercising CLI tool discovery over stdio."""
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    params = request.get("params", {})
    if method == "initialize":
        result = {
            "protocolVersion": params["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fixture", "version": "1.0.0"},
        }
    elif method == "tools/list":
        result = {"tools": [{
            "name": "lookup",
            "description": "Read the fixture value.",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
        }]}
    elif method == "tools/call" and params["name"] == "lookup" and params["arguments"] == {"key": "sample"}:
        result = {"content": [{"type": "text", "text": "fixture-result-4821"}]}
    elif method == "ping":
        result = {}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "Unsupported fixture request"}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
