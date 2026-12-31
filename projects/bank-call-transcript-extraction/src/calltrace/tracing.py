"""Run Weave against a local SQLite trace store: no account, and no call text leaves the machine."""
from weave.trace import weave_client
from weave.trace.context import weave_client_context
from weave.trace_server.sqlite_trace_server import SqliteTraceServer
import json, sqlite3

def start(path, project="call-extraction"):
    srv = SqliteTraceServer(str(path)); srv.setup_tables()
    c = weave_client.WeaveClient("local", project, srv, ensure_project_exists=False)
    weave_client_context.set_weave_client_global(c)
    return c, srv

def calls(path):
    q = "select id, parent_id, op_name, inputs, output, started_at from calls order by started_at"
    return [{"id": i, "parent": p, "op": o.split("/")[-1].split(":")[0], "in": json.loads(a), "out": json.loads(b or "null"), "at": t}
            for i, p, o, a, b, t in sqlite3.connect(path).execute(q)]

def trail(path, call_id):
    """Every recorded step behind one decision, in order."""
    c = calls(path); root = next(x for x in c if x["op"] == "handle_call" and x["in"]["call_id"] == call_id)
    return [root] + [x for x in c if x["parent"] == root["id"]]
