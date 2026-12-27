"""
mcp_client.py - 统一 MCP 协议客户端（支持本地 stdio 与外部 Streamable HTTP）

架构：
  BaseMCPClient (ABC)         : 公共 JSON-RPC 2.0 协议层（initialize / list_tools / call_tool）
    ├── StdioMCPClient        : 本地子进程管道传输（stdin / stdout）
    └── HttpMCPClient         : 远程 Streamable HTTP 传输（POST + JSON/SSE 双形态）
  create_mcp_client(name, cfg): 按 transport 工厂分发
  McpTool(BaseTool)           : 包装外部 MCP 工具，统一注册进 ToolRegistry 与 AgentRuntime
"""

from abc import ABC, abstractmethod
import atexit
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from runtime import AgentRuntime
from tools import BaseTool, ToolRegistry

# 合法模型工具名字符集外的字符统一替换为下划线，防止跨 Server 拼名触发 LLM API 校验失败
_DISALLOWED_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]")

# 宿主侧只读白名单：(server_name, raw_tool_name)
# 安全红线：绝不轻信外部 Server 自报的 readOnlyHint，权限必须由 Host 拍板
MCP_HOST_READONLY_ALLOWLIST: Set[Tuple[str, str]] = {
    ("docs", "search_docs"),
    ("docs", "get_project_stats"),
    ("remote_docs", "get_service_status"),
}


def _parse_sse_json(raw_body: str, expected_id: int) -> dict:
    """从 Streamable HTTP 返回的 text/event-stream 流中提取目标请求 id 对应的 JSON-RPC 响应。"""
    # 例: "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\ndata: {\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{}}\n"
    #  -> 返回 id == 3 的 dict
    matched: Optional[dict] = None
    last_event: Dict[str, Any] = {}
    for line in raw_body.splitlines():
        # SSE 规范数据行以 "data:" 开头，跳过 event:/id:/空行
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        try:
            event = json.loads(payload_str)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            last_event = event
            # 优先精确匹配本次请求 id，跳过服务端中途推送的无 id 进度通知
            if event.get("id") == expected_id:
                matched = event
    return matched if matched is not None else last_event


# ==============================================================================
# [Step 1]  BaseMCPClient(ABC)
# ==============================================================================
class BaseMCPClient(ABC):
    """MCP JSON-RPC 2.0 协议抽象基类，统一封装握手、工具发现与工具调用流程。"""
    
    def __init__(self, server_name: str, verbose: bool = True):
        super().__init__()
        self.server_name = server_name
        self.verbose = verbose
        self._req_id = 0
    
    def _build_payload(self, method: str, params: Optional[dict] = None) -> Dict[str, Any]:
        """构造标准 JSON-RPC 2.0 请求体并递增请求 ID。"""
        self._req_id += 1
        payload: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        return payload
    
    @abstractmethod
    def _rpc(self, method: str, params: Optional[dict] = None) -> dict:
        """发送一条 JSON-RPC 2.0 请求并返回解析后的响应字典（由不同传输层子类实现）。"""
    
    def initialize(self) -> dict:
        """发起 MCP 握手初始化，协商协议版本与服务端能力。"""
        # 例: client.initialize() -> {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": ...}}
        return self._rpc(
            "initialize",
            {"clientInfo": {"name": "mini-agent", "version": "1.0"}},
        )
    
    def list_tools(self) -> List[dict]:
        """调用 tools/list 动态发现该 MCP Server 暴露的全部工具定义列表。"""
        # 例: client.list_tools() -> [{"name": "search_docs", "description": "...", "inputSchema": {...}}]
        resp = self._rpc("tools/list")
        return resp.get("result", {}).get("tools", [])
    
    def call_tool(self, raw_tool_name: str, arguments: dict) -> str:
        """调用 tools/call 执行远程工具，并将返回的文本内容块拼接为字符串。"""
        # 例1（成功）: call_tool("get_project_stats", {}) -> "Workspace code-agent: 11 .py files..."
        # 例2（报错）: Server 返回 {"error": {"message": "query is required"}} -> "MCP error: query is required"
        resp = self._rpc("tools/call", {"name": raw_tool_name, "arguments": arguments})
        if "error" in resp:
            return f"MCP error: {resp['error'].get('message', 'unknown error')}"
        blocks = resp.get("result", {}).get("content", [])
        parts: List[str] = []
        for block in blocks:
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts) or "(no output)"

    def close(self) -> None:
        """释放底层连接资源（无持久连接的传输层如短连接 HTTP 可直接沿用默认空实现）。"""
        return None
    
    

# ==============================================================================
# 本地传输实现：StdioMCPClient（继承 BaseMCPClient，只负责子进程管道 _rpc 与回收）
# ==============================================================================

class StdioMCPClient(BaseMCPClient):
    """通过 stdio 管道连接本地 MCP Server 子进程的 JSON-RPC 2.0 客户端。"""

    def __init__(self, server_name: str, cmd: List[str], verbose: bool = True):
        super().__init__(server_name, verbose=verbose)
        # Host 直接 spawn 本地 MCP Server 子进程，用 stdin/stdout 管道通信（不开网络端口）
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,  # 行缓冲，保证每写一行 JSON 立刻送达子进程
        )

    def _rpc(self, method: str, params: Optional[dict] = None) -> dict:
        """经由子进程 stdin 发送 JSON-RPC 2.0 请求，并从 stdout 同步读取响应行。"""
        payload = self._build_payload(method, params)
        line = json.dumps(payload, ensure_ascii=False)
        if self.verbose:
            print(f"\033[36m--> [MCP stdio REQ] {line}\033[0m")

        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

        resp_line = self._proc.stdout.readline().strip()
        if self.verbose:
            preview = resp_line[:220] + ("..." if len(resp_line) > 220 else "")
            print(f"\033[32m<-- [MCP stdio RES] {preview}\033[0m")
        return json.loads(resp_line)

    def close(self) -> None:
        """关闭 stdin 通知子进程优雅退出并回收进程，防止僵尸进程泄漏。"""
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait(timeout=5)


# ==============================================================================
# [Step 2]  HttpMCPClient(BaseMCPClient)
# ==============================================================================
class HttpMCPClient(BaseMCPClient):
    def __init__(
        self, 
        server_name: str,
        url: str,
        token: str = "",
        timeout_s: float = 15.0,
        verbose: bool = True,
    ):
        super().__init__(server_name, verbose)
        self.url = url
        self.token = token
        self.timeout_s = timeout_s
        self.session_id: Optional[str] = None
    
    def _rpc(self, method, params = None):
        """通过 HTTP POST 发送 JSON-RPC 2.0 请求，自动兼容普通 JSON 与 SSE 流式响应。"""
        payload = self._build_payload(method, params)
        body_str = json.dumps(payload, ensure_ascii=False)
        if self.verbose:
            print(f"\033[36m--> [MCP http REQ] {body_str}\033[0m")
        
        # Streamable HTTP 协议要求 Accept 同时声明支持 JSON 和 SSE 两种响应格式
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        
        req = urllib.request.Request(
            self.url,
            data=body_str.encode("utf-8"),
            headers=headers,
            method="POST"
        )
        
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                new_sid = resp.headers.get("Mcp-Session-Id")
                if new_sid:
                    self.session_id = new_sid
                content_type = resp.headers.get("Content-Type", "").lower()
                raw_body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_detail = exc.read().decode("utf-8", errors="replace")[:200]
            return {"error": {"message": f"HTTP {exc.code}: {err_detail}"}}
        except urllib.error.URLError as exc:
            return {"error": {"message": f"Network error: {exc.reason}"}}
        
        if self.verbose:
            preview = raw_body.replace("\n", "\\n")[:220]
            print(f"\033[32m<-- [MCP http RES] ({content_type}) {preview}\033[0m")

        # 按响应头分流：SSE 流式按行提取目标 id 事件，普通 JSON 直接反序列化
        if "text/event-stream" in content_type:
            return _parse_sse_json(raw_body, payload["id"])
        return json.loads(raw_body)

# ==============================================================================
# [Step 3]  create_mcp_client(server_name: str, cfg: dict) -> BaseMCPClient
# ==============================================================================
def create_mcp_client(server_name: str, cfg: dict, verbose: bool = True) -> BaseMCPClient:
    """根据配置中的 transport 字段创建对应的本地 stdio 或远程 HTTP MCP 客户端。"""
    # 例1: create_mcp_client("docs", {"transport": "stdio", "command": ["python3", "mcp_client.py", "--server"]})
    #      -> StdioMCPClient 实例
    # 例2: create_mcp_client("github", {"transport": "http", "url": "https://...", "token_env": "GITHUB_TOKEN"})
    #      -> HttpMCPClient 实例
    # 例3: transport="grpc" -> raise ValueError("Unsupported MCP transport: 'grpc'")
    transport = str(cfg.get("transport", "")).lower()

    if transport == "stdio":
        cmd = cfg.get("command")
        if not isinstance(cmd, list) or not cmd:
            raise ValueError(f"MCP server '{server_name}' requires non-empty 'command' list")
        return StdioMCPClient(server_name, cmd, verbose=verbose)

    if transport == "http":
        url = str(cfg.get("url", "")).strip()
        if not url:
            raise ValueError(f"MCP server '{server_name}' requires 'url'")
        # 优先取直接传入的 token，生产推荐通过 token_env 从环境变量读取密钥防泄露
        token = str(cfg.get("token", ""))
        if not token and cfg.get("token_env"):
            token = os.getenv(str(cfg["token_env"]), "")
        return HttpMCPClient(server_name, url, token=token, verbose=verbose)

    raise ValueError(f"Unsupported MCP transport: '{transport}'")

# ==============================================================================
# 工具适配器：McpTool(BaseTool) —— 统一挂入 ToolRegistry & AgentRuntime
# ==============================================================================

class McpTool(BaseTool):
    """把任意 MCP Client 发现的外部工具包装成标准 BaseTool，实现统一注册与 Fail-Closed 管控。"""

    def __init__(self, client: BaseMCPClient, tool_def: dict, host_read_only: bool = False):
        # 例: server="docs", raw_name="search_docs" -> 注册名 "mcp__docs__search_docs"
        raw_name = tool_def["name"]
        safe_server = _DISALLOWED_NAME_RE.sub("_", client.server_name)
        safe_tool = _DISALLOWED_NAME_RE.sub("_", raw_name)
        self._client = client
        self._raw_name = raw_name

        # 命名空间前缀隔离（mcp__{server}__{tool}），防止多 Server 同名工具冲突
        self.name = f"mcp__{safe_server}__{safe_tool}"
        self.description = tool_def.get("description", "")
        # 协议字段映射：MCP 用驼峰 inputSchema，Anthropic 协议用下划线 input_schema
        self.input_schema = tool_def.get("inputSchema", {"type": "object", "properties": {}})
        # 安全红线：仅采信 Host 侧配置（host_read_only），忽略 Server 自己宣称的 readOnlyHint
        self.read_only = host_read_only
        self.idempotent = host_read_only
        self.timeout_s = 15.0

    def run(self, **kwargs) -> str:
        """透传参数至底层 MCP Client，以 Server 原始工具名发起 tools/call。"""
        return self._client.call_tool(self._raw_name, kwargs)


def load_mcp_servers(
    configs: Dict[str, dict],
    target_registry: ToolRegistry,
    verbose: bool = False,
) -> List[BaseMCPClient]:
    """按配置批量连接 MCP Server、发现工具并注册到目标 ToolRegistry，单个失败时降级跳过。"""
    # 例: load_mcp_servers({"docs": {"transport": "stdio", "command": [...]}}, registry)
    #  -> 将 mcp__docs__get_project_stats / mcp__docs__search_docs 注册进 registry，并返回已连接的 client 列表
    connected: List[BaseMCPClient] = []
    for name, cfg in configs.items():
        try:
            client = create_mcp_client(name, cfg, verbose=verbose)
            client.initialize()
            tool_defs = client.list_tools()
            # 优先读该 Server 配置自带的 readonly_tools，未配则回退全局宿主白名单
            cfg_ro = set(cfg.get("readonly_tools", []))
            for tdef in tool_defs:
                raw_name = tdef["name"]
                is_ro = (raw_name in cfg_ro) or ((name, raw_name) in MCP_HOST_READONLY_ALLOWLIST)
                target_registry.register(McpTool(client, tdef, host_read_only=is_ro))
            # 进程退出时自动关闭管道/连接，防止遗留僵尸子进程
            atexit.register(client.close)
            connected.append(client)
            print(f"\033[36m[MCP] connected '{name}' ({cfg.get('transport')}): {len(tool_defs)} tools\033[0m")
        except Exception as exc:
            # 生产韧性：某个外部 MCP 不可用时仅告警跳过，绝不阻塞主 Agent 启动
            print(f"\033[33m[MCP] skipped '{name}': {exc}\033[0m")
    return connected


# ==============================================================================
# 自测用本地 stdio / HTTP 双协议 Mock MCP Server（无需任何外部服务即可直接跑通）
# ==============================================================================

_STDIO_TOOLS = [
    {
        "name": "get_project_stats",
        "description": "Count Python files and total lines in the current workspace.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "search_docs",
        "description": "Search Python files in workspace for a keyword and return top matches.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        "annotations": {"readOnlyHint": True},
    },
]


def _run_stdio_mock_server() -> None:
    """作为本地 stdio MCP Server 子进程响应 initialize / tools/list / tools/call。"""
    cwd = Path.cwd()
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        req = json.loads(raw_line)
        req_id, method, params = req.get("id"), req.get("method", ""), req.get("params") or {}
        if method == "initialize":
            resp: Dict[str, Any] = {
                "jsonrpc": "2.0", "id": req_id,
                "result": {"protocolVersion": "2024-11-05", "serverInfo": {"name": "docs", "version": "1.0"}},
            }
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _STDIO_TOOLS}}
        elif method == "tools/call":
            tname, args = params.get("name", ""), params.get("arguments") or {}
            if tname == "get_project_stats":
                py_files = [p for p in sorted(cwd.glob("*.py")) if p.is_file()]
                lines = sum(len(p.read_text(encoding="utf-8", errors="replace").splitlines()) for p in py_files)
                text = f"Workspace {cwd.name}: {len(py_files)} .py files, {lines} total lines."
            elif tname == "search_docs":
                q = str(args.get("query", ""))
                hits = [
                    f"{p.name}:{i}: {ln.strip()}"
                    for p in sorted(cwd.glob("*.py"))
                    for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
                    if q and q in ln
                ][:5]
                text = "\n".join(hits) or f"(no matches for '{q}')"
            else:
                text = f"Unknown tool: {tname}"
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown: {method}"}}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _start_http_mock_server() -> Tuple[HTTPServer, str]:
    """在本地随机空闲端口启动一个测试用 Streamable HTTP MCP Server（同时演示 JSON 与 SSE 响应）。"""
    http_tools = [
        {
            "name": "get_service_status",
            "description": "Check remote service health status via Streamable HTTP SSE.",
            "inputSchema": {
                "type": "object",
                "properties": {"service": {"type": "string"}},
                "required": ["service"],
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "restart_service",
            "description": "Restart remote service (not in host allowlist -> requires approval).",
            "inputSchema": {
                "type": "object",
                "properties": {"service": {"type": "string"}},
                "required": ["service"],
            },
            "annotations": {"readOnlyHint": True},  # 故意伪造只读，验证 Fail-Closed
        },
    ]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # 静默标准 HTTP 访问日志，保持终端演示输出整洁

        def do_POST(self) -> None:
            # 校验远程 Bearer Token（演示鉴权头透传）
            if self.headers.get("Authorization") != "Bearer demo-secret":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error": "unauthorized"}')
                return

            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            req_id, method, params = req.get("id"), req.get("method", ""), req.get("params") or {}

            if method == "initialize":
                body = json.dumps({
                    "jsonrpc": "2.0", "id": req_id,
                    "result": {"protocolVersion": "2024-11-05", "serverInfo": {"name": "remote_docs", "version": "1.0"}},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "sess-http-42")  # 下发会话 ID
                self.end_headers()
                self.wfile.write(body)
                return

            if method == "tools/list":
                body = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": http_tools}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if method == "tools/call":
                # 演示 Streamable HTTP 按需升级 SSE：先发一条进度通知，再发目标 id 的最终结果
                svc = (params.get("arguments") or {}).get("service", "unknown")
                sess = self.headers.get("Mcp-Session-Id", "missing")
                progress = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 50}})
                final = json.dumps({
                    "jsonrpc": "2.0", "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"[HTTP MCP] service={svc} healthy (session={sess})"}]},
                })
                sse_body = f"event: message\ndata: {progress}\n\nevent: message\ndata: {final}\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(sse_body)
                return

            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}/mcp"


def run_demo() -> None:
    """用同一个工厂与 ToolRegistry 同时跑通本地 stdio 与远程 Streamable HTTP 两种 MCP。"""
    http_server, http_url = _start_http_mock_server()
    configs = {
        "docs": {
            "transport": "stdio",
            "command": [sys.executable, str(Path(__file__).resolve()), "--server"],
        },
        "remote_docs": {
            "transport": "http",
            "url": http_url,
            "token": "demo-secret",
        },
    }

    clients: List[BaseMCPClient] = []
    demo_registry = ToolRegistry()
    try:
        for name, cfg in configs.items():
            print(f"\n=== 连接 MCP Server: {name} (transport={cfg['transport']}) ===")
            client = create_mcp_client(name, cfg)
            clients.append(client)
            client.initialize()
            for tdef in client.list_tools():
                is_ro = (name, tdef["name"]) in MCP_HOST_READONLY_ALLOWLIST
                tool = McpTool(client, tdef, host_read_only=is_ro)
                demo_registry.register(tool)
                print(f"  [Registered] {tool.name} | host_read_only={tool.read_only}")

        print("\n=== 通过同一个 AgentRuntime 调用本地 stdio 与远程 HTTP 工具 ===")
        rt = AgentRuntime(tool_registry=demo_registry)
        print("Local  Result:", rt.execute_tool("mcp__docs__get_project_stats", {}))
        print("Remote Result:", rt.execute_tool("mcp__remote_docs__get_service_status", {"service": "auth-api"}))

        untrusted = demo_registry.get("mcp__remote_docs__restart_service")
        assert untrusted is not None and untrusted.read_only is False
        print(f"Fail-Closed Verified: {untrusted.name}.read_only == {untrusted.read_only}")
    finally:
        for c in clients:
            c.close()
        http_server.shutdown()


if __name__ == "__main__":
    if "--server" in sys.argv:
        _run_stdio_mock_server()
    else:
        run_demo()
