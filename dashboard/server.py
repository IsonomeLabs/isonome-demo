"""Isonome Demo Dashboard — Live visualization of the four-layer pipeline.

Run: python dashboard/server.py
Open: http://localhost:8765
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import websockets
from websockets.server import WebSocketServerProtocol


# Simple HTTP server for the static dashboard
import http.server
import socketserver
import threading

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Isonome Demo Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: #0a0a0f;
    color: #e0e0e0;
    line-height: 1.6;
  }
  .header {
    background: linear-gradient(90deg, #1a1a2e 0%, #16213e 100%);
    padding: 1.5rem 2rem;
    border-bottom: 1px solid #2a2a4a;
  }
  .header h1 { font-size: 1.5rem; color: #00d4aa; }
  .header p { color: #8892b0; font-size: 0.9rem; }
  .container { padding: 2rem; max-width: 1200px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1.5rem; }
  .card {
    background: #13131f;
    border: 1px solid #2a2a4a;
    border-radius: 12px;
    padding: 1.5rem;
    transition: border-color 0.2s;
  }
  .card:hover { border-color: #00d4aa; }
  .card h3 { color: #00d4aa; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.75rem; }
  .card .value { font-size: 2rem; font-weight: 700; color: #fff; }
  .card .unit { font-size: 0.85rem; color: #8892b0; margin-left: 0.25rem; }
  .pipeline {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin: 2rem 0;
    flex-wrap: wrap;
  }
  .stage {
    flex: 1;
    min-width: 140px;
    text-align: center;
    padding: 1rem;
    background: #13131f;
    border: 2px solid #2a2a4a;
    border-radius: 8px;
    position: relative;
  }
  .stage.active { border-color: #00d4aa; box-shadow: 0 0 15px rgba(0,212,170,0.15); }
  .stage h4 { font-size: 0.8rem; text-transform: uppercase; color: #8892b0; }
  .stage .freq { font-size: 1.5rem; font-weight: 700; color: #fff; }
  .stage .hz { font-size: 0.75rem; color: #00d4aa; }
  .arrow { color: #2a2a4a; font-size: 1.5rem; }
  .log { background: #0d0d14; border: 1px solid #2a2a4a; border-radius: 8px; padding: 1rem; font-family: 'SF Mono', monospace; font-size: 0.8rem; max-height: 300px; overflow-y: auto; }
  .log .entry { padding: 0.2rem 0; border-bottom: 1px solid #1a1a2e; }
  .log .ts { color: #00d4aa; margin-right: 0.5rem; }
  .log .layer { color: #64d2ff; margin-right: 0.5rem; }
  .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 0.5rem; }
  .status-dot.ok { background: #00d4aa; }
  .status-dot.warn { background: #f5a623; }
  .status-dot.err { background: #ff4757; }
</style>
</head>
<body>
<div class="header">
  <h1>🔷 Isonome Runtime Dashboard</h1>
  <p>Four-layer pipeline visualization — Soma → JEPA → Cortex → Reflex</p>
</div>
<div class="container">
  <div class="grid">
    <div class="card">
      <h3>Tick Rate</h3>
      <span class="value" id="tick-rate">0</span><span class="unit">Hz</span>
    </div>
    <div class="card">
      <h3>Latency</h3>
      <span class="value" id="latency">0</span><span class="unit">ms</span>
    </div>
    <div class="card">
      <h3>Agents</h3>
      <span class="value" id="agents">1</span><span class="unit">active</span>
    </div>
    <div class="card">
      <h3>Mode</h3>
      <span class="value" id="mode">IDLE</span>
    </div>
  </div>

  <div class="pipeline">
    <div class="stage" id="stage-soma">
      <h4>Soma</h4>
      <div class="freq">100<span class="hz">Hz</span></div>
      <div style="margin-top:0.5rem;font-size:0.75rem;color:#8892b0;">Perception + Actuation</div>
    </div>
    <div class="arrow">→</div>
    <div class="stage" id="stage-jepa">
      <h4>JEPA</h4>
      <div class="freq">1<span class="hz">Hz</span></div>
      <div style="margin-top:0.5rem;font-size:0.75rem;color:#8892b0;">Frozen VLA Policy</div>
    </div>
    <div class="arrow">→</div>
    <div class="stage" id="stage-cortex">
      <h4>Cortex</h4>
      <div class="freq">0.5<span class="hz">Hz</span></div>
      <div style="margin-top:0.5rem;font-size:0.75rem;color:#8892b0;">Advice Generation</div>
    </div>
    <div class="arrow">→</div>
    <div class="stage" id="stage-reflex">
      <h4>Reflex</h4>
      <div class="freq">100<span class="hz">Hz</span></div>
      <div style="margin-top:0.5rem;font-size:0.75rem;color:#8892b0;">Safety Enforcement</div>
    </div>
  </div>

  <h3 style="color:#00d4aa;margin:1.5rem 0 0.5rem;">📋 Live Event Log</h3>
  <div class="log" id="log"></div>
</div>

<script>
  const logEl = document.getElementById('log');
  const ws = new WebSocket('ws://localhost:8766');

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === 'tick') {
      document.getElementById('tick-rate').textContent = msg.tick_rate.toFixed(1);
      document.getElementById('latency').textContent = (msg.latency_ms || 0).toFixed(2);
      document.getElementById('mode').textContent = msg.mode || 'IDLE';
      ['soma','jepa','cortex','reflex'].forEach(id => {
        const el = document.getElementById('stage-'+id);
        el.classList.toggle('active', msg.active_stage === id);
      });
    }
    if (msg.type === 'log') {
      const entry = document.createElement('div');
      entry.className = 'entry';
      const ts = new Date(msg.timestamp * 1000).toLocaleTimeString().split(' ')[0];
      entry.innerHTML = `<span class="ts">${ts}</span><span class="layer">[${msg.layer}]</span> ${msg.text}`;
      logEl.appendChild(entry);
      logEl.scrollTop = logEl.scrollHeight;
      if (logEl.children.length > 100) logEl.removeChild(logEl.firstChild);
    }
  };

  ws.onclose = () => {
    const entry = document.createElement('div');
    entry.className = 'entry';
    entry.innerHTML = '<span style="color:#ff4757;">[SYSTEM] WebSocket disconnected</span>';
    logEl.appendChild(entry);
  };
</script>
</body>
</html>
"""


class DashboardState:
    def __init__(self) -> None:
        self.tick_rate = 0.0
        self.latency_ms = 0.0
        self.mode = "IDLE"
        self.active_stage = "soma"
        self.clients: set[WebSocketServerProtocol] = set()

    async def broadcast(self, msg: dict) -> None:
        if self.clients:
            data = json.dumps(msg)
            await asyncio.gather(
                *[c.send(data) for c in self.clients if c.open],
                return_exceptions=True,
            )


STATE = DashboardState()


async def ws_handler(websocket: WebSocketServerProtocol) -> None:
    STATE.clients.add(websocket)
    try:
        await websocket.wait_closed()
    finally:
        STATE.clients.discard(websocket)


async def tick_simulator() -> None:
    """Simulate pipeline ticks and broadcast to dashboard."""
    import random
    stages = ["soma", "jepa", "cortex", "reflex"]
    layer_names = {"soma": "SOMA", "jepa": "JEPA", "cortex": "CORTEX", "reflex": "REFLEX"}
    log_messages = {
        "soma": ["RAW perception acquired", "Kernel correction applied", "Actuation complete"],
        "jepa": ["Frozen policy inference started", "Canonical chunk generated", "Policy output validated"],
        "cortex": ["Discrepancy detected on axis 2", "Advice generated: slow approach", "Prompt updated"],
        "reflex": ["Joint limits verified", "Velocity within bounds", "Safe command emitted"],
    }
    tick = 0
    while True:
        tick += 1
        stage = stages[tick % 4]
        STATE.tick_rate = 100.0 + random.gauss(0, 2)
        STATE.latency_ms = 12.0 + random.gauss(0, 1.5)
        STATE.active_stage = stage

        await STATE.broadcast({
            "type": "tick",
            "tick_rate": STATE.tick_rate,
            "latency_ms": STATE.latency_ms,
            "mode": "RUNTIME",
            "active_stage": stage,
        })

        if tick % 3 == 0:
            msg = random.choice(log_messages[stage])
            await STATE.broadcast({
                "type": "log",
                "timestamp": asyncio.get_event_loop().time(),
                "layer": layer_names[stage],
                "text": msg,
            })

        await asyncio.sleep(0.5)


def run_http_server() -> None:
    class DashboardHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-type", "text/html")
                self.end_headers()
                self.wfile.write(DASHBOARD_HTML.encode())
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            pass

    with socketserver.TCPServer(("", 8765), DashboardHandler) as server:
        print("[HTTP] Dashboard serving at http://localhost:8765")
        server.serve_forever()


async def main() -> None:
    http_thread = threading.Thread(target=run_http_server, daemon=True)
    http_thread.start()

    ws_server = await websockets.serve(ws_handler, "localhost", 8766)
    print("[WS] WebSocket server at ws://localhost:8766")

    await tick_simulator()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutting down...")
