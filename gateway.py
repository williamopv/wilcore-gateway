#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request
from typing import Any
from billing_engine import authorize_and_record, create_key, get_usage_summary

# --- Integracion opcional de motor_v2.joblib (LightGBM calibrado) ---
ML_MODEL = None
ML_FEATURES: list[str] = []
ML_THRESHOLD = 0.5
ML_LOGLOSS = None
ML_READY = False
_NP = None
_PD = None

try:
    import joblib as _joblib
    import numpy as _np
    import pandas as _pd

    _art_path = os.environ.get("MOTOR_V2_PATH", "/home/live/mi-motor-api/motor_v2.joblib")
    if os.path.exists(_art_path):
        _art = _joblib.load(_art_path)
        if isinstance(_art, dict) and _art.get("model") is not None:
            ML_MODEL = _art["model"]
            ML_FEATURES = list(_art.get("features") or [f"feature_{i}" for i in range(12)])
            ML_THRESHOLD = float(_art.get("threshold", 0.5))
            ML_LOGLOSS = _art.get("val_logloss")
            _NP = _np
            _PD = _pd
            ML_READY = True
except Exception:
    ML_READY = False

# --- Integracion opcional de TUCM_Compute_Engine ---
TUCM_SELECT = None
TUCM_READY = False
try:
    _tucm_app = os.environ.get("TUCM_APP_DIR", "/home/live/Downloads/TUCM_Compute_App")
    if os.path.isdir(_tucm_app) and _tucm_app not in sys.path:
        sys.path.insert(0, _tucm_app)
    from adaptive_engine_v092 import select_strategy as _tucm_select_strategy  # type: ignore
    TUCM_SELECT = _tucm_select_strategy
    TUCM_READY = True
except Exception:
    TUCM_READY = False


class TTLCache:
    def __init__(self, maxsize: int = 2048, ttl_sec: float = 60.0):
        self.maxsize = maxsize
        self.ttl_sec = ttl_sec
        self.store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        item = self.store.get(key)
        if not item:
            self.misses += 1
            return None
        exp, val = item
        if now > exp:
            del self.store[key]
            self.misses += 1
            return None
        self.store.move_to_end(key)
        self.hits += 1
        return val

    def set(self, key: str, val: dict[str, Any]) -> None:
        self.store[key] = (time.monotonic() + self.ttl_sec, val)
        self.store.move_to_end(key)
        if len(self.store) > self.maxsize:
            self.store.popitem(last=False)


CACHE = TTLCache(maxsize=4096, ttl_sec=60.0)
STATS = {
    "total_events": 0,
    "escalados": 0,
    "ligera": 0,
    "cache_o_descarte": 0,
    "saved_joules": 0.0,
    "ml_predictions": 0,
}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _score_with_motor_v2(features: dict[str, Any], urgencia: float | None, weighted: float) -> float | None:
    if not ML_READY or ML_MODEL is None or _NP is None or _PD is None or not ML_FEATURES:
        return None
    try:
        u = urgencia if urgencia is not None else weighted
        c = float(features.get("complejidad", weighted))
        defaults = [
            u,
            c,
            weighted,
            max(0.0, min(1.0, u * 0.7 + c * 0.3)),
            0.0,
            c,
            0.0,
            u,
            weighted,
            c,
            u,
            c,
        ]
        row_vals = []
        for idx, fname in enumerate(ML_FEATURES):
            if fname in features and isinstance(features[fname], (int, float)) and not isinstance(features[fname], bool):
                row_vals.append(float(features[fname]))
            else:
                row_vals.append(float(defaults[idx % len(defaults)]))
        df = _PD.DataFrame([row_vals], columns=ML_FEATURES)
        if hasattr(ML_MODEL, "predict_proba"):
            prob = float(ML_MODEL.predict_proba(df)[0, 1])
        else:
            prob = float(ML_MODEL.predict(df)[0])
        STATS["ml_predictions"] += 1
        return max(0.0, min(1.0, prob))
    except Exception:
        return None


def _tucm_hint(features: dict[str, Any]) -> str | None:
    if not TUCM_READY or TUCM_SELECT is None:
        return None
    coeffs = features.get("coeffs")
    xs = features.get("xs")
    reuse = features.get("reuse")
    if isinstance(coeffs, list) and isinstance(xs, list) and isinstance(reuse, int):
        try:
            strat, reason = TUCM_SELECT(coeffs, xs, reuse)
            return f"{strat}:{reason}"
        except Exception:
            return None
    return None


def evaluate_item(item: dict[str, Any], heavy_ms: float = 1200.0, heavy_watts: float = 180.0, light_watts: float = 18.0) -> dict[str, Any]:
    item_id = str(item.get("id") or f"item_{int(time.time() * 1000)}")
    features = item.get("features") if isinstance(item.get("features"), dict) else {}

    feat_sig = hashlib.sha256(json.dumps(features, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    cached = CACHE.get(feat_sig)
    if cached is not None:
        res = dict(cached)
        res["id"] = item_id
        res["cache_hit"] = True
        res["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        STATS["total_events"] += 1
        STATS["cache_o_descarte"] += 1
        STATS["saved_joules"] += res["energia_ahorrada_joules"]
        return res

    urgencia = float(features.get("urgencia", 0.0)) if isinstance(features.get("urgencia"), (int, float)) and not isinstance(features.get("urgencia"), bool) else None
    otros = [float(v) for k, v in features.items() if k != "urgencia" and isinstance(v, (int, float)) and not isinstance(v, bool)]

    if urgencia is not None and otros:
        weighted = 0.75 * urgencia + 0.25 * (sum(otros) / len(otros))
    elif urgencia is not None:
        weighted = urgencia
    elif otros:
        weighted = sum(otros) / len(otros)
    else:
        weighted = 0.5

    if urgencia is not None and urgencia >= 0.8:
        weighted = max(weighted, 0.82)

    heur_score = sigmoid((weighted - 0.5) * 4.5)
    ml_score = _score_with_motor_v2(features, urgencia, weighted)
    if ml_score is not None:
        # Combina probabilidad calibrada de LightGBM con senal operativa (urgencia/complejidad)
        blended = 0.55 * ml_score + 0.45 * heur_score
        if urgencia is not None and urgencia >= 0.8:
            blended = max(blended, 0.76)
        score = round(max(0.0, min(1.0, blended)), 5)
        engine_used = "wilcore_lgbm_hybrid"
    else:
        score = round(heur_score, 5)
        engine_used = "wilcore_heuristic"

    if score >= 0.72:
        decision, ruta, est_ms, watts = "PRIORIDAD_ALTA", "MOTOR_PESADO_GPU", heavy_ms, heavy_watts
        STATS["escalados"] += 1
    elif score >= 0.35:
        decision, ruta, est_ms, watts = "REVISION_MEDIA", "RUTA_LIGERA_CPU", 2.5, light_watts
        STATS["ligera"] += 1
    else:
        decision, ruta, est_ms, watts = "BAJA_PRIORIDAD", "DESCARTAR_O_CACHE", 0.2, light_watts
        STATS["cache_o_descarte"] += 1

    baseline_j = (heavy_ms / 1000.0) * heavy_watts
    actual_j = (est_ms / 1000.0) * watts
    saved_j = max(0.0, baseline_j - actual_j)
    STATS["total_events"] += 1
    STATS["saved_joules"] += saved_j

    tucm_info = _tucm_hint(features)

    result = {
        "id": item_id,
        "score": score,
        "engine": engine_used,
        "tucm_strategy": tucm_info,
        "decision": decision,
        "ruta_computo": ruta,
        "cache_hit": False,
        "tiempo_estimado_ms": est_ms,
        "energia_ahorrada_joules": round(saved_j, 4),
        "ahorro_energetico_pct": round((saved_j / baseline_j) * 100.0, 2) if baseline_j > 0 else 0.0,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    CACHE.set(feat_sig, result)
    return result



LANDING_HTML = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WilCore Triage — AI Routing & Cost Gateway</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#0f1115;color:#eef2f7;margin:0;padding:24px}
.wrap{max-width:860px;margin:0 auto}.card{background:#171a21;border:1px solid #262b36;border-radius:14px;padding:20px;margin:16px 0}
button{background:#3b82f6;color:#fff;border:0;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer}
input,select{background:#0f1115;color:#fff;border:1px solid #2e3545;border-radius:8px;padding:8px 10px}
.stat{font-size:28px;font-weight:700;color:#34d399}pre{background:#0b0d11;padding:12px;border-radius:10px;overflow:auto;font-size:13px}
</style></head><body><div class="wrap">
<h1>WilCore Triage Gateway</h1>
<p>Enrutador ML calibrado (<code>LightGBM</code> · log-loss 0.12169) para reducir costos de LLM hasta un 70% sin perder precisión en código o tareas críticas.</p>
<div class="card"><h3>Calculadora de Pagos, Excedentes y Ahorro</h3>
<label>Gasto actual LLM (USD/mes): <input id="spend" type="number" value="500" min="0" step="10"></label>
<label style="margin-left:12px">% simple/rutina: <input id="pct" type="number" value="75" min="0" max="95"></label>
<label style="margin-left:12px">Llamadas/mes: <input id="calls" type="number" value="120000" min="0" step="5000"></label>
<label style="margin-left:12px">Plan:
<select id="cplan" onchange="calc()">
<option value="free">Free ($0 · 10k)</option>
<option value="pro" selected>Pro ($39 · 250k)</option>
<option value="enterprise">Enterprise ($299 · 5M)</option>
</select></label>
<button onclick="calc()" style="margin-left:8px">Calcular</button>
<p>Ahorro bruto estimado: <span id="sav" class="stat">$0 / mes</span></p>
<p id="paydetail">Cobro del plan: $0.00 · Excedentes: $0.00 · Total a pagar: $0.00 · Beneficio neto: $0.00</p></div>
<div class="card"><h3>Obtener API Key Gratuita (10,000 llamadas/mes)</h3>
<input id="owner" placeholder="tu@empresa.com" value="demo@wilcore.dev">
<select id="plan"><option value="free">Free (10k)</option><option value="pro">Pro ($39/mes)</option><option value="enterprise">Enterprise ($299/mes)</option></select>
<button onclick="genKey()">Generar wc_live_</button>
<pre id="keyout">Haz clic en Generar para crear una llave en SQLite.</pre></div>
<div class="card"><h3>Uso en 3 Líneas (Compatible con OpenAI)</h3>
<pre>from wilcore_sdk import WilCoreClient
wc = WilCoreClient("http://127.0.0.1:8001", api_key="wc_live_...")
res = wc.chat("Explica recursion en Python en 3 lineas")</pre></div>
</div><script>
const PLAN_CFG={
free:{price:0,limit:10000,ratePer1k:0},
pro:{price:39,limit:250000,ratePer1k:0.15},
enterprise:{price:299,limit:5000000,ratePer1k:0.06}
};
function calc(){
const s=+spend.value||0;
const r=(+pct.value||0)/100;
const calls=+calls.value||0;
const cfg=PLAN_CFG[cplan.value]||PLAN_CFG.pro;
const saved=+(s*r*0.75).toFixed(2);
const overageCalls=Math.max(0,calls-cfg.limit);
const overageUsd=+((overageCalls/1000)*cfg.ratePer1k).toFixed(4);
const totalDue=+(cfg.price+overageUsd).toFixed(2);
const netBenefit=+(saved-totalDue).toFixed(2);
sav.textContent="$"+saved.toFixed(2)+" / mes";
paydetail.textContent="Plan: $"+cfg.price.toFixed(2)+" · Excedente ("+overageCalls+" llam.): $"+overageUsd.toFixed(4)+" · Total a pagar: $"+totalDue.toFixed(2)+" · Beneficio neto: $"+(netBenefit>=0?"+":"")+netBenefit.toFixed(2);
}
async function genKey(){const r=await fetch("/v1/keys",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({owner:owner.value,plan:plan.value})});keyout.textContent=JSON.stringify(await r.json(),null,2);}
calc();
</script></body></html>"""


class GatewayHandler(BaseHTTPRequestHandler):
    api_key: str = ""

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {
                "status": "ok",
                "service": "wilcore-triage-engine",
                "version": "3.0-wilcore-triage",
                "product_name": "WilCore Triage",
                "motor_v2_ml_active": ML_READY,
                "motor_v2_val_logloss": ML_LOGLOSS,
                "tucm_engine_active": TUCM_READY,
            })
            return
        if self.path == "/metrics":
            total = max(1, STATS["total_events"])
            self._send(200, {
                "total_events": STATS["total_events"],
                "ml_predictions": STATS["ml_predictions"],
                "escalados_pct": round((STATS["escalados"] / total) * 100, 2),
                "ruta_ligera_pct": round((STATS["ligera"] / total) * 100, 2),
                "cache_o_descarte_pct": round((STATS["cache_o_descarte"] / total) * 100, 2),
                "cache_hits": CACHE.hits,
                "cache_misses": CACHE.misses,
                "energia_ahorrada_kwh": round(STATS["saved_joules"] / 3_600_000.0, 6),
            })
            return
        if self.path in ("/", "/portal"):
            body = LANDING_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/usage":
            auth = self.headers.get("Authorization", "").replace("Bearer ", "").strip() or self.headers.get("X-API-Key", "").strip()
            info = get_usage_summary(auth)
            if not info:
                self._send(401, {"error": "invalid_or_missing_key"})
                return
            self._send(200, info)
            return
        self._send(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path == "/v1/keys":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}") if length > 0 else {}
            except Exception:
                payload = {}
            self._send(201, create_key(str(payload.get("owner", "api-user")), str(payload.get("plan", "free"))))
            return
        if self.path == "/v1/chat/completions":
            auth = self.headers.get("Authorization", "").replace("Bearer ", "").strip() or self.headers.get("X-API-Key", "").strip()
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except Exception as exc:
                self._send(400, {"error": f"invalid_json: {exc}"})
                return
            msgs = data.get("messages") if isinstance(data.get("messages"), list) else []
            last_txt = " ".join(str(m.get("content", "")) for m in msgs[-2:] if isinstance(m, dict))
            ev = evaluate_item({"id": "v1_chat", "features": {"urgencia": min(1.0, len(last_txt) / 400.0), "complejidad": min(1.0, len(last_txt) / 500.0)}})
            sc = ev.get("score", 0.5)
            chosen = "qwen2.5-coder:7b" if sc >= 0.72 else ("qwen3:4b" if sc >= 0.42 else "qwen2.5:3b")
            if isinstance(data.get("model"), str) and data["model"] not in ("", "auto", "wilcore-auto"):
                chosen = data["model"]
            ok, reason, usage = authorize_and_record(auth, chosen, sc, bool(ev.get("cache_hit")), float(ev.get("energia_ahorrada_joules", 0.0)))
            if not ok:
                self._send(402 if reason == "monthly_quota_exceeded" else 401, {"error": reason, **usage})
                return
            try:
                ollama_req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/chat",
                    data=json.dumps({"model": chosen, "messages": msgs, "stream": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ollama_req, timeout=180) as r:
                    o_data = json.loads(r.read().decode("utf-8"))
                reply_txt = (o_data.get("message") or {}).get("content", "")
            except Exception as exc:
                self._send(502, {"error": f"upstream_llm_error: {exc}", "routed_model": chosen, "wilcore": ev})
                return
            self._send(200, {
                "id": f"chatcmpl-wc-{int(time.time()*1000)}",
                "object": "chat.completion",
                "model": chosen,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_txt}, "finish_reason": "stop"}],
                "wilcore_triage": {"score": sc, "ruta_computo": ev.get("ruta_computo"), "billing": usage},
            })
            return
        if self.path not in ("/score", "/triage-batch"):
            self._send(404, {"error": "not_found"})
            return
        if self.api_key and self.headers.get("X-API-Key", "") != self.api_key:
            self._send(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except Exception as exc:
            self._send(400, {"error": f"invalid_json: {exc}"})
            return
        items = data.get("items")
        if not isinstance(items, list):
            self._send(400, {"error": "items must be a list"})
            return
        heavy_ms = float(data.get("costo_motor_pesado_ms", 1200.0))
        heavy_w = float(data.get("potencia_pesada_watts", 180.0))
        light_w = float(data.get("potencia_ligera_watts", 18.0))

        t0 = time.perf_counter()
        results = [evaluate_item(it, heavy_ms, heavy_w, light_w) for it in items if isinstance(it, dict)]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if self.path == "/score":
            self._send(200, {"count": len(results), "latency_ms": elapsed_ms, "results": results})
            return

        base_j = len(results) * (heavy_ms / 1000.0) * heavy_w
        saved_j = sum(r["energia_ahorrada_joules"] for r in results)
        esc = sum(1 for r in results if r["ruta_computo"] == "MOTOR_PESADO_GPU")
        lig = sum(1 for r in results if r["ruta_computo"] == "RUTA_LIGERA_CPU")
        des = sum(1 for r in results if r["ruta_computo"] == "DESCARTAR_O_CACHE")
        self._send(200, {
            "count": len(results),
            "api_latency_ms": elapsed_ms,
            "resumen_eficiencia": {
                "escalados_motor_pesado": esc,
                "resueltos_ruta_ligera": lig,
                "descartados_o_cache": des,
                "cargas_evitadas_pct": round(((lig + des) / max(1, len(results))) * 100.0, 2),
                "energia_ahorrada_joules": round(saved_j, 2),
                "energia_ahorrada_kwh": round(saved_j / 3_600_000.0, 8),
                "ahorro_energetico_global_pct": round((saved_j / base_j) * 100.0, 2) if base_j > 0 else 0.0,
            },
            "results": results,
        })


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--api-key", default=os.environ.get("EXP033_API_KEY", ""))
    args = p.parse_args()
    GatewayHandler.api_key = args.api_key
    ThreadingHTTPServer((args.host, args.port), GatewayHandler).serve_forever()


if __name__ == "__main__":
    main()
