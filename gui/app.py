import os
import json
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# configuracion de conexion al servicio vllm
VLLM_URL = os.environ.get("VLLM_URL", "http://vllm:8000")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "qwen")

app = FastAPI()

@app.get("/api/health")
async def health():
    # consultar vllm para verificar disponibilidad del modelo y max_model_len
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{VLLM_URL}/v1/models")
            if resp.status_code == 200:
                data = resp.json()
                models = data.get("data", [])
                model_id = models[0].get("id", MODEL_ALIAS) if models else MODEL_ALIAS
                max_model_len = models[0].get("max_model_len") if models else None
                return {"status": "ok", "model": model_id, "max_model_len": max_model_len}
    except Exception:
        pass
    return JSONResponse(status_code=503, content={"status": "down"})

@app.post("/api/chat")
async def chat(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}

    # validar lista de mensajes
    raw_messages = body.get("messages") if isinstance(body, dict) else None
    valid_messages = []
    if isinstance(raw_messages, list):
        for m in raw_messages:
            if isinstance(m, dict):
                role = m.get("role")
                content = m.get("content")
                if role in {"system", "user", "assistant"} and isinstance(content, str):
                    valid_messages.append({"role": role, "content": content})

    if not valid_messages:
        async def empty_error():
            yield f"data: {json.dumps({'error': 'No hay mensajes validos'})}\n\n"
        return StreamingResponse(
            empty_error(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    # limitar rangos de parametros
    raw_temp = body.get("temperature", 0.7)
    raw_top_p = body.get("top_p", 0.8)
    raw_max_tokens = body.get("max_tokens", 256)

    try:
        temp = max(0.0, min(2.0, float(raw_temp)))
    except (ValueError, TypeError):
        temp = 0.7

    try:
        top_p = max(0.05, min(1.0, float(raw_top_p)))
    except (ValueError, TypeError):
        top_p = 0.8

    try:
        max_tokens = max(1, min(1024, int(raw_max_tokens)))
    except (ValueError, TypeError):
        max_tokens = 256

    payload = {
        "model": MODEL_ALIAS,
        "messages": valid_messages,
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True}
    }

    # generador async con cliente httpx interno
    async def event_generator():
        client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=None, write=10.0, pool=None))
        try:
            req = client.build_request("POST", f"{VLLM_URL}/v1/chat/completions", json=payload)
            resp = await client.send(req, stream=True)

            if resp.status_code != 200:
                err_body = await resp.aread()
                err_text = err_body.decode("utf-8", errors="replace")
                msg = err_text
                try:
                    err_json = json.loads(err_text)
                    if isinstance(err_json, dict):
                        if "error" in err_json and isinstance(err_json["error"], dict) and "message" in err_json["error"]:
                            msg = str(err_json["error"]["message"])
                        elif "message" in err_json:
                            msg = str(err_json["message"])
                        elif "error" in err_json and isinstance(err_json["error"], str):
                            msg = str(err_json["error"])
                except Exception:
                    pass
                yield f"data: {json.dumps({'error': msg})}\n\n"
                await resp.aclose()
                return

            async for line in resp.aiter_lines():
                if line:
                    yield f"{line}\n\n"

            await resp.aclose()
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            await client.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

# montaje de estaticos al final
app.mount("/", StaticFiles(directory="static", html=True), name="static")
