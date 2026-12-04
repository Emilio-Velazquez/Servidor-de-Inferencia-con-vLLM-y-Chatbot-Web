import csv
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "qwen"
PROMPT = "Explica con detalle como funciona el mecanismo de atencion en un transformer."
MAX_TOKENS = 128
LEVELS = [1, 2, 4, 8, 16]

def one_request(unique=False):
    prompt_text = f"Consulta {random.randint(10000000, 99999999)}. {PROMPT}" if unique else PROMPT
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt_text}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "ignore_eos": True
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t_start = time.perf_counter()
    ttft = None
    tokens = 0
    try:
        with urllib.request.urlopen(req) as resp:
            for line in resp:
                line_str = line.decode("utf-8").strip()
                if not line_str or not line_str.startswith("data:"):
                    continue
                data_str = line_str[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices", [])
                    if choices and len(choices) > 0:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content")
                        if content and ttft is None:
                            ttft = time.perf_counter() - t_start
                    usage = chunk.get("usage")
                    if usage and "completion_tokens" in usage:
                        tokens = usage["completion_tokens"]
                except Exception:
                    pass
        latency = time.perf_counter() - t_start
        if ttft is None:
            ttft = latency
        return {"ttft": ttft, "latency": latency, "tokens": tokens}
    except Exception as e:
        return {"error": str(e)}

def run_level(conc, total, unique=False):
    results = []
    lock = threading.Lock()
    tasks_left = total
    tasks_lock = threading.Lock()

    def worker():
        nonlocal tasks_left
        while True:
            with tasks_lock:
                if tasks_left <= 0:
                    break
                tasks_left -= 1
            res = one_request(unique=unique)
            with lock:
                results.append(res)

    wall_start = time.perf_counter()
    num_threads = min(conc, total)
    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - wall_start
    return results, wall

def calc_p95(values):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * 0.95
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (k - f) * (s[c] - s[f]), 4)

def main():
    alias = sys.argv[1] if len(sys.argv) > 1 else "run"
    unique = len(sys.argv) > 2 and sys.argv[2] == "unique"
    # calentamiento de 2 peticiones
    for _ in range(2):
        one_request(unique=unique)

    fieldnames = [
        "concurrency", "requests", "errors", "wall_s",
        "mean_ttft_ms", "p50_latency_s", "p95_latency_s",
        "mean_req_tok_s", "aggregate_tok_s"
    ]
    os.makedirs("bench", exist_ok=True)
    out_path = os.path.join("bench", f"results_{alias}.csv")

    rows = []
    # imprimir encabezado
    print(",".join(fieldnames))

    for conc in LEVELS:
        total = max(8, conc * 2)
        results, wall = run_level(conc, total, unique=unique)
        errors = sum(1 for r in results if "error" in r)
        valid = [r for r in results if "error" not in r and "tokens" in r]

        wall_s = round(wall, 4)
        if valid:
            mean_ttft_ms = round(statistics.mean([r["ttft"] for r in valid]) * 1000, 2)
            p50_latency_s = round(statistics.median([r["latency"] for r in valid]), 4)
            p95_latency_s = calc_p95([r["latency"] for r in valid])
            mean_req_tok_s = round(statistics.mean([r["tokens"] / r["latency"] for r in valid]), 2)
            aggregate_tok_s = round(sum(r["tokens"] for r in valid) / wall, 2)
        else:
            mean_ttft_ms = 0.0
            p50_latency_s = 0.0
            p95_latency_s = 0.0
            mean_req_tok_s = 0.0
            aggregate_tok_s = 0.0

        row = {
            "concurrency": conc,
            "requests": len(results),
            "errors": errors,
            "wall_s": wall_s,
            "mean_ttft_ms": mean_ttft_ms,
            "p50_latency_s": p50_latency_s,
            "p95_latency_s": p95_latency_s,
            "mean_req_tok_s": mean_req_tok_s,
            "aggregate_tok_s": aggregate_tok_s
        }
        rows.append(row)
        print(f"{conc},{row['requests']},{errors},{wall_s},{mean_ttft_ms},{p50_latency_s},{p95_latency_s},{mean_req_tok_s},{aggregate_tok_s}")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
