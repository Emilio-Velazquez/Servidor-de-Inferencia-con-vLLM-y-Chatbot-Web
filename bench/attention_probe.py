import json
import os
import sys
import urllib.request

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "qwen"
PROBES = [
    ("1a_referencia_grande", "El trofeo no cabe en el bolso porque es demasiado grande. ¿Qué es demasiado grande?"),
    ("1b_referencia_pequeno", "El trofeo no cabe en el bolso porque es demasiado pequeño. ¿Qué es demasiado pequeño?"),
    ("2_polisemia_banco", "¿Qué significa 'banco' en cada frase? 1) Me senté en el banco del parque a leer. 2) Fui al banco a pedir un préstamo."),
    ("4_posicion_lista", "Lista: manzana, perro, silla, nube, lápiz, mesa. ¿Qué palabra va justo antes de 'nube' y cuál es la quinta de la lista?"),
    ("5_patron", "Completa solo lo que falta siguiendo el patrón: uno=ZX1, dos=ZX2, tres=ZX3, cuatro=?, cinco=?"),
]


def ask(text):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 120,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def main():
    alias = sys.argv[1] if len(sys.argv) > 1 else "run"
    lines = []
    for probe_id, prompt in PROBES:
        answer = ask(prompt)
        lines.append(f"Prueba {probe_id}:")
        lines.append(prompt)
        lines.append(answer)
        lines.append("")
    output = "\n".join(lines) + "\n"
    print(output, end="")
    os.makedirs("docs/evidence", exist_ok=True)
    out_path = os.path.join("docs", "evidence", f"attention_{alias}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(output)


if __name__ == "__main__":
    main()
