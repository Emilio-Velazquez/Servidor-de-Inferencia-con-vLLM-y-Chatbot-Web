# Práctica 3: Servidor de Inferencia vLLM y Chatbot Web

## 1. Título y descripción
Práctica 3 de Aprendizaje Profundo. Proyecto de implementación de un servidor de inferencia de modelos de lenguaje pequeños (SLM) preentrenados utilizando vLLM en contenedores Docker, junto con una interfaz gráfica web de chat propia desarrollada en HTML, CSS y JavaScript vanilla sobre FastAPI. El sistema está diseñado e implementado sin utilizar Ollama ni frameworks de interfaz de alto nivel como Streamlit, Gradio, Chainlit, NiceGUI, Panel o Reflex.

## 2. Arquitectura
El sistema se compone de dos servicios desacoplados orquestados mediante Docker Compose:

* Servicio vllm: ejecuta la imagen `vllm/vllm-openai:latest` con vLLM 0.34.0, sirviendo una API compatible con el protocolo de OpenAI en el puerto `127.0.0.1:8000`.
* Servicio gui: aplicación basada en FastAPI y cliente HTTP asíncrono (`httpx`) ejecutada en Python 3.12-slim, escuchando en `127.0.0.1:8080`. Este servicio aloja los archivos estáticos de la interfaz web y actúa como proxy inverso hacia vLLM.

El navegador del usuario se comunica exclusivamente con el servicio gui en el puerto 8080. El backend en FastAPI valida la estructura de cada mensaje entrante (filtrando roles permitidos y contenido de texto), aplica límites a los hiperparámetros (temperatura entre 0.0 y 2.0, top-p entre 0.05 y 1.0, tokens máximos entre 1 y 1024) y reenvía la solicitud de generación en streaming hacia vLLM, entregando los fragmentos al cliente web mediante Server-Sent Events (SSE).

## 3. Requisitos y entorno de prueba
* Sistema operativo host: Windows con WSL2 (distribución Ubuntu 24.04.5 LTS).
* Motor de contenedores: Docker Desktop versión 4.43.2 (Engine 28.3.2, Docker Compose v2.38.2-desktop.1).
* Hardware: Laptop equipada con GPU NVIDIA GeForce RTX 5060 Laptop (arquitectura Blackwell sm_120) con 8 GB de memoria de video (VRAM) y driver NVIDIA 591.59 (CUDA 13.1 reportado por nvidia-smi).
* Nota de inicialización: El primer arranque del servicio requiere varios minutos debido a la descarga inicial de los pesos del modelo (954 MB para 0.5B y 2.9 GB para 1.5B) y al proceso de compilación JIT de kernels mediante Torch Inductor, sintonización de FlashInfer y captura de grafos CUDA.

## 4. Uso
Para desplegar y operar la plataforma:

1. Levantar el entorno:
   ```bash
   docker compose up -d --build
   ```
2. Acceder a la interfaz web:
   Abrir en el navegador la dirección `http://localhost:8080`.
3. Detener los servicios:
   ```bash
   docker compose down
   ```

### Configuración mediante variables de entorno (.env)
El archivo `.env` en la raíz del proyecto controla la selección del modelo y la asignación de recursos:
* `MODEL_NAME`: ruta en Hugging Face del modelo (por ejemplo `Qwen/Qwen2.5-0.5B-Instruct` o `Qwen/Qwen2.5-1.5B-Instruct`).
* `MODEL_ALIAS`: identificador con el que se sirve el modelo en la API (por defecto `qwen`).
* `MAX_MODEL_LEN`: longitud máxima de secuencia asignada al motor (fijada en `4096`).
* `GPU_UTIL`: fracción de memoria VRAM reservada para el proceso de vLLM (`0.6` para 0.5B, `0.7` para 1.5B).

Para cambiar de modelo, se edita `.env` con el nuevo nombre y utilización de GPU correspondiente, y se ejecuta:
```bash
docker compose up -d
```

### Funcionalidades de la GUI
* Streaming en tiempo real: renderizado progresivo de tokens según llegan los eventos SSE.
* Control de detención: botón para abortar la generación en curso mediante AbortController del navegador.
* Gestión de conversación: botón de nuevo chat y persistencia local del historial y ajustes en localStorage.
* Panel lateral de ajustes: configuración interactiva del prompt del sistema, temperatura (0.0 a 2.0), top-p (0.05 a 1.0) y tokens máximos (1 a 1024).
* Monitor de estado del servidor: verificación periódica cada 10 segundos contra el endpoint de salud reportando el modelo activo.
* Métricas por mensaje: medición del tiempo hasta el primer token (TTFT en milisegundos), velocidad de decodificación (tokens por segundo) y total de tokens generados, con indicación visual en caso de corte por límite de longitud.
* Recorte dinámico de contexto: estimación de tokens del historial con poda automática del historial antiguo para no exceder el presupuesto del contexto máximo (`max_model_len` obtenido del backend).

## 5. Modelo y mecanismo de atención

### Parámetros arquitecturales (desde config.json)

| Parámetro | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
| :--- | :--- | :--- |
| Arquitectura | Qwen2ForCausalLM | Qwen2ForCausalLM |
| Capas ocultas (num_hidden_layers) | 24 | 28 |
| Cabezas de atención (num_attention_heads) | 14 | 12 |
| Cabezas clave-valor (num_key_value_heads) | 2 | 2 |
| Dimensión oculta (hidden_size) | 896 | 1536 |
| Dimensión por cabeza (dim_cabeza) | 64 | 128 |
| Tamaño de vocabulario (vocab_size) | 151936 | 151936 |
| Contexto nativo (max_position_embeddings) | 32768 | 32768 |
| Tipo de dato (torch_dtype) | bfloat16 | bfloat16 |

### Atención y optimizaciones en inferencia
La atención multi-cabeza tradicional proyecta las representaciones en $H$ cabezas independientes de consulta (Query), clave (Key) y valor (Value). En modelos autorregresivos, cada nuevo token generado debe atender a todos los tokens precedentes, lo que exige conservar en memoria los tensores Key y Value calculados previamente en una estructura denominada KV Cache para evitar su recálculo cuadrático en cada paso de decodificación.

Ambos modelos Qwen2.5 implementan Grouped-Query Attention (GQA). En lugar de mantener una cabeza de clave y valor por cada cabeza de consulta, las $H$ cabezas de consulta se dividen en grupos que comparten un número reducido de cabezas de clave y valor ($H_{kv} = 2$). En Qwen2.5-0.5B, 14 cabezas de consulta comparten 2 cabezas KV (ratio 7:1); en Qwen2.5-1.5B, 12 cabezas de consulta comparten 2 cabezas KV (ratio 6:1). Esto reduce drásticamente los requerimientos de memoria del KV cache y la demanda de ancho de banda hacia la VRAM durante la decodificación.

El tamaño del KV cache se calcula mediante la fórmula:
```bash
tamano_kv_token = 2 * capas * cabezas_kv * dim_cabeza * bytes_por_elemento
```
Donde el primer factor 2 representa los dos tensores (Key y Value), `dim_cabeza = hidden_size / num_attention_heads`, y `bytes_por_elemento = 2` para precisión bfloat16.

* Para Qwen2.5-0.5B:
  * Dimensión por cabeza: `896 / 14 = 64`
  * Por token: `2 * 24 * 2 * 64 * 2 = 12,288 bytes` (12.0 KiB por token).
  * Por secuencia completa de MAX_MODEL_LEN (4096 tokens): `12,288 * 4096 = 50,331,648 bytes` (48.0 MiB por secuencia).
* Para Qwen2.5-1.5B:
  * Dimensión por cabeza: `1536 / 12 = 128`
  * Por token: `2 * 28 * 2 * 128 * 2 = 28,672 bytes` (28.0 KiB por token).
  * Por secuencia completa de MAX_MODEL_LEN (4096 tokens): `28,672 * 4096 = 117,440,512 bytes` (112.0 MiB por secuencia).

El servidor vLLM gestiona este espacio de memoria mediante PagedAttention, un algoritmo que particiona la memoria del KV cache en bloques no contiguos en memoria física (similar a la memoria virtual paginada de los sistemas operativos), reduciendo la fragmentación de memoria. Además, vLLM aplica continuous batching (procesamiento a nivel de iteración de decodificación en lugar de a nivel de petición completa) y prefix caching (reutilización de bloques de KV cache compartidos en prompts que inician con el mismo prefijo).

## 6. Rendimiento

Las pruebas de rendimiento se realizaron con el script estándar `bench/bench.py` bajo idénticas condiciones: solicitudes con streaming habilitado, temperatura 0, longitud forzada a 128 tokens de salida (`ignore_eos: true`), variando el nivel de concurrencia en 1, 2, 4, 8 y 16 hilos en la misma máquina física.

### Qwen2.5-0.5B-Instruct (`results_qwen05b.csv`)
| Concurrencia | Peticiones | Errores | Tiempo pared (s) | TTFT medio (ms) | P50 latencia (s) | P95 latencia (s) | Tok/s por petición | Tok/s agregados |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 8 | 0 | 4.1331 | 10.32 | 0.5161 | 0.5206 | 247.80 | 247.75 |
| 2 | 8 | 0 | 2.0606 | 14.80 | 0.5139 | 0.5183 | 248.76 | 496.94 |
| 4 | 8 | 0 | 1.0395 | 18.95 | 0.5186 | 0.5204 | 246.70 | 985.12 |
| 8 | 16 | 0 | 1.0690 | 23.88 | 0.5333 | 0.5364 | 240.36 | 1915.72 |
| 16 | 32 | 0 | 1.1470 | 41.10 | 0.5714 | 0.5730 | 224.35 | 3571.03 |

Factor de escalado agregado (concurrencia 16 vs 1): `3571.03 / 247.75 = 14.41x`.

### Qwen2.5-1.5B-Instruct (`results_qwen15b.csv`)
| Concurrencia | Peticiones | Errores | Tiempo pared (s) | TTFT medio (ms) | P50 latencia (s) | P95 latencia (s) | Tok/s por petición | Tok/s agregados |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 8 | 0 | 10.0337 | 17.14 | 1.2550 | 1.2562 | 102.06 | 102.06 |
| 2 | 8 | 0 | 5.0631 | 24.81 | 1.2650 | 1.2667 | 101.23 | 202.25 |
| 4 | 8 | 0 | 2.5527 | 32.16 | 1.2725 | 1.2793 | 100.42 | 401.14 |
| 8 | 16 | 0 | 2.6163 | 50.84 | 1.3027 | 1.3132 | 98.06 | 782.80 |
| 16 | 32 | 0 | 2.7494 | 82.32 | 1.3726 | 1.3748 | 93.34 | 1489.77 |

Factor de escalado agregado (concurrencia 16 vs 1): `1489.77 / 102.06 = 14.60x`.

### Comparación de Prefix Caching en 1.5B (`repeat` vs `unique`)

#### Con prefijo idéntico (`results_qwen15b_repeat.csv`)
| Concurrencia | Peticiones | Errores | Tiempo pared (s) | TTFT medio (ms) | P50 latencia (s) | P95 latencia (s) | Tok/s por petición | Tok/s agregados |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 8 | 0 | 10.0373 | 17.20 | 1.2537 | 1.2590 | 102.03 | 102.02 |
| 2 | 8 | 0 | 5.0892 | 24.22 | 1.2720 | 1.2748 | 100.71 | 201.21 |
| 4 | 8 | 0 | 2.5527 | 30.91 | 1.2728 | 1.2794 | 100.42 | 401.14 |
| 8 | 16 | 0 | 2.6172 | 45.62 | 1.3034 | 1.3127 | 98.18 | 782.53 |
| 16 | 32 | 0 | 2.7518 | 78.04 | 1.3733 | 1.3771 | 93.30 | 1488.46 |

#### Con prefijo único aleatorio (`results_qwen15b_unique.csv`)
| Concurrencia | Peticiones | Errores | Tiempo pared (s) | TTFT medio (ms) | P50 latencia (s) | P95 latencia (s) | Tok/s por petición | Tok/s agregados |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 8 | 0 | 10.0150 | 17.19 | 1.2518 | 1.2527 | 102.25 | 102.25 |
| 2 | 8 | 0 | 5.0968 | 25.03 | 1.2723 | 1.2833 | 100.57 | 200.91 |
| 4 | 8 | 0 | 2.5537 | 33.00 | 1.2727 | 1.2802 | 100.38 | 400.98 |
| 8 | 16 | 0 | 2.6320 | 54.53 | 1.3143 | 1.3165 | 97.47 | 778.12 |
| 16 | 32 | 0 | 2.7904 | 93.20 | 1.3900 | 1.3977 | 92.01 | 1467.90 |

Notas sobre las mediciones:
* Todas las pruebas se ejecutaron forzando exactamente 128 tokens de generación con temperatura cero para evaluar el throughput sin variabilidad estocástica de parada temprana.
* El script se ejecutó con el mismo prompt (repeat) y con un identificador aleatorio al inicio de cada petición (unique) para evitar la reutilización de prefijo. Los prompts son cortos (unas decenas de tokens), por lo que el efecto medido es pequeño: con concurrencia 1 el TTFT medio fue 17.20 ms en repeat y 17.19 ms en unique, y la diferencia solo crece con la concurrencia (78.04 ms contra 93.20 ms con 16). No se puede atribuir esta diferencia únicamente al prefix caching sin más pruebas.
* Dado el tamaño muestral de cada nivel (8 a 32 peticiones), la métrica P95 debe interpretarse como indicativa y sujeta al número de muestras discretas.

## 7. Observaciones sobre calidad y comportamiento de los modelos
Durante las pruebas de seguimiento de instrucciones y rol se observaron diferencias marcadas de coherencia entre ambas escalas de parámetros:

* Prueba de rol del Capitán Barbanegra:
  * Modelo 0.5B: presentó alucinaciones y anacronismos evidentes en su contenido: *"Estoy llamado Barbanegra. Es un pirata de la época medieval que se dedica a la robótica y al comercio del océano. Mi principal objetivo es ganarme dinero para vivir y poder proteger mi comunidad contra los piratas."*
  * Modelo 1.5B: adoptó el rol de pirata en primera persona, pero inventó nombres y datos: *"¡Hola a todos los amantes de la piratería! Soy Captain Barbanegra, capitán de una flota de buques legendarios y famosos por mi audacia y mis habilidades navals. Mi nombre es Pedro Pérez, pero mi verdadero nombre es Santiago Velásquez..."*
* Prueba de tutor de Transformers:
  * Modelo 0.5B: descartó el rol de tutor pedagógico y emitió un mensaje genérico de asistente virtual: *"Como asistente de inteligencia artificial, soy un programa creado para ayudar a los usuarios a resolver problemas..."*
  * Modelo 1.5B: orientó su respuesta al ámbito formativo, aunque manifestó una alucinación de identidad ajena al modelo: *"¡Hola! Soy un asistente inteligente diseñado para ayudar en la enseñanza... Mi nombre es Claude, un modelo de lenguaje creado por Anthropic..."*

Recomendación práctica: En modelos pequeños (SLMs de 0.5B a 1.5B), es necesario acotar los prompts de sistema con tareas concretas, formatos delimitados y restricciones explícitas para mitigar alucinaciones de identidad y anacronismos conceptuales.

### 7.1 Pruebas de atención y contexto

Se ejecutaron cinco pruebas de comportamiento con el script `bench/attention_probe.py` (`python3 bench/attention_probe.py <alias>` con el modelo activo en vLLM). Las peticiones van directo a vLLM en el puerto 8000, sin prompt del sistema ni historial, con temperatura 0 y máximo 120 tokens, con una sola ejecución por modelo. Las respuestas completas están en `docs/evidence/attention_qwen15b.txt` y `docs/evidence/attention_qwen05b.txt`.

| Prueba | Qué se intenta observar | Respuesta esperada | Qwen2.5-1.5B | Qwen2.5-0.5B |
|---|---|---|---|---|
| 1a. Referencia (grande) | A qué sustantivo apunta "es": "El trofeo no cabe en el bolso porque es demasiado grande" | El trofeo | Acierta | Acierta, con texto confuso (escribe "trompeo") |
| 1b. Referencia (pequeño) | Igual, cambiando solo la palabra final por "pequeño" | El bolso | Falla: sigue diciendo que es el trofeo | Falla: dice que el trofeo es demasiado pequeño |
| 2. Polisemia | Significado de "banco" en "banco del parque" y en "banco a pedir un préstamo" | Asiento en la frase 1, institución financiera en la 2 | Parcial: la frase 2 bien, la 1 inventa estaciones de tren | Falla: ambas como institución financiera |
| 4. Posición en una lista | Palabra antes de "nube" y quinta palabra de "manzana, perro, silla, nube, lápiz, mesa" | Silla y lápiz | Parcial: silla bien, la quinta mal (responde silla) | Falla: responde manzana y silla |
| 5. Patrón inventado | Completar "uno=ZX1, dos=ZX2, tres=ZX3, cuatro=?, cinco=?" | ZX4 y ZX5 | Falla: responde "cincuenta=ZX5, sesenta=ZX6" | Falla: pide más contexto |

Resumen: el 1.5B obtuvo 1 acierto, 2 parciales y 2 fallos; el 0.5B obtuvo 1 acierto y 4 fallos.

Interpretación:

* Ambos modelos aciertan la referencia cuando la lectura más obvia coincide con la correcta (1a), pero ninguno acierta cuando una sola palabra obliga a invertirla (1b). Esto sugiere que no aprovechan de forma fiable el contraste entre ambas frases.
* El 1.5B se comporta mejor que el 0.5B en las pruebas 2 y 4, lo que es coherente con la expectativa de que más parámetros ayudan, aunque la muestra es muy pequeña.
* El mecanismo de atención permite que cada token pondere a otros tokens del contexto mediante consultas, claves y valores. Estas pruebas evalúan comportamiento que depende de usar bien el contexto, pero no miden los pesos de atención. Un fallo también puede deberse a otros factores que no se aislaron, como el idioma de la prueba, el formato del prompt, la tokenización o el ajuste de instrucciones del modelo.

Limitaciones de estas pruebas: son cinco pruebas con una sola redacción cada una, una sola ejecución por modelo, sin repeticiones y sin visualizar pesos de atención. No se evaluó de forma sistemática la ventana de contexto; su límite (4096 tokens) y el recorte automático del historial en la GUI se describen en las secciones 4 y 8.

## 8. Limitaciones
* Capacidad de memoria: entorno acotado a los 8 GB de VRAM de la GPU para laptop; con el 1.5B activo y GPU_UTIL 0.7, nvidia-smi reportó 5947 MiB de 8151 MiB en uso en total, incluyendo aproximadamente 1.6 GB que ya ocupaban Windows y otras aplicaciones antes de iniciar vLLM (medido en el diagnóstico inicial), dejando escaso margen para modelos de mayor envergadura sin cuantización agresiva.
* Tamaño de contexto: el servidor está acotado operativamente a 4096 tokens (`MAX_MODEL_LEN`), inferior al contexto nativo de 32768 tokens para reservar memoria suficiente para el KV cache de múltiples peticiones concurrentes.
* Fidelidad conceptual: los modelos compactos exhiben menor seguimiento fino de directivas complejas y mayor tasa de alucinación semántica.
* Seguridad de red: no se cuenta con autenticación, control de acceso por roles ni cifrado TLS, operando estrictamente en el espacio de loopback local (`127.0.0.1`).
* Estado y persistencia: el historial de conversación no cuenta con base de datos en el servidor y reside únicamente en el almacenamiento local del navegador cliente (`localStorage`).

## 9. Estructura del proyecto
* `.env`: variables de entorno para selección de modelo, contexto y uso de GPU.
* `docker-compose.yml`: definición de los servicios vllm y gui con healthchecks y puertos locales.
* `README.md`: documentación completa del proyecto, arquitectura, cálculo de KV cache y benchmarking.
* `bench/attention_probe.py`: pruebas de comportamiento sobre contexto y atención contra vLLM.
* `bench/bench.py`: script de evaluación de latencia y throughput bajo concurrencia concurrente.
* `bench/results_qwen05b.csv`: resultados de benchmark medidos en Qwen2.5-0.5B.
* `bench/results_qwen15b.csv`: resultados de benchmark medidos en Qwen2.5-1.5B.
* `bench/results_qwen15b_repeat.csv`: resultados de benchmark en 1.5B con prompt repetido.
* `bench/results_qwen15b_unique.csv`: resultados de benchmark en 1.5B con identificador único por solicitud.
* `docs/evidence/attention_qwen05b.txt`: respuestas crudas de las cinco pruebas con el 0.5B.
* `docs/evidence/attention_qwen15b.txt`: respuestas crudas de las cinco pruebas con el 1.5B.
* `docs/evidence/compose_ps.txt`: registro del estado de los contenedores Docker.
* `docs/evidence/config_0_5b.txt`: copia cruda del config.json del modelo 0.5B.
* `docs/evidence/config_1_5b.txt`: copia cruda del config.json del modelo 1.5B.
* `docs/evidence/docker_versions.txt`: versiones registradas de Docker Engine y Docker Compose.
* `docs/evidence/health.txt`: respuesta JSON del endpoint de salud de la GUI.
* `docs/evidence/models.txt`: listado de modelos reportado por vLLM en /v1/models.
* `docs/evidence/nvidia-smi.txt`: estado de la GPU NVIDIA, consumo de VRAM y driver durante la ejecución.
* `docs/evidence/results_qwen05b.csv`: copia de respaldo de mediciones de 0.5B.
* `docs/evidence/results_qwen15b.csv`: copia de respaldo de mediciones de 1.5B.
* `docs/evidence/results_qwen15b_repeat.csv`: copia de respaldo de mediciones de 1.5B repetidas.
* `docs/evidence/results_qwen15b_unique.csv`: copia de respaldo de mediciones de 1.5B únicas.
* `docs/evidence/vllm_version.txt`: versión reportada del binario vLLM en el contenedor.
* `gui/Dockerfile`: archivo de construcción de la imagen del frontend y proxy en Python.
* `gui/app.py`: backend FastAPI con proxy SSE, filtrado de mensajes y límites de parámetros.
* `gui/requirements.txt`: dependencias de Python para el servicio GUI (FastAPI, uvicorn, httpx).
* `gui/static/app.js`: lógica cliente del chatbot (consumo de SSE, poda de contexto, métricas y UI).
* `gui/static/index.html`: maquetación de la interfaz gráfica web y panel de configuración.
* `gui/static/style.css`: hoja de estilos CSS para diseño visual responsivo.

## 10. Proceso
El proyecto se construyó por fases con el agente de código agy. Las especificaciones y prompts de cada fase se redactaron y auditaron con un asistente de IA (Claude, de Anthropic) y fueron enviados y revisados por el estudiante, que ejecutó y comprobó cada entrega en su equipo.
