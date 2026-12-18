# tvhinvnfactory: fábrica local de novelas visuales

Tubería 100% local que produce novelas visuales completas en Ren'Py, pensada para una RTX 4060 Ti de 16 GB.
Roles: Scout → Director General → Director de Historia + Director de Imagen → Artistas + Coders → Tester por capítulo.
Diseño completo: documento "Fábrica local de novelas visuales: diseño v1".

## Estado: Fases 1-3 (la fábrica corre de punta a punta)

- **Agentes de texto** (`factory/agentes.py`): Scout, Director General, Director de Historia, Director de Imagen, Coder (una escena por llamada) y Cronista, con Ollama. Cada respuesta se valida (esquema + ids que existen) y si falla se reintenta con los errores exactos.
- **Artistas** (`factory/artistas.py`): ComfyUI con Illustrious XL sin workflow guardado. Hoja de referencia por personaje, el resto de expresiones por imagen a imagen desde esa referencia, fondos y CGs. Sprites recortados a PNG transparente y todo ajustado al tamaño del juego.
- **Orquestador** (`factory/orquestador.py`): `nueva` + `correr`, con puntos de aprobación en la terminal o en Telegram, y retoma si se para.
- Compilador, Tester, pipeline con estado, gestión de contexto y bot de Telegram como antes.

## Panel web (lo más fácil)

```bash
pynvl -m factory panel                 # abre http://127.0.0.1:8765 en tu navegador
bash scripts/acceso_directo.sh         # opcional: «Fábrica de novelas» en el menú de aplicaciones
```

- **Nueva novela**: escribe tu idea (o déjala vacía), elige capítulos y cuánto quieres intervenir:
  *Solo elijo la idea* (recomendado), *Quiero revisarlo todo* o *Sorpréndeme* (todo automático).
- **Elegir la idea**: las 3 propuestas salen como tarjetas; "Elegir esta" (con nota opcional) o "pedir otras".
- **Revisar** historia, personajes (con sus imágenes; "Rehacer" con rasgos nuevos) y cada capítulo (texto + "Jugarlo ahora").
- **Progreso**: barra, etapas (Idea, Historia, Arte, Capítulo N, Final), registro en vivo, Pausa / Parar / Continuar / Jugar.
- Si un paso falla 3 veces, el panel te muestra el error con "Reintentar con esto" o "Saltar este paso".

La fábrica corre como proceso aparte (`correr --esperar [--semi|--auto]`): cerrar el navegador o el panel no la para,
y si la arrancaste en la terminal el panel también la ve. Solo escucha en tu PC (127.0.0.1). Las novelas van a `projects/`.

## Tu primera novela por terminal (beta de muestra)

```bash
pynvl -m factory nueva  projects/beta --idea "tu idea en una frase" --capitulos 2
pynvl -m factory correr projects/beta            # te pregunta en la terminal en cada aprobación
pynvl -m factory correr projects/beta --esperar  # o: espera tus aprobaciones de Telegram/panel (combinable con --semi o --auto)
pynvl -m factory correr projects/beta --semi     # o: tú eliges la idea y el resto se aprueba solo
pynvl -m factory correr projects/beta --auto     # o: aprueba todo solo
pynvl -m factory estado projects/beta
~/ai/renpy-8.5.3-sdk/renpy.sh projects/beta      # jugarla
```

Aprobaciones: idea (número de propuesta + nota), biblia y estructura, aspecto de los personajes y cada capítulo. `c <nota>` pide cambios. Si un paso falla 3 veces la fábrica te pregunta: tu respuesta va al siguiente intento, o `saltar`.

Qué mirar para encontrar puntos débiles: `state/fabrica.log` (todo lo que pasó), `reports/resumen_beta.md` (tiempos, reintentos y errores por rol), `state/metricas.jsonl` y `state/metricas_arte.jsonl` (una línea por llamada/imagen), `state/llm/<paso>__<n>.txt` (prompt y respuesta exactos) y `reports/test_report_*.json`.

## Instalación en Arch Linux (Fase 0)

```bash
git clone https://github.com/eviltvh/tvhinvnfactory && cd tvhinvnfactory
bash scripts/instalar_arch.sh        # pregunta antes de cada paso; --si para aceptar todo
pynvl -m factory doctor examples/demo
```

El script necesita el driver de NVIDIA ya funcionando (`nvidia-smi`). Instala `ollama-cuda` (sin servicio: la fábrica lo arranca cuando lo necesita), ComfyUI en `~/ai/ComfyUI` (Python 3.12 con `uv` y PyTorch CUDA 12.8), el SDK de Ren'Py 8.5.3 en `~/ai/` (su ruta queda en `.env`), el entorno de la fábrica y los modelos de texto de `modelos.toml`. El checkpoint de imagen (Illustrious XL) se descarga a mano en `~/ai/ComfyUI/models/checkpoints`. `factory doctor` comprueba GPU y VRAM, Ren'Py, Ollama con sus modelos y ComfyUI con sus checkpoints.

## pynvl

`pynvl` es el Python del entorno de la fábrica sin activar el venv (el script de Arch lo enlaza en `~/.local/bin`):

```bash
pynvl archivo.py
pynvl -m pip install paquete
pynvl -m factory doctor examples/demo
```

Usa `$PYNVL_VENV` si lo defines; si no, el primer `.venv` desde la carpeta actual hacia arriba; si no, el `.venv` del repo.

## Ollama y ComfyUI bajo demanda

No hace falta `ollama serve` ni el servicio de systemd. Cuando la fábrica necesita un modelo de texto (`factory/llm.py`, `factory modelos ... verificar`, `factory doctor`), comprueba si Ollama responde y, si no, lo arranca en segundo plano (`factory/ollama_runtime.py`, log en `~/.cache/tvhinvnfactory/ollama.log`). Si lo arrancó ella, lo apaga al terminar; si ya estaba corriendo, no lo toca. Se controla con `ollama_auto` y `ollama_parar_al_salir` en `modelos.toml`.

ComfyUI funciona igual (`factory/comfyui_runtime.py`): se arranca desde `comfyui_dir` (o con `comfyui_comando` si defines uno), espera hasta 3 minutos a que cargue y se apaga al terminar si lo arrancó la fábrica. `free_vram()` le pide que suelte los modelos de la VRAM sin apagarlo. Opciones: `comfyui_dir`, `comfyui_comando`, `comfyui_auto`, `comfyui_parar_al_salir`. Los dos usan `factory/servicio.py`; los logs van a `~/.cache/tvhinvnfactory/`.

## Uso

```bash
pip install -e ".[dev]"
python -m factory check   examples/demo     # solo referencias
python -m factory compile examples/demo     # genera examples/demo/game/
python -m factory test    examples/demo     # Tester completo (necesita el SDK de Ren'Py para lint y testcases)
python -m factory test    examples/demo --chapter 2
python -m factory catalog examples/demo     # catálogo de funciones tal como lo ve el Coder
python -m pytest
```

Para que el Tester use Ren'Py, edita `examples/demo/proyecto.toml` (o usa variables de entorno):

```toml
[renpy]
sdk = "C:/renpy-8.5.0-sdk"                 # carpeta del SDK
template = "C:/renpy-projects/plantilla"   # proyecto vacío creado con el launcher (aporta gui/ y screens.rpy)
```

## Estructura de una novela

```
<novela>/
  proyecto.toml
  plan/bible.json            # Director General: premisa, variables de juego, finales
  plan/art_spec.json         # Director de Imagen: personajes (trajes, expresiones), lugares, CGs
  plan/chapters/chapter_N.json   # Coders
  assets/manifest.json       # Artistas: qué imagen está en qué archivo
  custom/catalog.yaml        # tus funciones, descritas para el Coder
  custom/rpy/*.rpy           # tu Ren'Py a mano (la fábrica nunca lo modifica)
  game/                      # proyecto Ren'Py generado
  reports/                   # informes del Tester (JSON)
```

## Formato de un capítulo

Cada escena es un `label` y una lista de *beats*. Cada beat tiene exactamente una de estas claves:

| Beat | Ejemplo | Ren'Py generado |
|---|---|---|
| `scene` | `{"scene": "muelle_niebla", "transition": "fade"}` | `scene bg muelle_niebla with fade` |
| `cg` | `{"cg": "puerta_abierta"}` | `scene cg puerta_abierta` |
| `show` | `{"show": "mira", "expr": "feliz", "at": "right"}` | `show mira casual feliz at right` |
| `hide` | `{"hide": "mira"}` | `hide mira` |
| `say` | `{"say": "mira", "expr": "triste", "text": "..."}` (`"narrator"` para el narrador) | `mira "..."` |
| `menu` | `{"menu": [{"text": "Disculparse", "add": {"afinidad_mira": 1}, "jump": "x"}]}` | `menu:` con sus opciones |
| `set` / `add` | `{"add": {"afinidad_mira": 1}}` | `$ afinidad_mira += 1` |
| `if` | `{"if": "afinidad_mira >= 1", "then": [...], "else": [...]}` | `if ...:` |
| `jump` | `{"jump": "ch2_sola"}` | `jump ch2_sola` |
| `call` | `{"call": "minijuego_cerradura", "args": {"dificultad": 2}, "si_falla": "ch2_fallo"}` | `call minijuego_cerradura(dificultad=2)` + salto si devuelve False |
| `music` | `{"music": "calma"}` / `{"music": "stop"}` | `play music "audio/calma.ogg"` |
| `pause` | `{"pause": 1.5}` | `pause 1.5` |
| `rpy` | `{"rpy": "$ renpy.notify('Pista')"}` | el código tal cual |
| `end` | `{"end": true}` | va a la pantalla de FIN |

Si una escena no termina en `jump`/`end`, sigue a la siguiente escena (o al siguiente capítulo).

## Tu propio código Ren'Py

1. Escribe lo que quieras en `custom/rpy/` (screens, minijuegos, sistemas). Se copia a `game/custom/`.
2. Descríbelo en `custom/catalog.yaml` para que el Coder lo pueda usar con `call`. El chequeo valida nombre y parámetros.
3. Durante los testcases `factory_testing` vale `True`: haz que tus minijuegos devuelvan `True` al instante en ese caso (mira `examples/demo/custom/rpy/minijuego_cerradura.rpy`).
4. Si editas un `.rpy` generado, rodea tu cambio con `# factory: keep <nombre>` y `# factory: end <nombre>` dentro del label; se conserva al regenerar. Si la primera línea del archivo es `# factory: keep-file`, la fábrica no vuelve a tocar ese archivo.

## Estilo de pies por personaje

Cada personaje de `plan/art_spec.json` tiene `"pies": "humanoide"` o `"animal"` (y opcional `"especie"`, p. ej. `"cat"`). El Director de Imagen recibe la ayuda de tags correspondiente (`anthro feet, five toes, human-like feet` / `paw pads, animal paws, <especie> paws`).

En el juego hay una sola preferencia global (`persistent.factory_pies`) en Opciones → Pies: *Según personaje* (usa art_spec.json), *Humanoides* o *Animales*. Cada sprite lleva encima `image pies_<id>`, que elige entre `pies_<id> animal` y `pies_<id> humanoide`. Mientras no haya arte, son dibujos de relleno (pata con almohadillas / pie de cinco dedos). El selector se añade solo a `screen preferences` de `game/screens.rpy` (hace falta la plantilla de Ren'Py: un proyecto vacío creado con el launcher en `~/ai/renpy-projects/plantilla`, o `[renpy] template` en proyecto.toml).

## Gestión automática de contexto (`factory/context.py`)

Los modelos locales tienen ventanas de 8-32K tokens. Para que ningún agente se sature ni pierda el hilo:

- **Una escena por llamada.** El Coder nunca escribe un capítulo entero; `factory/assemble.py` monta las escenas.
- **Memoria de la historia** (`state/memory.json`): hechos canónicos con importancia (los de importancia 3 nunca se olvidan), hilos abiertos, estado de cada personaje y resumen por capítulo con sus últimas líneas. Tras cada capítulo aprobado, el Cronista devuelve un `MemoryUpdate` que se valida y se fusiona.
- **Resúmenes por niveles:** el capítulo anterior entra con resumen completo y últimas líneas; los anteriores, con una frase; todo lo demás, en el resumen global.
- **Constructor con presupuesto:** cada sección del prompt tiene prioridad y versión corta. Con la ventana del modelo (`num_ctx` menos lo reservado para la respuesta y un 10% de margen), primero acorta, luego quita, y al final recupera lo que quepa. La tarea y el formato nunca se quitan; si ni eso cabe, lanza `ContextOverflow` y el pipeline parte la tarea.
- **Calibración:** la estimación de tokens se ajusta con los conteos reales que devuelve Ollama.
- **Ficha de tarea:** cada llamada dice objetivo, de dónde viene, para qué se usará, criterios de aceptación y los errores del intento anterior. Si falta información, el agente devuelve `{"bloqueado": ..., "necesito": [...]}` en vez de inventar.

## Pipeline con estado (`factory/pipeline.py`)

`state/pipeline.json` guarda cada paso (rol, dependencias, uso de GPU, intentos, errores) y se escribe de forma atómica. La fábrica siempre sabe el siguiente paso, elige primero los que usan el modelo ya cargado para cambiar de modelo lo menos posible, y cuando algo falla sigue esta política:

1. Reintentar con los errores exactos (2 veces).
2. Partir la tarea si se puede.
3. Si el agente está bloqueado, preguntar al director de su área.
4. Escalar a ti (Telegram/panel) con la pregunta concreta, sin parar lo que no depende de ese paso.

`Pipeline.report()` da el resumen para el botón "¿cómo va?".

## Cambiar de modelo (`modelos.toml`)

`modelos.toml` (en la raíz, o uno propio en la carpeta de la novela) lista los modelos de texto (Ollama) y de imagen (ComfyUI), qué modelo usa cada rol y perfiles. Cambios rápidos sin editar nada:

```bash
python -m factory modelos examples/demo                    # qué usa cada rol
python -m factory modelos examples/demo usar coder qwen3   # un rol
python -m factory modelos examples/demo usar todos ligero  # todos los roles de texto
python -m factory modelos examples/demo usar fondos illustrious
python -m factory modelos examples/demo perfil rapido
python -m factory modelos examples/demo reset              # vuelve a modelos.toml
python -m factory modelos examples/demo verificar          # ¿están instalados en Ollama y ComfyUI?
```

Los cambios rápidos se guardan en `state/modelos_activos.json` y se aplican desde el siguiente paso. La ventana de contexto de cada modelo (`num_ctx`, `reserva_salida`) alimenta el gestor de contexto, así que cambiar a un modelo con menos contexto ajusta solo el tamaño de los prompts.

## Modelos por API compatible con OpenAI

Cualquier modelo de texto puede ir por una API compatible con OpenAI (`/v1/chat/completions`) en vez de Ollama:
un proveedor en la nube para probar modelos grandes, o un servidor local (LM Studio, `llama-server`,
`mlx_lm.server`, vLLM). En `modelos.toml`:

```toml
[api.nube]
url = "https://tu-proveedor/v1"
clave_env = "FACTORY_API_KEY"      # o en secretos.toml: [api.nube] clave = "..."

[llm.qwen4moe]
nombre = "qwen/qwen4-35b-a3b-uncensored"
api = "nube"
```

```bash
pynvl -m factory api listar nube --buscar magnum     # qué modelos tiene el proveedor
pynvl -m factory api probar magnum24 qwen4moe        # prueba corta: JSON válido, segundos, tok/s
pynvl -m factory modelos projects/beta perfil api_50gb
pynvl -m factory modelos projects/beta reset         # vuelve a Ollama
```

Si el servidor no acepta `response_format` con esquema, la fábrica pasa sola a `json_object` y luego a
validar el JSON del texto. Los pasos de texto que van por API no descargan ComfyUI de la GPU.

## Bot de Telegram (`factory/telegram_bot.py`)

1. Crea un bot con @BotFather y copia el token.
2. Crea `secretos.toml` en la carpeta de la novela (está en `.gitignore`):
   ```toml
   [telegram]
   token = "123456:ABC..."
   chats = []
   ```
3. `python -m factory telegram examples/demo` y escríbele `/start`: te responde con tu chat id. Ponlo en `chats` y reinicia. Los chats que no están en la lista no pueden controlar nada.

Te avisa solo cuando la fábrica te necesita (un punto de aprobación con botones Aprobar / Pedir cambios, o un agente bloqueado con su pregunta) y acepta: `/estado`, `/pendientes`, `/aprobar`, `/cambios`, `/responder`, `/galeria [filtro]`, `/informe`, `/pausa`, `/reanudar`, `/modelos`, `/usar <rol> <modelo>`, `/perfil`, `/reset_modelos`.

El bot no escribe el estado de la fábrica: deja órdenes en `state/inbox.jsonl` y la fábrica las aplica al empezar cada paso (`factory/control.py`), así nunca se pisan. Tus notas se guardan en `state/feedback.jsonl` para que los directores aprendan tus gustos. Solo usa la biblioteca estándar de Python.

## Sin verificar todavía

- Los testcases usan la sintaxis de pruebas automáticas de la documentación de Ren'Py 8.6 (`testsuite`, `testcase`, `advance until`, `click`). Hay que confirmarlo con tu SDK en la Fase 0.
- El bot no se ha probado contra Telegram real (sí con un servidor local y tests); el workflow `workflows/sdxl_basico.json` aún no existe (Fase 3).
- `lint --error-code` y la forma de llamar a Ren'Py en Windows (`lib/py3-windows-x86_64/python.exe renpy.py`) están sacados de la documentación, no probados.
