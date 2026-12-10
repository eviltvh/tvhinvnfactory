# tvhinvnfactory: fábrica local de novelas visuales

Tubería 100% local que produce novelas visuales completas en Ren'Py, pensada para una RTX 4060 Ti de 16 GB.
Roles: Scout → Director General → Director de Historia + Director de Imagen → Artistas + Coders → Tester por capítulo.
Diseño completo: documento "Fábrica local de novelas visuales: diseño v1".

## Estado: Fase 1 (esqueleto sin IA)

Ya está:

- **Esquemas** (`factory/schemas.py`) de todos los archivos que se pasan los roles: tema, biblia, estructura, especificación de arte, manifest de imágenes y capítulos.
- **Compilador** (`factory/compiler.py`) de capítulos JSON a `.rpy`. Las imágenes que aún no existen se dibujan como relleno, así el juego siempre se puede jugar.
- **Código propio sin límites**: `custom/rpy/` (tu Ren'Py a mano), `custom/catalog.yaml` (funciones que el Coder puede usar), beats `{"rpy": ...}` y bloques `# factory: keep`.
- **Tester** (`factory/tester.py`): chequeo de referencias, simulación de todas las rutas, `lint` de Ren'Py y testcases generados por cada rama.
- **Novela de prueba** en `examples/demo` (2 capítulos, 2 personajes, menús, afinidad, un minijuego propio).

Todavía no hay IA: eso es la Fase 2 (texto) y la Fase 3 (imágenes).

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
