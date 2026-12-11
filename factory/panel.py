"""Panel web local: la fábrica sin memorizar comandos.

    pynvl -m factory panel          # abre http://127.0.0.1:8765 en el navegador

Desde el panel: crear una novela (idea, capítulos y cuánto quieres intervenir), ver las
3 ideas del Scout como tarjetas y elegir una, aprobar o pedir cambios en cada etapa,
ver a los personajes, seguir el progreso, pausar/parar y jugar lo que ya está hecho.

Cómo encaja con lo demás: el panel NO corre la fábrica dentro de sí. La arranca como un
proceso aparte (`factory correr <novela> --esperar [--semi|--auto]`) y le habla por el
mismo buzón que Telegram (`state/inbox.jsonl`, ver control.py). Por eso:
- si cierras el navegador o el panel, la fábrica sigue trabajando;
- si la arrancaste desde la terminal, el panel también la ve y puede contestarle.

Solo escucha en 127.0.0.1 (tu PC). Sin dependencias nuevas: http.server de Python.
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from .control import is_paused, send_command
from .pipeline import Pipeline, Step
from .project import REPO_ROOT, repo_env

HTML = Path(__file__).with_name("panel.html")
MODOS = {
    "semi": "Solo eliges la idea; el resto se aprueba solo",
    "manual": "Revisas cada etapa (idea, historia, personajes y cada capítulo)",
    "auto": "Todo automático, sin preguntarte nada",
}
NOMBRE_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,48}$")
IMAGENES = {".png", ".jpg", ".jpeg", ".webp"}


# ------------------------------------------------------------------ textos para personas

def nombre_paso(sid: str) -> str:
    fijos = {
        "scout": "Buscar 3 ideas", "gate_idea": "Tú eliges la idea",
        "biblia": "Escribir la biblia (mundo y personajes)", "estructura": "Planear los capítulos",
        "gate_estructura": "Tú revisas la historia", "art_spec": "Planear el arte",
        "presupuesto": "Contar las imágenes", "hojas_referencia": "Dibujar a los personajes",
        "gate_aspecto": "Tú revisas a los personajes", "arte": "Dibujar expresiones, fondos y escenas",
        "arte_pendiente": "Dibujar lo que falte", "build_final": "Prueba final de la novela",
    }
    if sid in fijos:
        return fijos[sid]
    m = re.match(r"cap(\d+)_(escena_(.+)|montaje|tester|gate|cronista)$", sid)
    if not m:
        return sid
    n, parte = m.group(1), m.group(2)
    if m.group(3):
        return f"Escribir la escena «{m.group(3)}»"
    return {"montaje": f"Montar el capítulo {n}", "tester": f"Probar el capítulo {n}",
            "gate": f"Tú revisas el capítulo {n}", "cronista": f"Recordar lo pasado en el capítulo {n}"}[parte]


def etapa(sid: str) -> str:
    if sid in ("scout", "gate_idea"):
        return "Idea"
    if sid in ("biblia", "estructura", "gate_estructura"):
        return "Historia"
    if sid in ("art_spec", "presupuesto", "hojas_referencia", "gate_aspecto", "arte"):
        return "Arte"
    m = re.match(r"cap(\d+)_", sid)
    if m:
        return f"Capítulo {m.group(1)}"
    return "Final"


ESTADOS = {"pending": "pendiente", "running": "trabajando", "done": "hecho", "failed": "falló",
           "waiting_human": "te espera", "skipped": "omitido"}


# ------------------------------------------------------------------ procesos de la fábrica

def _leer(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def proceso_fabrica(root: Path) -> Optional[int]:
    """PID de un `factory correr <esta novela>` vivo, lo haya arrancado el panel o la terminal."""
    root = Path(root).resolve()
    info = _leer(root / "state" / "panel.json", {}) or {}
    candidatos = []
    if info.get("pid"):
        candidatos.append(int(info["pid"]))
    proc = Path("/proc")
    if proc.is_dir():
        for d in proc.iterdir():
            if d.name.isdigit():
                candidatos.append(int(d.name))
    for pid in candidatos:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        args = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        if "factory" not in args or "correr" not in args:
            continue
        i = args.index("correr")
        if i + 1 < len(args):
            cwd = Path(f"/proc/{pid}/cwd")
            try:
                base = cwd.resolve()
            except OSError:
                base = Path.cwd()
            target = Path(args[i + 1])
            target = target if target.is_absolute() else base / target
            try:
                if target.resolve() == root:
                    return pid
            except OSError:
                continue
    return None


PANEL_DESDE = time.time()


def _codigo_mtime() -> float:
    """Cuándo cambió por última vez el código o modelos.toml (p. ej. al descomprimir una versión nueva)."""
    files = list((REPO_ROOT / "factory").glob("*.py")) + [REPO_ROOT / "modelos.toml"]
    return max((f.stat().st_mtime for f in files if f.exists()), default=0.0)


def inicio_proceso(pid: int) -> Optional[float]:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
        btime = next(int(x.split()[1]) for x in Path("/proc/stat").read_text().splitlines() if x.startswith("btime"))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def codigo_viejo(pid: Optional[int]) -> bool:
    """La fábrica que está corriendo arrancó antes de que actualizaras: sigue con el código anterior."""
    if not pid:
        return False
    t = inicio_proceso(pid)
    return t is not None and t + 2 < _codigo_mtime()


def reiniciar(root: Path, modo: str, espera: float = 40) -> int:
    """Para la fábrica (guardando dónde iba) y la vuelve a arrancar con el código nuevo."""
    if detener(root):
        fin = time.time() + espera
        while proceso_fabrica(root) and time.time() < fin:
            time.sleep(0.5)
        pid = proceso_fabrica(root)
        if pid:
            os.kill(pid, signal.SIGTERM)
            time.sleep(1)
    return arrancar(root, modo)


def arrancar(root: Path, modo: str) -> int:
    """Lanza la fábrica en segundo plano. Sobrevive aunque cierres el panel."""
    root = Path(root).resolve()
    pid = proceso_fabrica(root)
    if pid:
        return pid
    flags = {"semi": ["--semi"], "auto": ["--auto"], "manual": []}[modo]
    st = root / "state"
    st.mkdir(parents=True, exist_ok=True)
    salida = open(st / "panel_salida.log", "ab")
    p = subprocess.Popen([sys.executable, "-m", "factory", "correr", str(root), "--esperar", *flags],
                         cwd=str(REPO_ROOT), stdout=salida, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    salida.close()
    (st / "panel.json").write_text(json.dumps({"pid": p.pid, "modo": modo, "desde": time.strftime("%H:%M")}),
                                   encoding="utf-8")
    threading.Thread(target=p.wait, daemon=True).start()   # que no quede como zombi
    return p.pid


def detener(root: Path) -> bool:
    """Como pulsar Ctrl+C: la fábrica guarda dónde iba y se puede retomar."""
    pid = proceso_fabrica(root)
    if not pid:
        return False
    os.kill(pid, signal.SIGINT)
    return True


# ------------------------------------------------------------------ estado de una novela

def _carta(root: Path, step: Step) -> dict:
    """Lo que la fábrica te pregunta, con los datos para dibujarlo."""
    r = root
    base = {"paso": step.id, "titulo": nombre_paso(step.id)}
    try:
        if step.id == "gate_idea":
            props = (_leer(r / "plan" / "propuestas.json", {}) or {}).get("propuestas", [])
            return {**base, "tipo": "idea", "ideas": props}
        if step.id == "gate_estructura":
            out = _leer(r / "plan" / "outline.json", {}) or {}
            bible = _leer(r / "plan" / "biblia_extra.json", {}) or {}
            return {**base, "tipo": "estructura", "titulo_novela": bible.get("title", ""),
                    "premisa": bible.get("premise", ""), "mundo": bible.get("world", ""),
                    "personajes": bible.get("personajes", []), "finales": bible.get("finales", []),
                    "capitulos": out.get("chapters", [])}
        if step.id == "gate_aspecto":
            return {**base, "tipo": "aspecto", "personajes": _personajes(r)}
        m = re.match(r"cap(\d+)_gate$", step.id)
        if m:
            n = int(m.group(1))
            rep = _leer(r / "reports" / f"test_report_{n}.json", {}) or {}
            out = _leer(r / "plan" / "outline.json", {}) or {}
            cap = next((c for c in out.get("chapters", []) if c.get("number") == n), {})
            return {**base, "tipo": "capitulo", "numero": n, "tester_ok": rep.get("ok"),
                    "capitulo": cap, "texto": _texto_capitulo(r, n)}
    except (OSError, ValueError, KeyError) as e:
        return {**base, "tipo": "ayuda", "pregunta": f"No pude leer los datos de este paso ({e}).",
                "es_gate": step.kind == "gate"}
    return {**base, "tipo": "ayuda", "pregunta": step.question or step.description or "",
            "es_gate": step.kind == "gate"}


def _personajes(root: Path) -> list[dict]:
    art = _leer(root / "plan" / "art_spec.json", {}) or {}
    man = _leer(root / "assets" / "manifest.json", {}) or {}
    bible = _leer(root / "plan" / "biblia_extra.json", {}) or {}
    nombres = {p.get("id"): p.get("nombre") for p in bible.get("personajes", [])}
    hechos = {a["image"]: a["file"] for a in man.get("assets", []) if a.get("status", "done") == "done"}
    out = []
    for c in art.get("characters", []):
        cid = c.get("id")
        imgs = [f for img, f in hechos.items() if img.split()[0] == cid]
        neutral = f"{cid} {(c.get('outfits') or ['default'])[0]} {(c.get('expressions') or ['neutral'])[0]}"
        principal = hechos.get(neutral) or (imgs[0] if imgs else "")
        out.append({"id": cid, "nombre": nombres.get(cid) or c.get("name") or cid,
                    "imagen": f"game/{principal}" if principal else "",
                    "otras": [f"game/{f}" for f in imgs if f != principal][:12]})
    return out


def _texto_capitulo(root: Path, n: int, max_lineas: int = 40) -> list[dict]:
    ch = _leer(root / "plan" / "chapters" / f"chapter_{n}.json", {}) or {}
    art = _leer(root / "plan" / "art_spec.json", {}) or {}
    nombres = {c.get("id"): c.get("name") for c in art.get("characters", [])}
    lineas = []
    for sc in ch.get("scenes", []):
        for b in sc.get("beats", []):
            if b.get("say") is not None and b.get("text"):
                quien = "" if b["say"] in ("", "narrator") else nombres.get(b["say"]) or b["say"]
                lineas.append({"quien": quien, "texto": b["text"]})
            elif "menu" in b:
                lineas.append({"quien": "▸ elección", "texto": " / ".join(o.get("text", "") for o in b["menu"])})
            if len(lineas) >= max_lineas:
                return lineas
    return lineas


def _log(root: Path, n: int = 60) -> list[str]:
    p = root / "state" / "fabrica.log"
    if not p.exists():
        return []
    with open(p, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 20000))
        lines = f.read().decode("utf-8", "replace").splitlines()
    return lines[-n:]


def _titulo(root: Path) -> str:
    for rel, key in (("plan/biblia_extra.json", "title"), ("plan/theme.json", "title")):
        t = (_leer(root / rel, {}) or {}).get(key)
        if t:
            return t
    return (_leer(root / "plan" / "encargo.json", {}) or {}).get("idea", "") or root.name


def estado(root: Path, detalle: bool = True) -> dict:
    root = Path(root).resolve()
    pp = root / "state" / "pipeline.json"
    p = Pipeline.load(pp)
    pid = proceso_fabrica(root)
    vivos = [s for s in p.steps if s.status != "skipped"]
    hechos = sum(s.status == "done" for s in vivos)
    espera = p.waiting_on_human()
    en_curso = [s for s in p.steps if s.status == "running"]
    terminada = bool(p.steps) and p.finished()
    if terminada:
        situacion, frase = "terminada", "¡Novela terminada! Ya la puedes jugar."
    elif espera:
        situacion, frase = "te_espera", f"Te espera: {nombre_paso(espera[0].id)}"
        if not pid:
            frase += " (la fábrica está parada: en cuanto contestes, sigue sola)"
    elif pid and is_paused(root):
        situacion, frase = "pausa", "En pausa"
    elif pid:
        situacion = "trabajando"
        frase = f"Trabajando: {nombre_paso(en_curso[0].id)}" if en_curso else "Trabajando…"
    else:
        situacion, frase = "parada", "Parada. Pulsa Continuar para seguir donde iba."
    info = _leer(root / "state" / "panel.json", {}) or {}
    res = {"nombre": root.name, "titulo": _titulo(root), "situacion": situacion, "frase": frase,
           "porcentaje": round(100 * hechos / len(vivos)) if vivos else 0, "hechos": hechos, "total": len(vivos),
           "corriendo": bool(pid), "pausa": is_paused(root), "modo": info.get("modo", ""),
           "codigo_viejo": codigo_viejo(pid), "panel_viejo": PANEL_DESDE + 2 < _codigo_mtime()}
    if not detalle:
        return res
    etapas: dict[str, dict] = {}
    for s in vivos:
        e = etapas.setdefault(etapa(s.id), {"nombre": etapa(s.id), "hechos": 0, "total": 0, "estado": "pendiente",
                                            "pasos": []})
        e["total"] += 1
        e["hechos"] += s.status == "done"
        e["pasos"].append({"id": s.id, "nombre": nombre_paso(s.id), "estado": ESTADOS[s.status],
                           "intentos": s.attempts, "error": (s.errors[-1][:300] if s.errors and s.attempts else "")})
    for e in etapas.values():
        est = [x["estado"] for x in e["pasos"]]
        e["estado"] = ("te espera" if "te espera" in est else "trabajando" if "trabajando" in est
                       else "hecho" if e["hechos"] == e["total"] else "en marcha" if e["hechos"] else "pendiente")
    jugable = (root / "game" / "factory_gen").is_dir()
    res.update({"etapas": list(etapas.values()), "carta": _carta(root, espera[0]) if espera else None,
                "log": _log(root), "jugable": jugable, "ruta": str(root),
                "tiene_arte": (root / "assets" / "manifest.json").exists(),
                "encargo": _leer(root / "plan" / "encargo.json", {}) or {}})
    return res


def responder(root: Path, paso: str, accion: str, texto: str = "") -> str:
    p = Pipeline.load(Path(root) / "state" / "pipeline.json")
    step = p.get(paso)       # StopIteration si no existe
    texto = (texto or "").strip()
    if accion == "cambios":
        if not texto:
            raise ValueError("Escribe qué quieres cambiar.")
        send_command(root, "cambios", paso, texto, source="panel")
    elif accion == "saltar":
        send_command(root, "responder", paso, "saltar", source="panel")
    elif step.kind == "gate":
        send_command(root, "aprobar", paso, texto or "aprobado", source="panel")
    else:
        send_command(root, "responder", paso, texto or "reintenta", source="panel")
    return "Hecho"


# ------------------------------------------------------------------ servidor

class Panel:
    def __init__(self, carpeta: Optional[Path] = None):
        self.carpeta = Path(carpeta or REPO_ROOT / "projects").resolve()
        self.carpeta.mkdir(parents=True, exist_ok=True)

    def novela(self, nombre: str) -> Path:
        if not NOMBRE_OK.match(nombre or ""):
            raise ValueError("Nombre no válido")
        root = self.carpeta / nombre
        if not (root / "state" / "pipeline.json").exists():
            raise FileNotFoundError(nombre)
        return root

    def lista(self) -> list[dict]:
        out = []
        for d in sorted(self.carpeta.iterdir(), key=lambda x: -x.stat().st_mtime):
            if (d / "state" / "pipeline.json").exists() and NOMBRE_OK.match(d.name):
                try:
                    out.append(estado(d, detalle=False))
                except (OSError, ValueError) as e:
                    out.append({"nombre": d.name, "titulo": d.name, "situacion": "parada", "frase": str(e),
                                "porcentaje": 0})
        return out

    def crear(self, datos: dict) -> dict:
        from .orquestador import nueva
        idea = str(datos.get("idea", "")).strip()
        nombre = str(datos.get("nombre", "")).strip() or _slug(idea) or time.strftime("novela_%m%d_%H%M")
        if not NOMBRE_OK.match(nombre):
            raise ValueError("El nombre solo puede tener letras, números, - y _ (sin espacios ni tildes).")
        root = self.carpeta / nombre
        if (root / "state" / "pipeline.json").exists():
            raise ValueError(f"Ya hay una novela llamada «{nombre}». Elige otro nombre.")
        caps = max(1, min(int(datos.get("capitulos") or 2), 20))
        modo = datos.get("modo") if datos.get("modo") in MODOS else "semi"
        avisos = nueva(root, idea, caps, bool(datos.get("showcase", True)))
        arrancar(root, modo)
        return {"nombre": nombre, "avisos": avisos}


def _slug(texto: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    palabras = re.findall(r"[a-z0-9]+", t)[:4]
    return "_".join(palabras)[:40]


def _abrir(cosa: str) -> None:
    subprocess.Popen(["xdg-open", cosa], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def _sdk(root: Path) -> str:
    import tomllib
    cfg = root / "proyecto.toml"
    try:
        sdk = tomllib.loads(cfg.read_text(encoding="utf-8")).get("renpy", {}).get("sdk", "")
    except (OSError, ValueError):
        sdk = ""
    return sdk or repo_env().get("RENPY_SDK", "")


def jugar(root: Path) -> None:
    sdk = _sdk(root)
    exe = Path(sdk).expanduser() / "renpy.sh" if sdk else None
    if not exe or not exe.exists():
        raise ValueError("No encuentro el SDK de Ren'Py (RENPY_SDK en .env o [renpy] sdk en proyecto.toml).")
    subprocess.Popen([str(exe), str(root)], cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def hacer_handler(panel: Panel):
    class H(BaseHTTPRequestHandler):
        server_version = "FabricaPanel/1"

        def log_message(self, *a):   # silencio en la terminal
            pass

        def _json(self, data, code=200):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, msg, code=400):
            self._json({"error": msg}, code)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path in ("/", "/index.html"):
                    body = HTML.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/api/novelas":
                    self._json({"novelas": panel.lista(), "modos": MODOS, "carpeta": str(panel.carpeta)})
                elif m := re.match(r"^/api/novela/([^/]+)$", path):
                    self._json(estado(panel.novela(m.group(1))))
                elif m := re.match(r"^/archivo/([^/]+)/(.+)$", path):
                    self._archivo(panel.novela(m.group(1)), m.group(2))
                else:
                    self._error("No existe", 404)
            except FileNotFoundError:
                self._error("No encontrado", 404)
            except (ValueError, OSError) as e:
                self._error(str(e))

        def _archivo(self, root: Path, rel: str):
            f = (root / rel).resolve()
            permitido = any(f.is_relative_to(root / d) for d in ("game", "assets"))
            if not permitido or f.suffix.lower() not in IMAGENES or not f.is_file():
                return self._error("No encontrado", 404)
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            # Solo peticiones de la propia página (otra web abierta en tu navegador no puede mandar órdenes).
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != host or self.headers.get("X-Panel") != "1":
                return self._error("Prohibido", 403)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                datos = json.loads(self.rfile.read(n) or b"{}") if n else {}
                path = urlparse(self.path).path
                if path == "/api/nueva":
                    return self._json(panel.crear(datos))
                m = re.match(r"^/api/novela/([^/]+)/(\w+)$", path)
                if not m:
                    return self._error("No existe", 404)
                root, accion = panel.novela(m.group(1)), m.group(2)
                if accion == "continuar":
                    modo = datos.get("modo") or (_leer(root / "state" / "panel.json", {}) or {}).get("modo") or "semi"
                    if modo not in MODOS:
                        modo = "semi"
                    arrancar(root, modo)
                    return self._json({"ok": True, "msg": "La fábrica sigue trabajando"})
                if accion == "reiniciar":
                    modo = (_leer(root / "state" / "panel.json", {}) or {}).get("modo") or "semi"
                    threading.Thread(target=reiniciar, args=(root, modo if modo in MODOS else "semi"),
                                     daemon=True).start()
                    return self._json({"ok": True, "msg": "Reiniciando con la versión nueva…"})
                if accion == "rehacer_arte":
                    if proceso_fabrica(root):
                        return self._error("Para la fábrica primero (■ Parar) y vuelve a pulsar")
                    from .orquestador import rehacer_arte
                    rehacer_arte(root, bool(datos.get("diseno")))
                    return self._json({"ok": True, "msg": "Arte borrado (copia en assets/viejo_*). Pulsa ▶ Continuar"})
                if accion == "detener":
                    return self._json({"ok": detener(root), "msg": "Parando… guarda dónde iba"})
                if accion == "pausa":
                    send_command(root, "pausa" if datos.get("pausar") else "reanudar", source="panel")
                    return self._json({"ok": True})
                if accion == "responder":
                    msg = responder(root, str(datos.get("paso", "")), str(datos.get("accion", "aprobar")),
                                    str(datos.get("texto", "")))
                    if not proceso_fabrica(root):
                        modo = (_leer(root / "state" / "panel.json", {}) or {}).get("modo") or "semi"
                        arrancar(root, modo if modo in MODOS else "semi")
                    return self._json({"ok": True, "msg": msg})
                if accion == "jugar":
                    jugar(root)
                    return self._json({"ok": True, "msg": "Abriendo Ren'Py…"})
                if accion == "carpeta":
                    _abrir(str(root))
                    return self._json({"ok": True})
                return self._error("Acción desconocida", 404)
            except StopIteration:
                self._error("Ese paso no existe")
            except FileNotFoundError:
                self._error("No encontrado", 404)
            except (ValueError, OSError, TypeError) as e:
                self._error(str(e))
    return H


def servidor(puerto: int = 8765, carpeta: Optional[Path] = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", puerto), hacer_handler(Panel(carpeta)))


def run_panel(puerto: int = 8765, carpeta: Optional[Path] = None, abrir: bool = True) -> int:
    try:
        srv = servidor(puerto, carpeta)
    except OSError:
        url = f"http://127.0.0.1:{puerto}"
        print(f"El panel ya está abierto (o el puerto {puerto} está ocupado): {url}")
        if abrir:
            webbrowser.open(url)
        return 0
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"Panel de la fábrica en {url}  (Ctrl+C para cerrarlo; la fábrica sigue trabajando aunque lo cierres)")
    if abrir:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nPanel cerrado.")
    finally:
        srv.server_close()
    return 0
