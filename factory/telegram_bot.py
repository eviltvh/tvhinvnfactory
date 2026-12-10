"""Bot de Telegram: el control remoto principal de la fábrica.

Arranque:
    1. Crea un bot con @BotFather y copia el token.
    2. Ponlo en secretos.toml (no se sube a git) o en la variable TELEGRAM_TOKEN:
           [telegram]
           token = "123:ABC..."
           chats = []          # se rellena en el paso 4
    3. python -m factory telegram <carpeta de la novela>
    4. Escríbele /start: te contesta con tu chat id. Ponlo en `chats` y reinicia.
       Solo los chats de esa lista pueden controlar la fábrica.

Solo usa la biblioteca estándar de Python (sin dependencias extra).
"""
from __future__ import annotations

import json
import mimetypes
import os
import time
import tomllib
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Callable, Optional, Protocol

from .control import is_paused, send_command
from .models import load_models
from .pipeline import Pipeline

MAX_MSG = 3900          # Telegram corta en 4096
MAX_PHOTOS = 6
NOTIFY_EVERY = 20       # segundos entre revisiones de pasos que te esperan

# Qué archivo enseñarte en cada punto de aprobación.
GATE_PREVIEW = {
    "gate_idea": ["plan/propuestas.json", "plan/theme.json"],
    "gate_estructura": ["plan/outline.json"],
    "gate_aspecto": [],            # aquí se mandan las hojas de referencia como fotos
}

HELP = """Comandos:
/estado - cómo va la fábrica
/pendientes - lo que espera tu respuesta
/aprobar <paso> [nota] - aprobar un punto
/cambios <paso> <qué cambiar> - pedir cambios
/responder <paso> <texto> - responder a un agente bloqueado
/galeria [filtro] - ver imágenes (p. ej. /galeria mira)
/informe - último informe del Tester
/pausa  /reanudar
/modelos - qué modelo usa cada rol
/usar <rol> <modelo> - p. ej. /usar coder qwen3  (rol 'todos' o 'imagen' también vale)
/perfil <nombre> - aplica un perfil de modelos
/reset_modelos - vuelve a modelos.toml"""


class Api(Protocol):
    def call(self, method: str, data: dict, files: Optional[dict[str, Path]] = None) -> dict: ...


class TelegramApi:
    def __init__(self, token: str, timeout: int = 60):
        self.base = f"https://api.telegram.org/bot{token}/"
        self.timeout = timeout

    def call(self, method: str, data: dict, files: Optional[dict[str, Path]] = None) -> dict:
        if files:
            boundary = uuid.uuid4().hex
            body = bytearray()
            for k, v in data.items():
                v = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
                body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
            for k, path in files.items():
                mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; "
                         f"filename=\"{path.name}\"\r\nContent-Type: {mime}\r\n\r\n").encode()
                body += path.read_bytes() + b"\r\n"
            body += f"--{boundary}--\r\n".encode()
            req = urllib.request.Request(self.base + method, data=bytes(body),
                                         headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        else:
            payload = {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in data.items()}
            req = urllib.request.Request(self.base + method, data=urllib.parse.urlencode(payload).encode())
        with urllib.request.urlopen(req, timeout=self.timeout + 10) as r:
            out = json.load(r)
        if not out.get("ok"):
            raise RuntimeError(f"Telegram {method}: {out}")
        return out.get("result", {})


def load_secrets(project_root: Path) -> dict:
    for p in (Path(project_root) / "secretos.toml", Path("secretos.toml")):
        if p.exists():
            return tomllib.loads(p.read_text(encoding="utf-8")).get("telegram", {})
    return {}


class FactoryBot:
    def __init__(self, project_root: Path, api: Api, allowed_chats: list[int], clock: Callable[[], float] = time.time):
        self.root = Path(project_root)
        self.api = api
        self.allowed = set(allowed_chats)
        self.clock = clock
        self.awaiting_changes: dict[int, str] = {}     # chat -> paso al que irá el próximo texto
        self.notified_path = self.root / "state" / "telegram_notificados.json"

    # ------------------------------------------------ utilidades
    def _pipeline(self) -> Pipeline:
        return Pipeline.load(self.root / "state" / "pipeline.json")

    def send(self, chat: int, text: str, buttons: Optional[list[list[tuple[str, str]]]] = None) -> None:
        data = {"chat_id": chat, "text": text[:MAX_MSG]}
        if buttons:
            data["reply_markup"] = {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row]
                                                        for row in buttons]}
        self.api.call("sendMessage", data)

    def send_photo(self, chat: int, path: Path, caption: str = "") -> None:
        self.api.call("sendPhoto", {"chat_id": chat, "caption": caption[:1000]}, files={"photo": path})

    def _images(self, filt: str = "") -> list[tuple[str, Path]]:
        manifest = self.root / "assets" / "manifest.json"
        if not manifest.exists():
            return []
        out = []
        for a in json.loads(manifest.read_text(encoding="utf-8")).get("assets", []):
            path = self.root / "game" / a["file"]
            if a.get("status", "done") == "done" and path.exists() and filt.lower() in a["image"].lower():
                out.append((a["image"], path))
        return out

    # ------------------------------------------------ entrada
    def handle_update(self, upd: dict) -> None:
        if "callback_query" in upd:
            q = upd["callback_query"]
            chat = q["message"]["chat"]["id"]
            self.api.call("answerCallbackQuery", {"callback_query_id": q["id"]})
            if chat in self.allowed:
                self._on_button(chat, q.get("data", ""))
            return
        msg = upd.get("message") or {}
        chat = msg.get("chat", {}).get("id")
        text = (msg.get("text") or "").strip()
        if chat is None or not text:
            return
        if chat not in self.allowed:
            # Nunca obedece a desconocidos; solo le dice su id para que puedas autorizarlo.
            self.send(chat, f"Este chat no está autorizado. Tu chat id es {chat}. "
                            "Si eres el dueño, ponlo en secretos.toml ([telegram] chats) y reinicia el bot.")
            return
        self.handle_text(chat, text)

    def _on_button(self, chat: int, data: str) -> None:
        action, _, step = data.partition(":")
        if action == "ok":
            send_command(self.root, "aprobar", step)
            self.send(chat, f"Aprobado: {step}. La fábrica sigue.")
        elif action == "cambios":
            self.awaiting_changes[chat] = step
            self.send(chat, f"Escribe qué quieres cambiar en {step}:")

    def handle_text(self, chat: int, text: str) -> None:
        if not text.startswith("/"):
            step = self.awaiting_changes.pop(chat, None)
            if step:
                send_command(self.root, "cambios", step, text)
                self.send(chat, f"Cambios enviados para {step}. Te aviso cuando haya una nueva versión.")
            else:
                self.send(chat, "No entendí. /ayuda para ver los comandos.")
            return
        cmd, _, rest = text.partition(" ")
        cmd = cmd.split("@")[0].lower()
        rest = rest.strip()
        handler = {
            "/start": self.cmd_help, "/ayuda": self.cmd_help, "/help": self.cmd_help,
            "/estado": self.cmd_status, "/pendientes": self.cmd_pending, "/aprobar": self.cmd_approve,
            "/cambios": self.cmd_changes, "/responder": self.cmd_answer, "/galeria": self.cmd_gallery,
            "/informe": self.cmd_report, "/pausa": self.cmd_pause, "/reanudar": self.cmd_resume,
            "/modelos": self.cmd_models, "/usar": self.cmd_use, "/perfil": self.cmd_profile,
            "/reset_modelos": self.cmd_reset_models,
        }.get(cmd)
        if handler is None:
            self.send(chat, "Comando desconocido. /ayuda para ver los comandos.")
            return
        try:
            handler(chat, rest)
        except Exception as e:  # el bot no debe caerse por un comando mal escrito
            self.send(chat, f"Error: {e}")

    # ------------------------------------------------ comandos
    def cmd_help(self, chat: int, _: str) -> None:
        self.send(chat, HELP)

    def cmd_status(self, chat: int, _: str) -> None:
        r = self._pipeline().report()
        lines = [f"Progreso: {r['progreso']} ({r['porcentaje']}%)" + ("  [EN PAUSA]" if is_paused(self.root) else ""),
                 f"En curso: {', '.join(r['en_curso']) or 'nada'}",
                 f"Siguiente: {r['siguiente'] or '-'}",
                 f"GPU: {r['gpu']}"]
        if r["esperando_tu_respuesta"]:
            lines.append(f"Esperando tu respuesta: {len(r['esperando_tu_respuesta'])} (/pendientes)")
        if r["fallos"]:
            lines.append("Reintentos: " + ", ".join(f"{f['paso']} x{f['intentos']}" for f in r["fallos"]))
        self.send(chat, "\n".join(lines))

    def cmd_pending(self, chat: int, _: str) -> None:
        waiting = self._pipeline().waiting_on_human()
        if not waiting:
            self.send(chat, "Nada pendiente. La fábrica no te necesita ahora.")
        for s in waiting:
            self._send_waiting(chat, s)

    def cmd_approve(self, chat: int, rest: str) -> None:
        step, _, note = rest.partition(" ")
        if not step:
            raise ValueError("uso: /aprobar <paso> [nota]")
        self._pipeline().get(step)   # valida que existe
        send_command(self.root, "aprobar", step, note)
        self.send(chat, f"Aprobado: {step}.")

    def cmd_changes(self, chat: int, rest: str) -> None:
        step, _, note = rest.partition(" ")
        if not step or not note:
            raise ValueError("uso: /cambios <paso> <qué cambiar>")
        self._pipeline().get(step)
        send_command(self.root, "cambios", step, note)
        self.send(chat, f"Cambios enviados para {step}.")

    def cmd_answer(self, chat: int, rest: str) -> None:
        step, _, note = rest.partition(" ")
        if not step or not note:
            raise ValueError("uso: /responder <paso> <texto>")
        self._pipeline().get(step)
        send_command(self.root, "responder", step, note)
        self.send(chat, f"Respuesta enviada a {step}.")

    def cmd_gallery(self, chat: int, rest: str) -> None:
        imgs = self._images(rest)
        if not imgs:
            self.send(chat, "Todavía no hay imágenes generadas" + (f" que coincidan con '{rest}'." if rest else "."))
            return
        for name, path in imgs[:MAX_PHOTOS]:
            self.send_photo(chat, path, name)
        if len(imgs) > MAX_PHOTOS:
            self.send(chat, f"Mostré {MAX_PHOTOS} de {len(imgs)}. Filtra más, p. ej. /galeria {imgs[0][0].split()[0]} feliz")

    def cmd_report(self, chat: int, _: str) -> None:
        reports = sorted((self.root / "reports").glob("test_report_*.json"), key=lambda p: p.stat().st_mtime)
        if not reports:
            self.send(chat, "Todavía no hay informes del Tester.")
            return
        rep = json.loads(reports[-1].read_text(encoding="utf-8"))
        mark = {True: "OK", False: "MAL", None: "--"}
        lines = [f"{reports[-1].name} ({rep.get('finished_at', '')})"]
        lines += [f"[{mark[s['ok']]}] {s['name']}: {(s['detail'] or '').strip().splitlines()[0] if s['detail'] else ''}"
                  for s in rep["steps"]]
        errors = [i for i in rep.get("issues", []) if i["level"] == "error"]
        lines += [f"  · {i['where']}: {i['msg']}" for i in errors[:10]]
        self.send(chat, "\n".join(lines))

    def cmd_pause(self, chat: int, _: str) -> None:
        send_command(self.root, "pausa")
        self.send(chat, "En pausa. La fábrica termina el paso actual y se detiene. /reanudar para seguir.")

    def cmd_resume(self, chat: int, _: str) -> None:
        send_command(self.root, "reanudar")
        self.send(chat, "Reanudada.")

    def cmd_models(self, chat: int, _: str) -> None:
        self.send(chat, load_models(self.root).table())

    def cmd_use(self, chat: int, rest: str) -> None:
        parts = rest.split()
        if len(parts) != 2:
            raise ValueError("uso: /usar <rol> <modelo>, p. ej. /usar coder qwen3")
        res = load_models(self.root).use(parts[0], parts[1])
        self.send(chat, f"Hecho: {res}. Se usa desde el siguiente paso.")

    def cmd_profile(self, chat: int, rest: str) -> None:
        self.send(chat, load_models(self.root).use_profile(rest.strip()))

    def cmd_reset_models(self, chat: int, _: str) -> None:
        load_models(self.root).reset()
        self.send(chat, "Modelos de vuelta a modelos.toml.")

    # ------------------------------------------------ avisos automáticos
    def _send_waiting(self, chat: int, step) -> None:
        if step.kind == "gate":
            text = f"Punto de aprobación: {step.id}\n{step.description}".strip()
            for rel in GATE_PREVIEW.get(step.id, []):
                p = self.root / rel
                if p.exists():
                    text += f"\n\n{rel}:\n{p.read_text(encoding='utf-8')[:2500]}"
                    break
            if step.id.startswith("cap") and step.id.endswith("_gate"):
                n = step.id[3:-5]
                rep = self.root / "reports" / f"test_report_{n}.json"
                if rep.exists():
                    ok = json.loads(rep.read_text(encoding="utf-8")).get("ok")
                    text += f"\n\nTester: {'pasa' if ok else 'FALLA'} (/informe para el detalle)"
            if step.id == "gate_aspecto":
                for name, path in self._images()[:MAX_PHOTOS]:
                    self.send_photo(chat, path, name)
            self.send(chat, text, buttons=[[("Aprobar", f"ok:{step.id}"), ("Pedir cambios", f"cambios:{step.id}")]])
        else:
            self.send(chat, f"La fábrica necesita tu ayuda en {step.id}:\n{step.question}\n\n"
                            f"Responde con: /responder {step.id} <tu respuesta>")

    def notify_pending(self) -> int:
        """Avisa de cada paso que te espera, una sola vez por pregunta. Devuelve cuántos avisos mandó."""
        notified = json.loads(self.notified_path.read_text(encoding="utf-8")) if self.notified_path.exists() else {}
        sent = 0
        for s in self._pipeline().waiting_on_human():
            key = f"{s.id}|{s.question or ''}|{s.updated_at}"
            if notified.get(s.id) == key:
                continue
            for chat in self.allowed:
                self._send_waiting(chat, s)
            notified[s.id] = key
            sent += 1
        self.notified_path.parent.mkdir(parents=True, exist_ok=True)
        self.notified_path.write_text(json.dumps(notified, ensure_ascii=False), encoding="utf-8")
        return sent

    # ------------------------------------------------ bucle principal
    def run(self, poll_timeout: int = 30) -> None:
        offset = None
        last_notify = 0.0
        while True:
            try:
                data = {"timeout": poll_timeout, "allowed_updates": ["message", "callback_query"]}
                if offset is not None:
                    data["offset"] = offset
                for upd in self.api.call("getUpdates", data) or []:
                    offset = upd["update_id"] + 1
                    self.handle_update(upd)
                if self.clock() - last_notify > NOTIFY_EVERY:
                    self.notify_pending()
                    last_notify = self.clock()
            except KeyboardInterrupt:
                return
            except Exception as e:   # red caída, Telegram ocupado...: esperar y seguir
                print(f"[telegram] {e}; reintento en 10 s")
                time.sleep(10)


def run_bot(project_root: Path) -> int:
    secrets = load_secrets(project_root)
    token = os.environ.get("TELEGRAM_TOKEN") or secrets.get("token")
    if not token:
        print("Falta el token. Ponlo en secretos.toml ([telegram] token = \"...\") o en TELEGRAM_TOKEN.")
        return 2
    chats = [int(c) for c in secrets.get("chats", [])]
    if not chats:
        print("Aún no hay chats autorizados: escríbele /start al bot para saber tu chat id.")
    print(f"Bot en marcha para {project_root}. Ctrl+C para parar.")
    FactoryBot(project_root, TelegramApi(token), chats).run()
    return 0
