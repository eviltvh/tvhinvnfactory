"""Servicios locales bajo demanda (Ollama, ComfyUI).

Un `Servicio` sabe cómo comprobar si responde y cómo arrancarlo. `asegurar()` lo
arranca en segundo plano solo si no responde y espera a que esté listo. Si lo
arrancó la fábrica, `parar()` (o el final del programa) lo apaga; si ya estaba
corriendo porque lo abriste tú, no lo toca.
"""
from __future__ import annotations

import atexit
import os
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

LOG_DIR = Path.home() / ".cache" / "tvhinvnfactory"


class ServicioNoDisponible(RuntimeError):
    pass


def responde(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def es_local(host: str) -> bool:
    return (urllib.parse.urlparse(host).hostname or "") in ("localhost", "127.0.0.1", "::1")


@dataclass
class Servicio:
    nombre: str
    salud_url: str                      # URL que devuelve 200 cuando está listo
    log_dir: Path = LOG_DIR
    proc: Optional[subprocess.Popen] = field(default=None, repr=False)
    _atexit: bool = False

    def arriba(self) -> bool:
        return responde(self.salud_url)

    def asegurar(self, comando: list[str], env: Optional[dict] = None, cwd: Optional[Path] = None,
                 auto: bool = True, parar_al_salir: bool = True, espera: float = 30.0,
                 pista_auto: str = "") -> bool:
        """Devuelve True si lo arrancó esta llamada."""
        if self.arriba():
            return False
        if self.proc is not None and self.proc.poll() is None:
            return self._esperar(espera)
        if not auto:
            raise ServicioNoDisponible(f"{self.nombre} no responde en {self.salud_url}. {pista_auto}".strip())
        if not es_local(self.salud_url):
            raise ServicioNoDisponible(f"{self.nombre} no responde en {self.salud_url}; "
                                       "solo se puede arrancar solo si es local.")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / f"{self.nombre.lower()}.log", "ab")
        try:
            self.proc = subprocess.Popen(comando, stdout=log, stderr=subprocess.STDOUT, cwd=cwd,
                                         env={**os.environ, **(env or {})}, start_new_session=True)
        except OSError as e:
            raise ServicioNoDisponible(f"no se pudo arrancar {self.nombre}: {e}")
        if parar_al_salir and not self._atexit:
            atexit.register(self.parar)
            self._atexit = True
        return self._esperar(espera)

    def _esperar(self, espera: float) -> bool:
        limite = time.monotonic() + espera
        while time.monotonic() < limite:
            if responde(self.salud_url, timeout=1.0):
                return True
            if self.proc is not None and self.proc.poll() is not None:
                raise ServicioNoDisponible(f"{self.nombre} se cerró al arrancar (código {self.proc.returncode}). "
                                           f"Mira {self.log_dir / (self.nombre.lower() + '.log')}")
            time.sleep(0.3)
        raise ServicioNoDisponible(f"{self.nombre} no respondió en {espera:.0f} s. "
                                   f"Mira {self.log_dir / (self.nombre.lower() + '.log')}")

    def parar(self, timeout: float = 15.0) -> bool:
        """Apaga el servicio solo si lo arrancó la fábrica."""
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return False
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, AttributeError):
            proc.terminate()
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(5)
        return True

    def arrancado_por_nosotros(self) -> bool:
        return self.proc is not None and self.proc.poll() is None
