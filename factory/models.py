"""Configuración de modelos: qué modelo usa cada rol, y cómo cambiarlo fácil.

Dos capas:

1. `modelos.toml` (en la carpeta de la novela, o el de la raíz del repo como base):
   los modelos disponibles, sus ajustes, los perfiles y qué modelo usa cada rol.
   Lo editas a mano cuando quieras.
2. `state/modelos_activos.json`: los cambios rápidos que haces con
   `factory modelos ... usar` o con `/usar` en Telegram. Pisan al toml sin tocar
   tus comentarios. `factory modelos ... reset` los borra.

Ejemplo de cambio rápido:

    python -m factory modelos examples/demo usar coder qwen3
    python -m factory modelos examples/demo perfil ligero
"""
from __future__ import annotations

import json
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .context import ModelWindow

REPO_DEFAULT = Path(__file__).resolve().parent.parent / "modelos.toml"

# Rol del pipeline -> clave en modelos.toml
LLM_ROLES = {
    "Scout": "scout",
    "Director General": "director_general",
    "Director de Historia": "director_historia",
    "Director de Imagen": "director_imagen",
    "Coder": "coder",
    "Tester": "tester",
    "Cronista": "cronista",
}
IMAGE_ROLES = ("personajes", "expresiones", "fondos", "cgs")
FORMATOS = ("json_schema", "json_object", "ninguno")


class ApiProvider(BaseModel):
    """Un servidor compatible con la API de OpenAI (/v1/chat/completions).

    Sirve igual para un proveedor en la nube que para un servidor local
    (LM Studio, llama.cpp `llama-server`, mlx_lm.server en Mac, vLLM...).
    """
    model_config = ConfigDict(extra="forbid")
    url: str                          # base, p. ej. "https://openrouter.ai/api/v1" o "http://localhost:1234/v1"
    clave_env: str = ""               # variable de entorno con la clave (opcional)
    clave: str = ""                   # mejor en secretos.toml: [api.<nombre>] clave = "..."
    # json_schema = el servidor fuerza el esquema; json_object = solo "que sea JSON";
    # ninguno = el esquema va en el prompt y la fábrica valida. Si el servidor rechaza
    # el modo pedido, la fábrica baja sola al siguiente.
    formato: str = "json_schema"
    cabeceras: dict[str, str] = Field(default_factory=dict)
    timeout: float = 600
    reintentos: int = 3               # ante 429 / 5xx / cortes de red
    nota: str = ""


class LLMModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nombre: str                       # nombre en Ollama ("gpt-oss:20b") o id del modelo en la API
    api: str = ""                     # vacío = Ollama local; si no, nombre de una sección [api.<nombre>]
    num_ctx: int = 16384
    reserva_salida: int = 4096
    temperatura: float = 0.7
    nota: str = ""

    def window(self) -> ModelWindow:
        return ModelWindow(num_ctx=self.num_ctx, reserve_output=self.reserva_salida)


class ImageModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoint: str                   # archivo en ComfyUI/models/checkpoints
    workflow: str = ""                # workflow de ComfyUI en formato API
    loras: list[str] = Field(default_factory=list)
    pasos: int = 28
    cfg: float = 5.5
    ancho: int = 832
    alto: int = 1216
    sampler: str = "euler_ancestral"
    scheduler: str = "normal"
    hires: float = 1.5                # segunda pasada a 1.5x (1.0 = apagada)
    hires_denoise: float = 0.4
    hires_pasos: int = 14
    calidad: str = ""                 # tags de calidad propios del modelo ("" = los de siempre)
    negativo: str = ""                # negativos extra propios del modelo
    nota: str = ""


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ollama_host: str = "http://localhost:11434"
    ollama_auto: bool = True              # arrancar `ollama serve` solo cuando haga falta
    ollama_parar_al_salir: bool = True    # apagarlo al terminar si lo arrancó la fábrica
    comfyui_host: str = "http://127.0.0.1:8188"
    comfyui_dir: str = "~/ai/ComfyUI"
    comfyui_comando: str = ""             # opcional: comando propio para arrancarlo
    comfyui_auto: bool = True             # arrancar ComfyUI solo cuando haga falta
    comfyui_parar_al_salir: bool = True
    api: dict[str, ApiProvider] = Field(default_factory=dict)
    llm: dict[str, LLMModel] = Field(default_factory=dict)
    imagen: dict[str, ImageModel] = Field(default_factory=dict)
    roles: dict[str, str] = Field(default_factory=dict)         # rol LLM -> alias de llm
    roles_imagen: dict[str, str] = Field(default_factory=dict)  # tipo de imagen -> alias de imagen
    perfiles: dict[str, dict[str, str]] = Field(default_factory=dict)  # perfil -> {rol: alias}

    @model_validator(mode="after")
    def _apis_existen(self):
        for alias, m in self.llm.items():
            if m.api and m.api not in self.api:
                raise ValueError(f"[llm.{alias}] usa api = '{m.api}', pero no hay sección [api.{m.api}]")
            if m.api and self.api[m.api].formato not in FORMATOS:
                raise ValueError(f"[api.{m.api}] formato debe ser uno de {', '.join(FORMATOS)}")
        return self


@dataclass
class Models:
    """La configuración efectiva (toml + cambios rápidos) y cómo cambiarla."""
    cfg: ModelsConfig
    overrides_path: Path
    overrides: dict

    # ------------------------------------------------ consultas
    def llm_for(self, role: str) -> tuple[str, LLMModel]:
        key = LLM_ROLES.get(role, role)
        alias = self.overrides.get("roles", {}).get(key) or self.cfg.roles.get(key)
        if not alias or alias not in self.cfg.llm:
            raise KeyError(f"el rol '{key}' no tiene un modelo de texto válido (tiene '{alias}')")
        return alias, self.cfg.llm[alias]

    def image_for(self, kind: str) -> tuple[str, ImageModel]:
        alias = self.overrides.get("roles_imagen", {}).get(kind) or self.cfg.roles_imagen.get(kind)
        if not alias or alias not in self.cfg.imagen:
            raise KeyError(f"'{kind}' no tiene un modelo de imagen válido (tiene '{alias}')")
        return alias, self.cfg.imagen[alias]

    def window_for(self, role: str) -> ModelWindow:
        return self.llm_for(role)[1].window()

    def table(self) -> str:
        """Resumen legible para la terminal y para Telegram."""
        lines = ["Texto:"]
        for key in LLM_ROLES.values():
            try:
                alias, m = self.llm_for(key)
                mark = " *" if key in self.overrides.get("roles", {}) else ""
                where = f"API {m.api}" if m.api else "Ollama"
                lines.append(f"  {key}: {alias} ({m.nombre} · {where}, ctx {m.num_ctx}){mark}")
            except KeyError as e:
                lines.append(f"  {key}: ¡sin configurar! ({e})")
        lines.append("Imagen (ComfyUI):")
        for kind in IMAGE_ROLES:
            try:
                alias, m = self.image_for(kind)
                mark = " *" if kind in self.overrides.get("roles_imagen", {}) else ""
                lines.append(f"  {kind}: {alias} ({m.checkpoint}){mark}")
            except KeyError as e:
                lines.append(f"  {kind}: ¡sin configurar! ({e})")
        lines.append(f"Disponibles texto: {', '.join(self.cfg.llm)}")
        lines.append(f"Disponibles imagen: {', '.join(self.cfg.imagen)}")
        if self.cfg.perfiles:
            lines.append(f"Perfiles: {', '.join(self.cfg.perfiles)}")
        if self.overrides:
            lines.append("* = cambio rápido (se quita con 'reset')")
        return "\n".join(lines)

    # ------------------------------------------------ cambios
    def _save(self) -> None:
        self.overrides_path.parent.mkdir(parents=True, exist_ok=True)
        self.overrides_path.write_text(json.dumps(self.overrides, ensure_ascii=False, indent=2), encoding="utf-8")

    def use(self, role: str, alias: str) -> str:
        """Asigna un modelo a un rol (o a un tipo de imagen). 'todos' cambia todos los roles de texto."""
        role = LLM_ROLES.get(role, role).lower()
        if role in IMAGE_ROLES or role == "imagen":
            if alias not in self.cfg.imagen:
                raise ValueError(f"no hay modelo de imagen '{alias}'. Disponibles: {', '.join(self.cfg.imagen)}")
            kinds = IMAGE_ROLES if role == "imagen" else (role,)
            for k in kinds:
                self.overrides.setdefault("roles_imagen", {})[k] = alias
            self._save()
            return f"{', '.join(kinds)} -> {alias}"
        if alias not in self.cfg.llm:
            raise ValueError(f"no hay modelo de texto '{alias}'. Disponibles: {', '.join(self.cfg.llm)}")
        roles = list(LLM_ROLES.values()) if role == "todos" else [role]
        for r in roles:
            if r not in LLM_ROLES.values():
                raise ValueError(f"rol desconocido '{r}'. Roles: {', '.join(LLM_ROLES.values())}, "
                                 f"{', '.join(IMAGE_ROLES)}, todos, imagen")
            self.overrides.setdefault("roles", {})[r] = alias
        self._save()
        return f"{', '.join(roles)} -> {alias}"

    def use_profile(self, name: str) -> str:
        prof = self.cfg.perfiles.get(name)
        if prof is None:
            raise ValueError(f"no hay perfil '{name}'. Perfiles: {', '.join(self.cfg.perfiles)}")
        for role, alias in prof.items():
            self.use(role, alias)
        return f"perfil '{name}' aplicado"

    def reset(self) -> None:
        self.overrides = {}
        if self.overrides_path.exists():
            self.overrides_path.unlink()

    # ------------------------------------------------ verificar contra Ollama y ComfyUI
    def verify(self, timeout: float = 3.0) -> list[str]:
        """Comprueba que los modelos en uso están instalados. Devuelve problemas."""
        problems = []
        used = [self.llm_for(r)[1] for r in LLM_ROLES.values() if self._safe(self.llm_for, r)]
        used_llm = {m.nombre for m in used if not m.api}
        by_api: dict[str, set[str]] = {}
        for m in used:
            if m.api:
                by_api.setdefault(m.api, set()).add(m.nombre)
        for prov, names in sorted(by_api.items()):
            problems += self._verify_api(prov, names)
        if used_llm:      # si todo el texto va por API, Ollama ni se arranca
            problems += self._verify_ollama(used_llm, timeout)
        used_ckpt = {self.image_for(k)[1].checkpoint for k in IMAGE_ROLES if self._safe(self.image_for, k)}
        try:
            from .comfyui_runtime import ComfyUIUnavailable, ensure_comfyui
            try:
                ensure_comfyui(self.cfg)
            except ComfyUIUnavailable as e:
                raise OSError(str(e))
            url = f"{self.cfg.comfyui_host}/object_info/CheckpointLoaderSimple"
            with urllib.request.urlopen(url, timeout=timeout) as r:
                info = json.load(r)
            ckpts = set(info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0])
            from .artistas import resolver_checkpoint
            for c in sorted(used_ckpt):
                if not resolver_checkpoint(c, sorted(ckpts)):
                    problems.append(f"ComfyUI no tiene el checkpoint '{c}' en models/checkpoints"
                                    + (" (descarga NoobAI-XL 1.1 eps, mira ACTUALIZAR-v9.md)" if "noob" in c.lower() else ""))
        except (OSError, KeyError, ValueError) as e:
            problems.append(f"no se pudo consultar ComfyUI en {self.cfg.comfyui_host} ({e})")
        return problems

    def _verify_ollama(self, used_llm: set[str], timeout: float) -> list[str]:
        problems = []
        try:
            from .ollama_runtime import OllamaUnavailable, ensure_from_config
            try:
                ensure_from_config(self.cfg)
            except OllamaUnavailable as e:
                raise OSError(str(e))
            with urllib.request.urlopen(f"{self.cfg.ollama_host}/api/tags", timeout=timeout) as r:
                installed = {m["name"] for m in json.load(r).get("models", [])}
            for name in sorted(used_llm):
                if name not in installed and f"{name}:latest" not in installed:
                    problems.append(f"Ollama no tiene '{name}': ejecuta  ollama pull {name}")
        except OSError as e:
            problems.append(f"no se pudo hablar con Ollama en {self.cfg.ollama_host} ({e})")
        return problems

    def _verify_api(self, prov: str, names: set[str]) -> list[str]:
        from .llm import ApiError, api_list_models
        try:
            available = api_list_models(self, prov)
        except ApiError as e:
            return [f"API {prov}: no se pudo listar modelos ({e})"]
        if not available:      # algunos servidores no publican /models: no es un error
            return []
        # Algunos proveedores listan "x/y" y aceptan "x/y:thinking" como variante.
        return [f"API {prov}: no ofrece el modelo '{n}' (mira  factory api <novela> listar {prov})"
                for n in sorted(names) if n not in available and n.split(":")[0] not in available]

    @staticmethod
    def _safe(fn, arg) -> bool:
        try:
            fn(arg)
            return True
        except KeyError:
            return False


def load_models(project_root: Optional[Path] = None) -> Models:
    path = None
    if project_root and (Path(project_root) / "modelos.toml").exists():
        path = Path(project_root) / "modelos.toml"
    elif REPO_DEFAULT.exists():
        path = REPO_DEFAULT
    cfg = ModelsConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8"))) if path else ModelsConfig()
    state = Path(project_root or ".") / "state" / "modelos_activos.json"
    overrides = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
    return Models(cfg, state, overrides)


def builder_for(models: Models, role: str):
    """ContextBuilder con la ventana del modelo que usa ese rol ahora mismo."""
    from .context import ContextBuilder
    return ContextBuilder(models.window_for(role))
