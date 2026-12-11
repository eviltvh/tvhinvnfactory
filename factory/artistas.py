"""Artistas: generan las imágenes con ComfyUI (Illustrious XL / SDXL).

No hace falta ningún workflow guardado: el grafo se arma aquí en formato API.

- Fondos y CGs: texto -> imagen.
- Personajes: primero la hoja de referencia (expresión base, texto -> imagen con una
  semilla fija). Las demás expresiones salen de esa imagen (imagen -> imagen con
  denoise medio), así la cara, el pelo y la ropa se parecen entre expresiones.
- Los sprites se generan sobre fondo blanco y se recortan a PNG transparente: con
  `rembg` si está instalado (mejor), y si no, borrando el blanco conectado a los bordes.

Si en modelos.toml el `workflow` de un modelo apunta a un archivo que existe, se usa
ese workflow (formato API) y se sustituyen los nodos estándar por tipo.
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

QUALITY = "masterpiece, best quality, amazing quality, very aesthetic, absurdres, newest"
NEGATIVE = ("lowres, worst quality, bad quality, low quality, bad anatomy, bad proportions, bad hands, "
            "extra fingers, missing fingers, extra arms, extra legs, deformed, jpeg artifacts, signature, "
            "watermark, username, text, logo, artist name, multiple views, censored, blurry")
# Estos modelos tiran a caras infantiles si no se les dice la edad: se fija adulto siempre.
EDAD_NEG = ", (child, loli, shota, kid, toddler, young, aged down, chibi:1.3), petite, baby face"
SPRITE_TAGS = ("solo, cowboy shot, standing, straight-on, front view, looking at viewer, arms at sides, "
               "simple background, white background")
SPRITE_NEG = (", multiple girls, multiple boys, 2girls, 2boys, background scenery, cropped head, "
              "from below, from above, dutch angle, foreshortening, close-up, paw gloves")
BG_TAGS = "scenery, no humans, detailed background, wide shot"
BG_NEG = ", 1girl, 1boy, people, person, character, animal, silhouette"
CG_NEG = ", from below, dutch angle, bad perspective"

_PIES = re.compile(r"\b(paw ?pads?|paws?|feet|foot|toes?|soles?|barefoot)\b", re.I)


def tags(*parts: str) -> list[str]:
    out, seen = [], set()
    for part in parts:
        for t in (part or "").split(","):
            t = t.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
    return out


def sin_pies(base: str) -> str:
    """Quita los tags de pies/patas: en un sprite de medio cuerpo no se ven, y el modelo
    los dibuja como manos de peluche gigantes. Los pies los pone el juego (overlay)."""
    return ", ".join(t for t in tags(base) if not _PIES.search(t))


def adulto(base: str) -> str:
    """Tags de edad adulta según el género que ya tenga el personaje."""
    low = base.lower()
    if re.search(r"\b(1boy|boy|male|man)\b", low) and not re.search(r"\b(1girl|girl|female|woman)\b", low):
        extra = "adult, mature male, adult man, tall"
    elif re.search(r"\b(1girl|girl|female|woman)\b", low):
        extra = "adult, mature female, adult woman, tall"
    else:
        extra = "adult, mature, tall"
    return ", ".join(tags(base, extra))


@dataclass
class ImageJob:
    prompt: str
    negative: str
    width: int
    height: int
    steps: int
    cfg: float
    seed: int
    checkpoint: str
    init_image: Optional[Path] = None   # para imagen -> imagen
    denoise: float = 1.0
    workflow: str = ""
    sampler: str = "euler_ancestral"
    scheduler: str = "normal"
    hires: float = 1.0            # > 1: segunda pasada a más resolución (hires fix)
    hires_denoise: float = 0.4
    hires_steps: int = 14


class ImageBackend(Protocol):
    def generate(self, job: ImageJob, dest: Path) -> dict: ...


# ------------------------------------------------------------------ grafo de ComfyUI

def build_graph(job: ImageJob, uploaded_name: Optional[str] = None) -> dict:
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": job.checkpoint}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": job.prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": job.negative, "clip": ["1", 1]}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": job.seed, "steps": job.steps, "cfg": job.cfg, "sampler_name": job.sampler,
            "scheduler": job.scheduler, "denoise": job.denoise}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "fabrica"}},
    }
    if job.hires > 1.0 and not uploaded_name:
        # Hires fix: se reescala la imagen y se repasa con denoise bajo. Añade detalle y
        # arregla caras/manos pequeñas sin cambiar la composición.
        g["9"] = {"class_type": "ImageScaleBy", "inputs": {"image": ["6", 0], "upscale_method": "lanczos",
                                                           "scale_by": job.hires}}
        g["10"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["9", 0], "vae": ["1", 2]}}
        g["11"] = {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["10", 0],
            "seed": job.seed, "steps": job.hires_steps, "cfg": job.cfg, "sampler_name": job.sampler,
            "scheduler": job.scheduler, "denoise": job.hires_denoise}}
        g["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["1", 2]}}
        g["7"]["inputs"]["images"] = ["12", 0]
    if uploaded_name:
        g["8"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_name}}
        g["4"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    else:
        g["4"] = {"class_type": "EmptyLatentImage", "inputs": {"width": job.width, "height": job.height,
                                                               "batch_size": 1}}
    return g


def apply_to_workflow(wf: dict, job: ImageJob) -> dict:
    """Rellena un workflow propio (formato API) con los datos del trabajo, por tipo de nodo."""
    wf = json.loads(json.dumps(wf))
    texts = [k for k, n in wf.items() if n.get("class_type") == "CLIPTextEncode"]
    for k, n in wf.items():
        ct, inp = n.get("class_type"), n.get("inputs", {})
        if ct == "CheckpointLoaderSimple":
            inp["ckpt_name"] = job.checkpoint
        elif ct == "KSampler":
            inp.update(seed=job.seed, steps=job.steps, cfg=job.cfg)
        elif ct == "EmptyLatentImage":
            inp.update(width=job.width, height=job.height)
    if texts:
        wf[texts[0]]["inputs"]["text"] = job.prompt
    if len(texts) > 1:
        wf[texts[1]]["inputs"]["text"] = job.negative
    return wf


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", Path(name).stem.lower())


def resolver_checkpoint(want: str, available: list[str]) -> Optional[str]:
    if want in available:
        return want
    w = _norm(want)
    exact = [a for a in available if _norm(a) == w]
    if exact:
        return exact[0]
    near = [a for a in available if w and (w in _norm(a) or _norm(a) in w) and _norm(a)]
    if len(near) == 1:
        return near[0]
    first = re.split(r"[^a-z0-9]+", Path(want).stem.lower())[0]
    by_word = [a for a in available if len(first) >= 4 and first in _norm(a)]
    return by_word[0] if len(by_word) == 1 else None


class ComfyBackend:
    def __init__(self, models, timeout: float = 600):
        self.models = models
        self.host = models.cfg.comfyui_host.rstrip("/")
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex

    def _ensure(self) -> None:
        from .comfyui_runtime import ensure_comfyui
        ensure_comfyui(self.models.cfg)

    def checkpoints(self) -> list[str]:
        try:
            with urllib.request.urlopen(f"{self.host}/object_info/CheckpointLoaderSimple", timeout=30) as r:
                return list(json.load(r)["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0])
        except (OSError, KeyError, ValueError):
            return []

    def _resolve(self, job: ImageJob) -> None:
        """Si el checkpoint pedido no está con ese nombre exacto, busca uno parecido
        (p. ej. 'noobai' en otra carpeta o con otra mayúscula)."""
        if not hasattr(self, "_ckpts"):
            self._ckpts = self.checkpoints()
        found = resolver_checkpoint(job.checkpoint, self._ckpts)
        if found:
            job.checkpoint = found
        elif self._ckpts:
            raise RuntimeError(f"ComfyUI no tiene el checkpoint '{job.checkpoint}'. Tiene: {', '.join(self._ckpts)}. "
                               "Descárgalo a ComfyUI/models/checkpoints o cambia el nombre en modelos.toml")

    def _upload(self, path: Path) -> str:
        boundary = uuid.uuid4().hex
        name = f"fabrica_{uuid.uuid4().hex[:8]}_{path.name}"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + path.read_bytes() + \
               (f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue"
                f"\r\n--{boundary}--\r\n").encode()
        req = urllib.request.Request(f"{self.host}/upload/image", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["name"]

    def generate(self, job: ImageJob, dest: Path) -> dict:
        self._ensure()
        self._resolve(job)
        t0 = time.time()
        wf_path = Path(job.workflow) if job.workflow else None
        if wf_path and not wf_path.is_absolute():
            wf_path = Path(__file__).resolve().parent.parent / wf_path
        if wf_path and wf_path.exists() and job.init_image is None:
            graph = apply_to_workflow(json.loads(wf_path.read_text(encoding="utf-8")), job)
        else:
            graph = build_graph(job, self._upload(job.init_image) if job.init_image else None)
        req = urllib.request.Request(f"{self.host}/prompt",
                                     data=json.dumps({"prompt": graph, "client_id": self.client_id}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                pid = json.load(r)["prompt_id"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"ComfyUI rechazó el trabajo: {e.read().decode(errors='replace')[:800]}")
        while True:
            if time.time() - t0 > self.timeout:
                raise RuntimeError(f"ComfyUI tardó más de {self.timeout:.0f}s en una imagen")
            time.sleep(1.0)
            with urllib.request.urlopen(f"{self.host}/history/{pid}", timeout=30) as r:
                hist = json.load(r).get(pid)
            if not hist:
                continue
            status = hist.get("status", {})
            if status.get("status_str") == "error":
                msgs = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                raise RuntimeError(f"ComfyUI falló: {json.dumps(msgs, ensure_ascii=False)[:800]}")
            images = [img for out in hist.get("outputs", {}).values() for img in out.get("images", [])]
            if images:
                img = images[0]
                q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder", ""),
                                            "type": img.get("type", "output")})
                dest.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(f"{self.host}/view?{q}", timeout=60) as r:
                    dest.write_bytes(r.read())
                return {"segundos": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ recorte de sprites

def cut_out(path: Path) -> str:
    """Quita el fondo de un sprite. Devuelve el método usado."""
    try:
        from rembg import remove  # type: ignore
        from PIL import Image
        img = Image.open(path)
        remove(img).save(path)
        return "rembg"
    except ImportError:
        pass
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return "ninguno (instala pillow o rembg)"
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    marker = (255, 0, 255, 0)
    for xy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (0, h // 2), (w - 1, h // 2)]:
        r, g, b, a = img.getpixel(xy)
        if a and r > 225 and g > 225 and b > 225:
            ImageDraw.floodfill(img, xy, marker, thresh=40)
    px = img.load()
    for y in range(h):
        for x in range(w):
            if px[x, y] == marker:
                px[x, y] = (255, 255, 255, 0)
    img.save(path)
    return "relleno blanco"


def new_seed() -> int:
    return random.randint(1, 2**31 - 1)
