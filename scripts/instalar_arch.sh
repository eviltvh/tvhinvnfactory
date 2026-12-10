#!/usr/bin/env bash
# Fase 0 en Arch Linux (o derivadas: EndeavourOS, Manjaro, CachyOS...).
#
# Instala lo que necesita la fábrica, sin tocar nada que ya tengas:
#   1. Ollama con CUDA (paquete ollama-cuda de los repos oficiales) como servicio.
#   2. uv, git y herramientas básicas.
#   3. ComfyUI en ~/ai/ComfyUI con su propio entorno de Python 3.12 y PyTorch CUDA.
#   4. Ren'Py SDK en ~/ai/renpy-<versión>-sdk.
#   5. El entorno de la fábrica (.venv del repo) y los modelos de modelos.toml.
#
# Cada paso pregunta antes de hacer nada. Uso:
#   bash scripts/instalar_arch.sh            # interactivo
#   bash scripts/instalar_arch.sh --si       # responde "sí" a todo
#
# NO instala drivers de NVIDIA: si `nvidia-smi` no funciona, instálalos primero
# siguiendo la guía de tu distro (wiki.archlinux.org/title/NVIDIA) y reinicia.
set -euo pipefail

RENPY_VERSION="${RENPY_VERSION:-8.5.3}"
AI_DIR="${AI_DIR:-$HOME/ai}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
YES=0; [[ "${1:-}" == "--si" ]] && YES=1

ok()   { printf '\e[32m[ok]\e[0m %s\n' "$*"; }
info() { printf '\e[36m[..]\e[0m %s\n' "$*"; }
warn() { printf '\e[33m[!!]\e[0m %s\n' "$*"; }
ask()  { [[ $YES == 1 ]] && return 0; read -r -p "$1 [s/N] " r; [[ "$r" =~ ^[sSyY]$ ]]; }

# ------------------------------------------------------------ 0. GPU
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  ok "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
else
  warn "nvidia-smi no funciona. Instala el driver de NVIDIA, reinicia y vuelve a ejecutar este script."
  exit 1
fi

# ------------------------------------------------------------ 1. paquetes
PKGS=(git uv python ollama-cuda curl tar bzip2)
MISSING=()
for p in "${PKGS[@]}"; do pacman -Qi "$p" >/dev/null 2>&1 || MISSING+=("$p"); done
if (( ${#MISSING[@]} )); then
  if ask "Instalar con pacman: ${MISSING[*]}?"; then sudo pacman -S --needed "${MISSING[@]}"; fi
else
  ok "Paquetes: ${PKGS[*]}"
fi

if ! systemctl is-active --quiet ollama; then
  if ask "Activar el servicio de Ollama (arranca con el sistema)?"; then sudo systemctl enable --now ollama; fi
fi
systemctl is-active --quiet ollama && ok "Ollama en marcha"

mkdir -p "$AI_DIR"

# ------------------------------------------------------------ 2. ComfyUI
COMFY="$AI_DIR/ComfyUI"
if [[ ! -d "$COMFY" ]]; then
  if ask "Instalar ComfyUI en $COMFY (git clone + Python 3.12 + PyTorch CUDA, ~5 GB)?"; then
    git clone https://github.com/comfyanonymous/ComfyUI "$COMFY"
    (cd "$COMFY" && uv venv --python 3.12 .venv \
      && uv pip install --python .venv torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 \
      && uv pip install --python .venv -r requirements.txt)
    cat > "$AI_DIR/comfyui.sh" <<EOS
#!/usr/bin/env bash
# Arranca ComfyUI para la fábrica (API en http://127.0.0.1:8188)
cd "$COMFY" && exec .venv/bin/python main.py --listen 127.0.0.1 --port 8188 "\$@"
EOS
    chmod +x "$AI_DIR/comfyui.sh"
    ok "ComfyUI instalado. Arráncalo con: $AI_DIR/comfyui.sh"
  fi
else
  ok "ComfyUI ya está en $COMFY"
fi

# ------------------------------------------------------------ 3. Ren'Py SDK
SDK="$AI_DIR/renpy-$RENPY_VERSION-sdk"
if [[ ! -x "$SDK/renpy.sh" ]]; then
  if ask "Descargar Ren'Py $RENPY_VERSION SDK de renpy.org (~150 MB) en $AI_DIR?"; then
    curl -fL "https://www.renpy.org/dl/$RENPY_VERSION/renpy-$RENPY_VERSION-sdk.tar.bz2" -o "/tmp/renpy-$RENPY_VERSION-sdk.tar.bz2"
    tar -xjf "/tmp/renpy-$RENPY_VERSION-sdk.tar.bz2" -C "$AI_DIR"
    rm "/tmp/renpy-$RENPY_VERSION-sdk.tar.bz2"
    ok "Ren'Py en $SDK"
  fi
else
  ok "Ren'Py ya está en $SDK"
fi

# ------------------------------------------------------------ 4. la fábrica
if [[ ! -d "$REPO_DIR/.venv" ]]; then
  if ask "Crear el entorno de la fábrica en $REPO_DIR/.venv?"; then
    (cd "$REPO_DIR" && uv venv --python 3.12 .venv && uv pip install --python .venv -e ".[dev]")
  fi
fi
if [[ -x "$SDK/renpy.sh" ]] && ! grep -q "^RENPY_SDK=" "$REPO_DIR/.env" 2>/dev/null; then
  echo "RENPY_SDK=$SDK" >> "$REPO_DIR/.env"
  ok "Ruta del SDK guardada en .env (la fábrica la lee sola)"
fi

# ------------------------------------------------------------ 5. modelos de texto
if systemctl is-active --quiet ollama && [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
  MODELS=$("$REPO_DIR/.venv/bin/python" -c "
from factory.models import load_models
m = load_models(None)
print(' '.join(sorted({m.llm_for(r)[1].nombre for r in m.cfg.roles})))")
  for name in $MODELS; do
    if ollama list | awk '{print $1}' | grep -qx "$name"; then ok "Modelo $name"
    elif ask "Descargar $name con Ollama?"; then ollama pull "$name"; fi
  done
fi

echo
info "Los checkpoints de imagen (Illustrious XL) se descargan a mano en $COMFY/models/checkpoints"
info "y su nombre de archivo va en modelos.toml ([imagen.illustrious] checkpoint = ...)."
info "Comprueba todo con:  .venv/bin/python -m factory doctor examples/demo"
