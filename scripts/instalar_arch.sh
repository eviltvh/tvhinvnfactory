#!/usr/bin/env bash
# Fase 0 en Arch Linux (o derivadas: EndeavourOS, Manjaro, CachyOS...).
#
# Instala lo que necesita la fábrica, sin tocar nada que ya tengas:
#   1. Ollama con CUDA (paquete ollama-cuda). Sin servicio: la fábrica lo arranca cuando lo necesita.
#   2. uv, git y herramientas básicas.
#   3. ComfyUI en ~/ai/ComfyUI con su propio entorno de Python 3.12 y PyTorch CUDA.
#   4. Ren'Py SDK en ~/ai/renpy-<versión>-sdk.
#   5. El entorno de la fábrica (.venv del repo), el comando pynvl y los modelos de modelos.toml.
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

# Ollama no necesita estar siempre activo: la fábrica lo arranca bajo demanda
# (ollama_auto en modelos.toml) y lo apaga al terminar.
if systemctl is-enabled --quiet ollama 2>/dev/null; then
  info "El servicio ollama está activado. No hace falta; si quieres que solo corra con la fábrica:"
  info "  sudo systemctl disable --now ollama"
fi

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
# pynvl: el Python del entorno sin activar el venv
mkdir -p "$HOME/.local/bin"
chmod +x "$REPO_DIR/scripts/pynvl"   # por si se copió sin permiso de ejecución
if [[ ! -e "$HOME/.local/bin/pynvl" ]]; then
  ln -s "$REPO_DIR/scripts/pynvl" "$HOME/.local/bin/pynvl"
  ok "Comando pynvl instalado en ~/.local/bin"
fi
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) warn "Añade ~/.local/bin a tu PATH (p. ej. en ~/.bashrc o ~/.zshrc)";; esac

if [[ -x "$SDK/renpy.sh" ]] && ! grep -q "^RENPY_SDK=" "$REPO_DIR/.env" 2>/dev/null; then
  echo "RENPY_SDK=$SDK" >> "$REPO_DIR/.env"
  ok "Ruta del SDK guardada en .env (la fábrica la lee sola)"
fi

# ------------------------------------------------------------ 5. modelos de texto
# `factory modelos ... verificar` arranca Ollama solo si hace falta y lo apaga al terminar.
if [[ -x "$REPO_DIR/.venv/bin/python" ]] && command -v ollama >/dev/null; then
  MODELS=$("$REPO_DIR/.venv/bin/python" -c "
from factory.models import load_models
m = load_models(None)
print(' '.join(sorted({m.llm_for(r)[1].nombre for r in m.cfg.roles})))")
  if ask "Descargar los modelos de texto ($MODELS)? Son varios GB"; then
    "$REPO_DIR/.venv/bin/python" - "$MODELS" <<'PY'
import subprocess, sys
from factory.ollama_runtime import ensure_ollama
ensure_ollama()          # arranca Ollama solo mientras descarga
for name in sys.argv[1].split():
    subprocess.run(["ollama", "pull", name], check=False)
PY
  fi
fi

echo
info "Los checkpoints de imagen (Illustrious XL) se descargan a mano en $COMFY/models/checkpoints"
info "y su nombre de archivo va en modelos.toml ([imagen.illustrious] checkpoint = ...)."
info "Comprueba todo con:  pynvl -m factory doctor examples/demo"
