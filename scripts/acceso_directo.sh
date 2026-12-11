#!/usr/bin/env bash
# Crea "Fábrica de novelas" en el menú de aplicaciones: un clic abre el panel en el navegador.
#   bash scripts/acceso_directo.sh
set -euo pipefail
REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
DEST="${XDG_DATA_HOME:-$HOME/.local/share}/applications/fabrica-novelas.desktop"
mkdir -p "$(dirname "$DEST")"
cat > "$DEST" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Fábrica de novelas
Comment=Panel de la fábrica local de novelas visuales
Exec=bash -c 'cd "$REPO" && "$REPO/scripts/pynvl" -m factory panel'
Icon=accessories-text-editor
Terminal=false
Categories=Development;Game;
DESKTOP
chmod +x "$DEST"
command -v update-desktop-database >/dev/null && update-desktop-database "$(dirname "$DEST")" >/dev/null 2>&1 || true
echo "Listo: busca «Fábrica de novelas» en el menú de aplicaciones."
