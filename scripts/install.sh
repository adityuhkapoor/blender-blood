#!/usr/bin/env bash
set -euo pipefail

# Installs `blender-blood` atomically to $INSTALL_DIR (default: ~/.local/bin).
# By default, existing `blender` binaries and `/Applications/Blender.app` are NEVER modified.
#
# Optional flags:
#   --replace-path-shims   Back up existing `$INSTALL_DIR/blender` to `blender.real`
#                          and symlink `$INSTALL_DIR/blender -> blender-blood`.
#   --restore-path-shims   Restore `$INSTALL_DIR/blender.real` back to `$INSTALL_DIR/blender`.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_SRC="$ROOT/build/blender-blood"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
REPLACE_SHIMS=0
RESTORE_SHIMS=0

for arg in "$@"; do
    case "$arg" in
        --replace-path-shims) REPLACE_SHIMS=1 ;;
        --restore-path-shims) RESTORE_SHIMS=1 ;;
        -h|--help)
            echo "Usage: $0 [--replace-path-shims | --restore-path-shims]"
            exit 0
            ;;
        *)
            echo "error: unknown flag: $arg" >&2
            exit 2
            ;;
    esac
done

if [ "$RESTORE_SHIMS" = "1" ]; then
    if [ -e "$INSTALL_DIR/blender.real" ]; then
        rm -f "$INSTALL_DIR/blender"
        mv "$INSTALL_DIR/blender.real" "$INSTALL_DIR/blender"
        echo "Restored $INSTALL_DIR/blender from $INSTALL_DIR/blender.real"
    else
        echo "No backup found at $INSTALL_DIR/blender.real" >&2
        exit 1
    fi
    exit 0
fi

if [ ! -x "$BIN_SRC" ]; then
    "$ROOT/scripts/build.sh"
fi

mkdir -p "$INSTALL_DIR"
TMP_BIN="$INSTALL_DIR/.blender-blood.tmp.$$"
cp "$BIN_SRC" "$TMP_BIN"
chmod 755 "$TMP_BIN"
mv -f "$TMP_BIN" "$INSTALL_DIR/blender-blood"
echo "Installed blender-blood atomically to $INSTALL_DIR/blender-blood"
"$INSTALL_DIR/blender-blood" --version

if [ "$REPLACE_SHIMS" = "1" ]; then
    SHIM="$INSTALL_DIR/blender"
    BACKUP="$INSTALL_DIR/blender.real"
    if [ -e "$SHIM" ] || [ -L "$SHIM" ]; then
        target="$(readlink "$SHIM" 2>/dev/null || true)"
        if [ "$target" != "$INSTALL_DIR/blender-blood" ] && [ "$target" != "blender-blood" ]; then
            if [ ! -e "$BACKUP" ]; then
                mv "$SHIM" "$BACKUP"
                echo "Backed up existing blender to $BACKUP"
            else
                rm -f "$SHIM"
            fi
        else
            rm -f "$SHIM"
        fi
    fi
    ln -sf "$INSTALL_DIR/blender-blood" "$SHIM"
    echo "Linked $SHIM -> $INSTALL_DIR/blender-blood (fallback: $BACKUP)"
fi
