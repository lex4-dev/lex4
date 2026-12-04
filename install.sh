#!/usr/bin/env bash
# Lex4 1-line CLI installer for NVIDIA DGX Spark (Ubuntu 24.04 ARM64 / Linux / macOS).
# Zero Python dependencies (stdlib-only): copies `lex4` into ~/.local/share/lex4/src
# and creates ~/.local/bin/lex4 — works in <1s without pip, venv, or PEP 668 conflicts.
set -euo pipefail

REPO_URL="${LEX4_REPO_URL:-https://github.com/lex4-dev/lex4.git}"
INSTALL_DIR="${LEX4_HOME:-$HOME/.local/share/lex4}"
SRC_DIR="$INSTALL_DIR/src"
BIN_DIR="$HOME/.local/bin"

echo "Installing Lex4 CLI..."
mkdir -p "$INSTALL_DIR" "$BIN_DIR"

if [[ -f "./pyproject.toml" ]] && [[ -d "./lex4" ]] && grep -q 'name = "lex4"' ./pyproject.toml 2>/dev/null; then
  rm -rf "$SRC_DIR"
  mkdir -p "$SRC_DIR"
  cp -a ./lex4 "$SRC_DIR/lex4"
  [[ -d ./docker ]] && cp -a ./docker "$SRC_DIR/docker"
else
  if [[ -d "$SRC_DIR/.git" ]]; then
    git -C "$SRC_DIR" pull --ff-only
  else
    rm -rf "$SRC_DIR"
    git clone --depth 1 "$REPO_URL" "$SRC_DIR"
  fi
fi

cat > "$BIN_DIR/lex4" <<EOF
#!/usr/bin/env bash
export PYTHONPATH="${SRC_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
exec python3 -m lex4.cli "\$@"
EOF
chmod +x "$BIN_DIR/lex4"

cat > "$BIN_DIR/lex4-proxy" <<EOF
#!/usr/bin/env bash
export PYTHONPATH="${SRC_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
exec python3 -m lex4.proxy "\$@"
EOF
chmod +x "$BIN_DIR/lex4-proxy"

echo "Installed: $BIN_DIR/lex4"
if ! echo ":$PATH:" | grep -q ":$BIN_DIR:"; then
  echo ""
  echo "Add ~/.local/bin to your PATH if 'lex4' is not found:"
  echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
fi
echo ""
echo "Next steps:"
echo "  lex4 doctor"
echo "  lex4 up --preset balanced"
