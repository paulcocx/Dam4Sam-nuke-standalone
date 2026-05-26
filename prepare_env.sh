#!/usr/bin/env bash

# ==============================================================================
# ONLINE Přípravný skript pro DAM4SAM - Linux verze
#
# Tento skript vytvoří kompletní Conda prostředí, nainstaluje všechny
# závislosti z internetu a na konci ho zabalí pro offline distribuci.
# Spusťte ho ve složce DAM4SAM.
# ==============================================================================

set -e

# --- Konfigurace ---
CONDA_ENV_NAME="dam4sam_env_py311"
PYTHON_VERSION="3.11"
OUTPUT_ARCHIVE_NAME="packed_env_linux.tar.gz"

# --- Barvy a funkce ---
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info() { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[VAROVÁNÍ]${NC} $1"; }

# --- Hlavní logika ---
main() {
    clear
    info "================================================="
    info " Spouštím ONLINE přípravu prostředí DAM4SAM      "
    info "================================================="; echo

    if conda env list | grep -q "$CONDA_ENV_NAME"; then
        warn "Prostředí '$CONDA_ENV_NAME' již existuje."
        read -p "Chcete ho smazat a vytvořit znovu? [y/n]: " OVERWRITE
        if [[ "$OVERWRITE" == "y" || "$OVERWRITE" == "Y" ]]; then
            info "Mažu staré prostředí..."
            conda env remove -n "$CONDA_ENV_NAME" -y
        else
            info "Proces přerušen. Prostředí nebylo změněno."
            exit 0
        fi
    fi

    info "Vytvářím nové prostředí '$CONDA_ENV_NAME' s Pythonem $PYTHON_VERSION..."
    conda create -n "$CONDA_ENV_NAME" python=$PYTHON_VERSION -y

    info "Instaluji závislosti... (může to trvat několik minut)"
    conda run -n "$CONDA_ENV_NAME" pip install --upgrade pip
    conda run -n "$CONDA_ENV_NAME" pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    conda run -n "$CONDA_ENV_NAME" pip install -r ./requirements.txt
    conda run -n "$CONDA_ENV_NAME" pip install 'git+https://github.com/facebookresearch/segment-anything.git'
    conda run -n "$CONDA_ENV_NAME" python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

    info "Instalace závislostí dokončena."

    info "Balím nově vytvořené prostředí do archivu..."
    conda run -n "$CONDA_ENV_NAME" conda install -c conda-forge conda-pack -y

    # Vytvoříme cílovou složku pro archiv, pokud neexistuje
    mkdir -p ./linux

    conda run -n "$CONDA_ENV_NAME" conda pack -n "$CONDA_ENV_NAME" -o "./linux/$OUTPUT_ARCHIVE_NAME" --force

    echo
    info "================================================================"
    info " PŘÍPRAVA DOKONČENA!                                          "
    info "================================================================"
    info "Výsledný archiv byl uložen do: ./linux/$OUTPUT_ARCHIVE_NAME"
    info "Nyní můžete celou složku DAM4SAM zkopírovat na offline stroj"
    info "a tam spustit instalační skript 'install.sh'."
}

main