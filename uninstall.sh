#!/usr/bin/env bash

# ==============================================================================
# Odinstalační skript pro DAM4SAM - Linux verze
#
# Tento skript bezpečně odstraní všechny součásti aplikace:
# - Složku projektu z ~/.nuke
# - Záznam z Nuke menu.py
# - Conda prostředí
# ==============================================================================

# --- Konfigurace (měla by odpovídat instalačnímu skriptu) ---
NUKE_DIR="$HOME/.nuke"
PROJECT_DIR="$NUKE_DIR/DAM4SAM"
CONDA_ENV_NAME="dam4sam_env_final" # Název prostředí z posledního instalačního skriptu
NUKE_MENU_PY="$NUKE_DIR/menu.py"
LAUNCHER_FUNC_NAME="run_dam4sam_launcher"

# --- Barvy a funkce pro výpis ---
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'
info() { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[VAROVÁNÍ]${NC} $1"; }
error() { echo -e "${RED}[CHYBA]${NC} $1"; }

# --- Hlavní logika skriptu ---
main() {
    clear
    echo
    warn "================================================================"
    warn " POZOR: Tento skript trvale odstraní projekt DAM4SAM a jeho     "
    warn "        Conda prostředí. Tato akce je nevratná.               "
    warn "================================================================"
    echo
    read -p "Opravdu si přejete pokračovat? [y/n]: " CONFIRMATION
    if [[ "$CONFIRMATION" != "y" && "$CONFIRMATION" != "Y" ]]; then
        info "Odinstalace přerušena."
        exit 0
    fi
    echo

    # Krok 1: Odstranění složky projektu
    info "Krok 1: Odstraňuji složku projektu..."
    if [ -d "$PROJECT_DIR" ]; then
        rm -rf "$PROJECT_DIR"
        info "Složka '$PROJECT_DIR' byla úspěšně smazána."
    else
        warn "Složka '$PROJECT_DIR' nebyla nalezena, přeskakuji."
    fi

    # Krok 2: Odstranění Conda prostředí
    info "Krok 2: Odstraňuji Conda prostředí..."
    if conda env list | grep -q "$CONDA_ENV_NAME"; then
        conda env remove -n "$CONDA_ENV_NAME" --all -y
        info "Prostředí '$CONDA_ENV_NAME' bylo úspěšně smazáno."
    else
        warn "Prostředí '$CONDA_ENV_NAME' nebylo nalezeno, přeskakuji."
    fi

    # Krok 3: Vyčištění Nuke menu
    info "Krok 3: Čistím Nuke menu.py..."
    if [ -f "$NUKE_MENU_PY" ]; then
        # Zkontrolujeme, zda soubor obsahuje naše záznamy
        if grep -q "$LAUNCHER_FUNC_NAME" "$NUKE_MENU_PY"; then
            # Smažeme blok s definicí funkce
            sed -i '/# -- DAM4SAM Launcher --/,/# -- End DAM4SAM Launcher --/d' "$NUKE_MENU_PY"
            # Smažeme řádek, který přidává příkaz do menu
            sed -i "/ai_tools_menu.addCommand(\"DAM4SAM Segmentace\",/d" "$NUKE_MENU_PY"
            info "Záznamy pro DAM4SAM byly z '$NUKE_MENU_PY' odstraněny."
        else
            warn "Žádné záznamy pro DAM4SAM nebyly v '$NUKE_MENU_PY' nalezeny."
        fi
    else
        warn "Soubor '$NUKE_MENU_PY' neexistuje, není co čistit."
    fi

    echo
    info "========================================="
    info " ODINSTALACE ÚSPĚŠNĚ DOKONČENA!        "
    info "========================================="
    info "Pro plné projevení změn restartujte Nuke."
}

main