#!/usr/bin/env bash

# ==============================================================================
# ONLINE Instalační skript pro DAM4SAM - Linux verze
#
# Tento skript provede kompletní nastavení aplikace z internetu.
# ==============================================================================

set -e

# --- Konfigurace ---
CONDA_ENV_NAME="dam4sam_env_py311"
PYTHON_VERSION="3.11"

# --- Barvy a funkce ---
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info() { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[VAROVÁNÍ]${NC} $1"; }
error() { echo -e "${RED}[CHYBA]${NC} $1"; }

# --- Hlavní logika skriptu ---
main() {
    clear
    info "================================================="
    info " Spouštím ONLINE instalaci projektu DAM4SAM      "
    info "================================================="; echo

    SOURCE_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
    info "Zdrojová složka projektu: $SOURCE_DIR"

    # Krok 1: Kontrola závislostí
    info "Krok 1: Kontrola systémových závislostí..."
    if ! command -v conda &> /dev/null; then error "Příkaz 'conda' nebyl nalezen. Prosím, nainstalujte Anacondu nebo Minicondu." && exit 1; fi
    if ! command -v git &> /dev/null; then error "Příkaz 'git' nebyl nalezen. Prosím, nainstalujte git." && exit 1; fi
    if ! command -v wget &> /dev/null && ! command -v curl &> /dev/null; then error "Není nainstalován ani 'wget' ani 'curl'. Nemohu stáhnout modely." && exit 1; fi
    info "Závislosti jsou v pořádku."

    # Krok 2: Cíl instalace
    read -p "Chcete instalovat pro Nuke? (do složky ~/.nuke) [y/n]: " FOR_NUKE
    local DEST_DIR=""
    local IS_NUKE_INSTALL=false
    if [[ "$FOR_NUKE" == "y" || "$FOR_NUKE" == "Y" ]]; then
        DEST_DIR="$HOME/.nuke/DAM4SAM"; IS_NUKE_INSTALL=true
    else
        read -e -p "Zadejte prosím plnou cestu pro instalaci: " CUSTOM_PATH; DEST_DIR=$(eval echo "$CUSTOM_PATH")
    fi
    info "Cílová složka instalace: $DEST_DIR"
    if [ -d "$DEST_DIR" ]; then
        warn "Cílová složka '$DEST_DIR' již existuje."; read -p "Chcete ji přepsat? [y/n]: " OVERWRITE
        if [[ "$OVERWRITE" != "y" && "$OVERWRITE" != "Y" ]]; then info "Instalace přerušena."; exit 0; fi
        rm -rf "$DEST_DIR"
    fi
    info "Vytvářím cílovou složku a kopíruji soubory projektu..."
    mkdir -p "$DEST_DIR"
    rsync -a --exclude='install*.sh' "$SOURCE_DIR/" "$DEST_DIR/"
    info "Soubory aplikace úspěšně zkopírovány."

    # Krok 3: Vytvoření a instalace Conda prostředí
    info "Krok 3: Nastavení Conda prostředí s názvem '$CONDA_ENV_NAME'..."
    if conda env list | grep -q "$CONDA_ENV_NAME"; then
        warn "Prostředí '$CONDA_ENV_NAME' již existuje. Přeskakuji vytváření a instalaci závislostí."
    else
        info "Vytvářím nové prostředí s Pythonem $PYTHON_VERSION..."
        conda create -n "$CONDA_ENV_NAME" python=$PYTHON_VERSION -y
        info "Instaluji závislosti... (může to trvat několik minut)"
        conda run -n "$CONDA_ENV_NAME" pip install --upgrade pip
        conda run -n "$CONDA_ENV_NAME" pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        conda run -n "$CONDA_ENV_NAME" pip install -r "$DEST_DIR/requirements.txt"
        conda run -n "$CONDA_ENV_NAME" pip install 'git+https://github.com/facebookresearch/segment-anything.git'
        conda run -n "$CONDA_ENV_NAME" python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
        info "Instalace závislostí dokončena."
    fi

    # Krok 4: Stažení AI modelů
    info "Krok 4: Kontrola a stahování AI modelů..."
    CHECKPOINTS_DIR="$DEST_DIR/checkpoints"; mkdir -p "$CHECKPOINTS_DIR"
    download_file() {
        URL=$1; OUTPUT_PATH=$2; FILENAME=$(basename "$OUTPUT_PATH")
        if [ -f "$OUTPUT_PATH" ]; then info "Model '$FILENAME' již existuje."; else
            info "Stahuji '$FILENAME'..."; if command -v wget &> /dev/null; then wget -q --show-progress -O "$OUTPUT_PATH" "$URL"; else curl -L -o "$OUTPUT_PATH" "$URL"; fi
        fi
    }
    download_file "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" "$DEST_DIR/sam_vit_h_4b8939.pth"
    download_file "https://huggingface.co/hustvl/ViTMatte/resolve/main/ViTMatte_B_Com.pth" "$DEST_DIR/ViTMatte_B_Com.pth"
    download_file "https://dl.fbaipublicfiles.com/segment_anything_2/releases/models/sam2_hiera_l_21.pt" "$CHECKPOINTS_DIR/sam2.1_hiera_large.pt"
    info "Všechny modely jsou připraveny."

    # Krok 5: Nastavení spouštěcího skriptu a Nuke menu
    info "Nastavuji spouštěcí skript a oprávnění..."
    STARTER_SCRIPT_PATH="$DEST_DIR/start.sh"
    cat > "$STARTER_SCRIPT_PATH" << EOL
#!/usr/bin/env bash
DIR="\$( cd "\$( dirname "\${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
conda run -n $CONDA_ENV_NAME python "\$DIR/main.py"
EOL
    chmod +x "$STARTER_SCRIPT_PATH"

    if [ "$IS_NUKE_INSTALL" = true ]; then
        info "Integruji do Nuke menu..."
        # ... (zde je stejná bezpečná logika pro přidání do menu.py jako minule)
        NUKE_MENU_PY="$HOME/.nuke/menu.py"; LAUNCHER_FUNC_NAME="run_dam4sam_launcher"
        read -r -d '' LAUNCHER_CODE << EOM
# -- DAM4SAM Launcher --
def $LAUNCHER_FUNC_NAME():
    import os, subprocess, nuke, traceback
    try:
        project_dir = os.path.join(os.path.dirname(__file__), 'DAM4SAM')
        starter_script = os.path.join(project_dir, 'start.sh')
        if not os.path.isfile(starter_script): raise FileNotFoundError(f"Spousteci skript nebyl nalezen: {starter_script}")
        subprocess.Popen([starter_script], shell=False, cwd=project_dir)
    except Exception as e: nuke.message(f"Chyba pri spousteni DAM4SAM:\\n{traceback.format_exc()}")
# -- End DAM4SAM Launcher --
EOM
        touch "$NUKE_MENU_PY"
        if ! grep -q "$LAUNCHER_FUNC_NAME" "$NUKE_MENU_PY"; then
            info "Přidávám spouštěč do $NUKE_MENU_PY..."
            echo -e "$LAUNCHER_CODE\n" | cat - "$NUKE_MENU_PY" > temp && mv temp "$NUKE_MENU_PY"
            echo -e "\ntry:\n    ai_tools_menu = nuke.menu(\"Nuke\").menu(\"AITools\")\n    if not ai_tools_menu: ai_tools_menu = nuke.menu(\"Nuke\").addMenu(\"AITools\")\n    ai_tools_menu.addCommand(\"DAM4SAM Segmentace\", \"$LAUNCHER_FUNC_NAME()\", \"shift+d\")\nexcept Exception as e:\n    print(f'Chyba pri pridavani DAM4SAM do menu: {e}')" >> "$NUKE_MENU_PY"
        fi
    fi

    echo
    info "========================================="
    info " INSTALACE ÚSPĚŠNĚ DOKONČENA!          "
    info "========================================="
}

main