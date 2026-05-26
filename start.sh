#!/bin/bash
# Univerzální spouštěč pro Linux
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
source "$DIR/env_lin/bin/activate"
echo "Spoustim aplikaci DAM4SAM..."
"$DIR/env_lin/bin/python" "$DIR/main.py"
conda deactivate