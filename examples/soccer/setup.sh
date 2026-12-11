#!/bin/bash
set -euo pipefail

# Get the directory where the script is located
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Check if 'data' directory does not exist and then create it
if [[ ! -e $DIR/data ]]; then
    mkdir "$DIR/data"
else
    echo "'data' directory already exists."
fi

# Git Bash may not include Python's Scripts directory on PATH. Fall back to
# running the installed gdown module with the active Python interpreter.
if command -v gdown >/dev/null 2>&1; then
    GDOWN=(gdown)
elif command -v python >/dev/null 2>&1 && python -m gdown -V >/dev/null 2>&1; then
    GDOWN=(python -m gdown)
elif command -v py >/dev/null 2>&1 && py -m gdown -V >/dev/null 2>&1; then
    GDOWN=(py -m gdown)
else
    echo "gdown was not found. Install it with: python -m pip install gdown" >&2
    exit 1
fi

# download the models
"${GDOWN[@]}" -O "$DIR/data/football-ball-detection.pt" "https://drive.google.com/uc?id=1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V"
"${GDOWN[@]}" -O "$DIR/data/football-player-detection.pt" "https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q"
"${GDOWN[@]}" -O "$DIR/data/football-pitch-detection.pt" "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf"

# download the videos
"${GDOWN[@]}" -O "$DIR/data/0bfacc_0.mp4" "https://drive.google.com/uc?id=12TqauVZ9tLAv8kWxTTBFWtgt2hN4_ZF"
"${GDOWN[@]}" -O "$DIR/data/2e57b9_0.mp4" "https://drive.google.com/uc?id=19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf"
"${GDOWN[@]}" -O "$DIR/data/08fd33_0.mp4" "https://drive.google.com/uc?id=1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-"
"${GDOWN[@]}" -O "$DIR/data/573e61_0.mp4" "https://drive.google.com/uc?id=1yYPKuXbHsCxqjA9G-S6aeR2Kcnos8RPU"
"${GDOWN[@]}" -O "$DIR/data/121364_0.mp4" "https://drive.google.com/uc?id=1vVwjW1dE1drIdd4ZSILfbCGPD4weoNiu"
