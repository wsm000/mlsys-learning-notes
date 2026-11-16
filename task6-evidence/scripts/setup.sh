#!/bin/bash
set -u
mkdir -p ~/minisgl-task6-work ~/minisgl-task6-evidence ~/minisgl-task6-evidence/figures
cd ~/mini-sglang
~/mini-sglang/.venv/bin/python -c "import minisgl; print('minisgl path:', list(minisgl.__path__))"
~/mini-sglang/.venv/bin/python -c "import httpx; print('httpx', httpx.__version__)"
echo SETUP_OK
