#!/usr/bin/env bash
# run.sh — Full setup and launch for ASTRAM
# Usage: bash run.sh [--skip-train]

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'

echo -e "${GREEN}=====================================${NC}"
echo -e "${GREEN}  ASTRAM — Starting up              ${NC}"
echo -e "${GREEN}=====================================${NC}"

# 1. Install Python deps
echo -e "\n${YELLOW}[1/4] Installing Python dependencies...${NC}"
pip install -r requirements.txt -q

# 2. Prepare data
if [ ! -f data/events.csv ]; then
  echo -e "\n${YELLOW}[2/4] Preparing data...${NC}"
  python prepare_data.py
else
  echo -e "\n${YELLOW}[2/4] data/events.csv already present — skipping copy.${NC}"
fi

# 3. Train models (unless --skip-train)
if [[ "$1" != "--skip-train" ]]; then
  echo -e "\n${YELLOW}[3/4] Training ML models...${NC}"
  python models/train_forecast_model.py

  echo -e "\n${YELLOW}     Running post-event learning pipeline...${NC}"
  python -c "
import sys; sys.path.insert(0,'.')
from models.post_event_learning import run_post_event_pipeline
run_post_event_pipeline('data/events.csv', retrain=False)
"
else
  echo -e "\n${YELLOW}[3/4] Skipping model training (--skip-train).${NC}"
fi

# 4. Start API
echo -e "\n${YELLOW}[4/4] Starting FastAPI server on http://localhost:8000${NC}"
echo -e "      Swagger docs: http://localhost:8000/docs\n"
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
