import sys
import threading
import time
import requests

sys.path.insert(0, r'C:\Users\WIN11\Downloads\3 Agents\project')

import config
config.NUM_EPISODES = 10
config.SAVE_CHECKPOINT_EVERY = 100
config.LIVE_RENDER_EVERY_N_EPISODES = 0

import train
from dashboard import dashboard_state

# Start dashboard
dashboard_thread = threading.Thread(target=train.run_server, daemon=True)
dashboard_thread.start()
time.sleep(2)

# Run training with dashboard
print("Starting training...")
train.main(num_episodes=10, enable_dashboard=True)

# Check state after
time.sleep(1)
try:
    r = requests.get('http://localhost:8050/state', timeout=2)
    print("State:", r.json())
except Exception as e:
    print("State error:", e)

# Check metrics
try:
    r = requests.get('http://localhost:8050/metrics', timeout=2)
    print("Metrics keys:", list(r.json().keys()))
except Exception as e:
    print("Metrics error:", e)