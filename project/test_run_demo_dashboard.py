import sys
import threading
import time
import requests

sys.path.insert(0, r'C:\Users\WIN11\Downloads\3 Agents\project')

import config
config.NUM_EPISODES = 3
config.SAVE_CHECKPOINT_EVERY = 100
config.LIVE_RENDER_EVERY_N_EPISODES = 0

import run_demo

# Run demo with dashboard
dashboard_thread = threading.Thread(target=run_demo.run_server, daemon=True)
dashboard_thread.start()
time.sleep(2)

# Test state endpoint
try:
    r = requests.get('http://localhost:8050/state', timeout=2)
    print("State:", r.status_code)
except Exception as e:
    print("State error:", e)

# Run demo with proper sys.argv
sys.argv = ['run_demo.py', '--frozen', '--episodes', '3', '--dashboard']
run_demo.main()

# Check state after
time.sleep(1)
try:
    r = requests.get('http://localhost:8050/state', timeout=2)
    print("State after:", r.status_code)
except Exception as e:
    print("State after error:", e)