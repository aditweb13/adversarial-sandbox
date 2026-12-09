import time
from environment import SandboxEnv
from agents import HunterAgent, MalwareAgent
import numpy as np

np.random.seed(42)
env = SandboxEnv(num_nodes=20, max_steps=200)
obs = env.reset()
print("Initial positions:", env.agent_positions)

h1 = HunterAgent(name="hunter_1", obs_dim=81)
h2 = HunterAgent(name="hunter_2", obs_dim=81)
m = MalwareAgent(obs_dim=61)

# Run one episode with actual agents, measure timing
done = False
steps = 0
start = time.time()
while not done and steps < 200:
    a1 = h1.select_action(obs["hunter_1"])
    a2 = h2.select_action(obs["hunter_2"])
    am = m.select_action(obs["malware"])
    obs, r, done, info = env.step({"hunter_1": a1, "hunter_2": a2, "malware": am})
    h1.store_transition(obs["hunter_1"], a1, r["hunter_1"], obs["hunter_1"], done)
    h2.store_transition(obs["hunter_2"], a2, r["hunter_2"], obs["hunter_2"], done)
    m.store_transition(obs["malware"], am, r["malware"], obs["malware"], done)
    h1.train_step()
    h2.train_step()
    m.train_step()
    steps += 1
elapsed = time.time() - start

print(f"Episode ended at step {steps}, outcome={info.get('outcome')}")
print(f"Time: {elapsed:.2f}s for {steps} steps ({steps/elapsed:.0f} steps/sec)")

# Estimate for 1000 eps
total_steps_est = 1000 * steps
est_sec = total_steps_est / (steps/elapsed)
print(f"Estimate for 1000 eps: {est_sec/60:.1f} min")