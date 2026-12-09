import time
from environment import SandboxEnv
import numpy as np

np.random.seed(42)
env = SandboxEnv(num_nodes=20, max_steps=200)
obs = env.reset()
done = False
steps = 0
total_steps = 0
ep_count = 0
start = time.time()

while ep_count < 20:
    done = False
    steps = 0
    while not done and steps < 200:
        actions = {
            'hunter_1': np.random.randint(0, 13),
            'hunter_2': np.random.randint(0, 13),
            'malware': np.random.randint(0, 12),
        }
        obs, r, done, info = env.step(actions)
        steps += 1
        total_steps += 1
    ep_count += 1

elapsed = time.time() - start
rate = total_steps / elapsed
print(f'{ep_count} episodes, {total_steps} steps, {elapsed:.1f}s')
print(f'Rate: {rate:.0f} steps/sec')
est_1000 = (1000 * 200) / rate
print(f'est 1000 eps: {est_1000/60:.1f} min')