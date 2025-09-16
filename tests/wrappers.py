import gymnasium as gym
from gymnasium import spaces
import numpy as np
from environments.wrappers import VariBadWrapper  # adjust path as needed

# --- Create dummy environment ---
class DummyTaskEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.current_step = 0
        self.max_steps = 3  # length of each MDP episode
        self._max_episode_steps = self.max_steps  # needed for BAMDP horizon
        self.task_id = None

    def reset(self):
        self.current_step = 0
        obs = np.zeros(self.observation_space.shape)
        info = {}
        return obs, info

    def step(self, action):
        self.current_step += 1
        obs = np.random.randn(*self.observation_space.shape)
        reward = 1.0
        terminated = self.current_step >= self.max_steps
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info

    def reset_task(self, task=None):
        self.task_id = task


# --- Wrap environment ---
env = DummyTaskEnv()
wrapped_env = VariBadWrapper(env, episodes_per_task=2)  # 2 MDP episodes per BAMDP

# --- Run multiple BAMDP tasks ---
num_tasks = 2
for task_id in range(num_tasks):
    print(f"\n=== Starting BAMDP Task {task_id} ===")
    obs, info = wrapped_env.reset(task=task_id)

    # --- Reset episode_count at BAMDP start ---
    wrapped_env.episode_count = 0

    print("Initial obs:", obs)
    
    done_bamdp = False
    step_num = 0
    while not done_bamdp:
        action = np.array([0.0])  # dummy normalized action
        next_obs, reward, done_bamdp, truncated, info = wrapped_env.step(action)
        step_num += 1

        # --- Checks ---
        assert isinstance(next_obs, np.ndarray), "Observation must be np.ndarray"
        assert 'done_mdp' in info, "done_mdp flag missing in info"
        # now safe: episode_count never exceeds episodes_per_task
        assert wrapped_env.episode_count <= wrapped_env.episodes_per_task, "episode_count exceeded"
        assert step_num <= wrapped_env.horizon_bamdp, "step_count exceeded BAMDP horizon"

        print(f"Step {step_num}: obs={next_obs}, done_mdp={info['done_mdp']}, done_bamdp={done_bamdp}")

    # Optional: check BAMDP counters after task
    assert wrapped_env.episode_count == wrapped_env.episodes_per_task, "BAMDP did not complete all episodes"
    print(f"BAMDP Task {task_id} finished: total steps={wrapped_env.step_count_bamdp}")

print("\nAll BAMDP tasks passed the basic tests!")
