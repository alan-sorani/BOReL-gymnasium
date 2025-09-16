import gymnasium as gym
import numpy as np
from gymnasium import spaces, Wrapper

class VariBadWrapper(Wrapper):
    def __init__(
        self,
        env,
        episodes_per_task,
    ):
        """
        Wrapper for gymnasium.Environment objects which creates a multi-episode BAMDP around a one-episode MDP. This includes the following functionalities.
        1. Adjusted horizon H^+ for the BAMDP.
        2. Resetting the tasks.
        3. Normalized actions, in the case of continuous action spaces.
        4. Addition of timestep or done info to the state, which might be needed to make the states Markovian.
        """

        super().__init__(env)

        # if continuous actions, rescale them to be in [-1, 1]
        if isinstance(self.env.action_space, gym.spaces.Box):
            self._normalize_actions = True
        else:
            self._normalize_actions = False

        if episodes_per_task > 1:
            self.add_done_info = True
        else:
            self.add_done_info = False

        if self.add_done_info:
            if isinstance(self.observation_space, spaces.Box):
                if len(self.observation_space.shape) > 1:
                    raise ValueError  # can't add additional info for obs of more than 1D
                self.observation_space = spaces.Box(low=np.array([*self.observation_space.low, 0]), 
                                                    high=np.array([*self.observation_space.high, 1]),
                                                    dtype=np.float64)
            else:
                # TODO: Implement the use of done_info for general observation spaces using dictionaries with value "done_flag".
                raise NotImplementedError

        # calculate horizon length H^+
        self.episodes_per_task = episodes_per_task
        # counts the number of episodes
        self.episode_count = 0

        # count timesteps in BAMDP
        self.step_count_bamdp = 0.0
        # the horizon in the BAMDP is the one in the MDP times the number of episodes per task,
        # and if we train a policy that maximises the return over all episodes
        # we add transitions to the reset start in-between episodes
        if hasattr(self.env, "_max_episode_steps"):
            max_steps = self.env._max_episode_steps
        else:
            max_steps = self.env.unwrapped._max_episode_steps

        # add dummy episodes in-between regular episodes for resetting the MDP
        self.horizon_bamdp = episodes_per_task * max_steps + (episodes_per_task - 1)

        # this tells us if we have reached the horizon in the underlying MDP, which is True at the start as we reset the environment before the first MDP
        self.done_mdp = True

    def reset(self, task=None):
        """ Resets the BAMDP """
        
        # reset task
        self.env.reset_task(task)

        # reset the BAMDP
        try:
            obs, info = self.env.reset()
        except AttributeError:
            obs, info = self.env.unwrapped.reset()

        self.done_mdp = False

        return obs, info
    
    def reset_mdp(self):
        obs, info = self.env.reset()
        if self.add_done_info:
            obs = np.concatenate((obs, [0.0]))
        self.done_mdp = False
        return obs, info

    def step(self, action):
        if self._normalize_actions: # from [-1, 1] to [lower_bound, upper_bound]
            lower_bound = self.env.action_space.low
            upper_bound = self.env.action_space.high
            # linearly rescaling the action to mid_point + action * (upper_bounded-lower_bound)/2
            action = lower_bound + (action + 1.0) * 0.5 * (upper_bound - lower_bound)
            # clip the action to avoid actions outside of range due to rounding errors)
            action = np.clip(action, lower_bound, upper_bound)

        # take an environment step in the inner MDP
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        self.done_mdp = terminated or truncated

        info['done_mdp'] = self.done_mdp

        if self.add_done_info:
            next_obs = np.concatenate((next_obs, [float(self.done_mdp)]))

        self.step_count_bamdp += 1
        # if we want to maximise performance over multiple episodes,
        # only say "done" when we collected enough episodes in this task
        done_bamdp = False
        if self.done_mdp:
            self.episode_count += 1
            if self.episode_count == self.episodes_per_task:
                done_bamdp = True

        if self.done_mdp and not done_bamdp:
            info['start_state'] = self.reset_mdp()

        return next_obs, reward, done_bamdp, truncated, info

