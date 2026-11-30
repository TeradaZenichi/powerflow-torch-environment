"""Gymnasium interface with explicitly selected observation paths and dispatch slots."""
import gymnasium as gym
import numpy as np

from .named import NamedEnvironment


class GymAdapter(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env, observation_paths, actions):
        """Each action entry is (kind, ID, phase or None, P bounds, Q bounds) in pu."""
        self.env = NamedEnvironment(env)
        self.paths = tuple(tuple(path) for path in observation_paths)
        self.actions = tuple(actions)
        if not self.paths or not self.actions:
            raise ValueError("Supply explicit observation paths and action slots")
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(self.paths),), np.float64)
        lower = [value[0] for _, _, _, p, q in self.actions for value in (p, q)]
        upper = [value[1] for _, _, _, p, q in self.actions for value in (p, q)]
        self.action_space = gym.spaces.Box(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float),
                                           dtype=np.float64)

    def _encode(self, observation):
        values = []
        for path in self.paths:
            value = observation
            for key in path:
                value = value[key]
            values.append(value)
        return np.asarray(values, dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.action_space.seed(seed)
        observation, info = self.env.reset(seed=seed, options=options)
        return self._encode(observation), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if not self.action_space.contains(action):
            raise ValueError("Action is outside the declared Gym space")
        requested = {}
        for (kind, id_, phase, _, _), (p, q) in zip(self.actions, action.reshape(-1, 2)):
            group = requested.setdefault(kind, {})
            field = "generation_pu" if kind == "pv" else "p_net_pu"
            if phase is None:
                group[id_] = {field: float(p), "q_injection_pu": float(q)}
            else:
                command = group.setdefault(id_, {field: {}, "q_injection_pu": {}})
                command[field][phase] = float(p)
                command["q_injection_pu"][phase] = float(q)
        observation, reward, ended, failed, info = self.env.step(requested)
        observation = observation or info["terminal_observation"] or info["observation_before"]
        return self._encode(observation), reward, ended, failed, info

    def close(self):
        self.env.close()
