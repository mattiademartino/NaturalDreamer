import gymnasium as gym
import numpy as np
from utils import resolveObservationType

def getEnvProperties(env):
    assert isinstance(env.action_space, gym.spaces.Box), "Sorry, supporting only continuous action space for now"
    observationShape = env.observation_space.shape
    actionSize = env.action_space.shape[0]
    actionLow = env.action_space.low.tolist()
    actionHigh = env.action_space.high.tolist()
    return observationShape, actionSize, actionLow, actionHigh

def makeEnv(environmentName, observationType="auto", imageSize=64, renderMode=None):
    # Image envs (H, W, C) are resized and converted to (C, H, W) in [0, 1]. Vector envs are only cast to float32.
    env = gym.make(environmentName, render_mode=renderMode)
    assert isinstance(env.observation_space, gym.spaces.Box), "Sorry, supporting only Box observation spaces for now"
    if resolveObservationType(env.observation_space.shape, observationType) == "image":
        env = GymPixelsProcessingWrapper(gym.wrappers.ResizeObservation(env, (imageSize, imageSize)))
    else:
        env = VectorObservationWrapper(env)
    return CleanGymWrapper(env)

class GymPixelsProcessingWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        observationSpace = self.observation_space
        newObsShape = observationSpace.shape[-1:] + observationSpace.shape[:2]
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=newObsShape, dtype=np.float32)

    def observation(self, observation):
        observation = np.transpose(observation, (2, 0, 1))/255.0
        return observation

class VectorObservationWrapper(gym.ObservationWrapper):
    # No normalization here: the MLP encoder applies symlog to its inputs.
    def __init__(self, env):
        super().__init__(env)
        observationSpace = self.observation_space
        self.observation_space = gym.spaces.Box(low=observationSpace.low.astype(np.float32), high=observationSpace.high.astype(np.float32),
                                                shape=observationSpace.shape, dtype=np.float32)

    def observation(self, observation):
        return np.asarray(observation, dtype=np.float32)

class CleanGymWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        # terminated: true end of the episode (no bootstrapping). truncated: time limit (bootstrap through it).
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        return obs

class SyntheticVectorEnv(gym.Env):
    """Cheap vector-observation env to check the pipeline, e.g. 45-d observations and 3-d actions.

    Stable linear dynamics x' = A x + B a + noise. The reward is minus the squared norm of the first actionSize state
    dimensions (which the action drives directly), so it is learnable. Episodes terminate if the state diverges and are
    truncated after maxSteps.
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, observationSize=45, actionSize=3, maxSteps=100, noise=0.01, render_mode=None):
        super().__init__()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (observationSize,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (actionSize,), dtype=np.float32)
        self.actionSize, self.maxSteps, self.noise = actionSize, maxSteps, noise
        rng = np.random.default_rng(0)
        self.A = 0.98*np.linalg.qr(rng.normal(size=(observationSize, observationSize)))[0]
        self.A[:actionSize] = 0.0                                       # controlled dims: x_i' = 0.9 x_i + 0.5 a_i
        self.A[:actionSize, :actionSize] = 0.9*np.eye(actionSize)       # the rest is a block of 0.98*orthogonal: stable
        self.B = 0.1*rng.normal(size=(observationSize, actionSize))
        self.B[:actionSize] = 0.5*np.eye(actionSize)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.np_random.normal(size=self.observation_space.shape)
        self.steps = 0
        return self.state.astype(np.float32), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self.state = self.A @ self.state + self.B @ action + self.noise*self.np_random.normal(size=self.state.shape)
        self.steps += 1
        reward = -float(np.sum(self.state[:self.actionSize]**2))
        terminated = bool(np.abs(self.state).max() > 100)
        truncated = self.steps >= self.maxSteps
        return self.state.astype(np.float32), reward, terminated, truncated, {}

    def render(self):
        return None # no video for this env

gym.register(id="SyntheticVector-v0", entry_point=SyntheticVectorEnv)
