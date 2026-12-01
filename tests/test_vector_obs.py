import os
import copy
import attridict
import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

import main as training
from dreamer import Dreamer
from envs import getEnvProperties, makeEnv, SyntheticVectorEnv
from networks import EncoderConv, DecoderConv, EncoderMLP, DecoderMLP
from utils import symlog, symexp, resolveObservationType

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
DEVICE = torch.device("cpu")


def smallDreamerConfig(configName):
    with open(os.path.join(CONFIGS, configName)) as f:
        config = attridict(yaml.load(f, Loader=yaml.FullLoader)).dreamer
    config.batchSize, config.batchLength, config.imaginationHorizon = 4, 16, 5
    config.recurrentSize, config.latentLength, config.latentClasses, config.encodedObsSize = 64, 4, 4, 64
    config.buffer.capacity = 2000
    return config


def fillWithRandomData(dreamer, numRows=200, episodeLength=50):
    for t in range(numRows):
        isFirst = t % episodeLength == 0
        observation = np.random.rand(*dreamer.observationShape).astype(np.float32)
        action = np.zeros(dreamer.actionSize, np.float32) if isFirst else np.random.uniform(-1, 1, dreamer.actionSize).astype(np.float32)
        dreamer.buffer.add(observation, action, 0.0 if isFirst else np.random.randn(), False, False, isFirst)


def trainStep(dreamer):
    data = dreamer.buffer.sample(dreamer.config.batchSize, dreamer.config.batchLength)
    fullStates, worldModelMetrics = dreamer.worldModelTraining(data)
    behaviorMetrics = dreamer.behaviorTraining(fullStates)
    return fullStates, worldModelMetrics | behaviorMetrics


# ---------------------------------------------------------------- utilities

def test_symlog_symexp_roundtrip():
    x = torch.tensor([-1e4, -10.0, -1.0, 0.0, 0.5, 3.0, 1e4])
    assert torch.allclose(symexp(symlog(x)), x, rtol=1e-5)
    assert torch.equal(symlog(torch.zeros(3)), torch.zeros(3))


def test_resolve_observation_type():
    assert resolveObservationType((3, 64, 64)) == "image"
    assert resolveObservationType((45,)) == "vector"
    assert resolveObservationType((4, 5)) == "vector"
    assert resolveObservationType((3, 64, 64), "vector") == "vector"
    with pytest.raises(AssertionError):
        resolveObservationType((45,), "image")
    with pytest.raises(ValueError):
        resolveObservationType((45,), "lidar")


# ---------------------------------------------------------------- encoder / decoder

@pytest.mark.parametrize("observationShape", [(45,), (3,), (17,), (4, 5)])
def test_mlp_encoder_decoder_shapes(observationShape):
    config = smallDreamerConfig("synthetic-vector.yml")
    encoder = EncoderMLP(observationShape, 64, config.encoder)
    decoder = DecoderMLP(100, observationShape, config.decoder)
    assert not any(isinstance(m, nn.Conv2d) for m in encoder.modules())

    observations = torch.randn(4, 16, *observationShape)*50
    encoded = encoder(observations.view(-1, *observationShape))
    assert encoded.shape == (4*16, 64)
    assert torch.isfinite(encoded).all() and encoded.abs().max() <= 1 # ends with Tanh

    decoded = decoder(torch.randn(4*16, 100))
    assert decoded.shape == (4*16, *observationShape)


def test_mlp_encoder_applies_symlog():
    config = smallDreamerConfig("synthetic-vector.yml")
    encoder = EncoderMLP((45,), 64, config.encoder)
    x = torch.randn(8, 45)*1e3
    assert torch.allclose(encoder(x), encoder.network(symlog(x)))
    config.encoder.symlogInputs = False
    rawEncoder = EncoderMLP((45,), 64, config.encoder)
    rawEncoder.load_state_dict(encoder.state_dict())
    assert not torch.allclose(rawEncoder(x), encoder(x))


def test_vector_reconstruction_loss():
    dreamer = Dreamer((45,), 3, [-1]*3, [1]*3, DEVICE, smallDreamerConfig("synthetic-vector.yml"))
    observations = torch.randn(4, 16, 45)*10
    # Perfect symlog prediction gives zero loss.
    assert dreamer.reconstructionLoss(symlog(observations), observations).item() == pytest.approx(0.0, abs=1e-6)
    # Sum over dimensions, mean over batch and time.
    predictions = torch.zeros(4, 16, 45)
    expected = (symlog(observations)**2).sum(-1).mean()
    assert dreamer.reconstructionLoss(predictions, observations).item() == pytest.approx(expected.item(), rel=1e-5)


def test_scalar_observation_loss_and_training():
    torch.manual_seed(0); np.random.seed(0)
    config = smallDreamerConfig("synthetic-vector.yml")
    dreamer = Dreamer((), 1, [-1], [1], DEVICE, config)
    observations = torch.tensor([[-3.0, 0.0], [1.0, 8.0]])
    expected = np.square(np.log([4.0, 1.0, 2.0, 9.0])).mean()
    assert dreamer.reconstructionLoss(torch.zeros_like(observations), observations).item() == pytest.approx(expected)

    for t in range(config.batchLength + 1):
        dreamer.buffer.add(np.asarray(t/10, dtype=np.float32), np.zeros(1, np.float32), 0.0, False, False, t == 0)
    fullStates, metrics = trainStep(dreamer)
    assert fullStates.shape == (config.batchSize*config.batchLength, dreamer.fullStateSize)
    assert all(np.isfinite(v) for v in metrics.values())


def test_image_reconstruction_loss_unchanged():
    dreamer = Dreamer((3, 64, 64), 3, [-1]*3, [1]*3, DEVICE, smallDreamerConfig("car-racing-v3.yml"))
    observations, predictions = torch.rand(2, 3, 3, 64, 64), torch.rand(2, 3, 3, 64, 64)
    gaussianNLL = (0.5*(observations - predictions)**2 + 0.5*np.log(2*np.pi)).sum((-3, -2, -1)).mean()
    assert dreamer.reconstructionLoss(predictions, observations).item() == pytest.approx(gaussianNLL.item(), rel=1e-5)


# ---------------------------------------------------------------- full model

def test_architecture_selection():
    vectorDreamer = Dreamer((45,), 3, [-1]*3, [1]*3, DEVICE, smallDreamerConfig("synthetic-vector.yml"))
    assert vectorDreamer.observationType == "vector"
    assert isinstance(vectorDreamer.encoder, EncoderMLP) and isinstance(vectorDreamer.decoder, DecoderMLP)

    imageConfig = smallDreamerConfig("car-racing-v3.yml")
    imageDreamer = Dreamer((3, 64, 64), 3, [-1]*3, [1]*3, DEVICE, imageConfig)
    assert imageDreamer.observationType == "image"
    assert isinstance(imageDreamer.encoder, EncoderConv) and isinstance(imageDreamer.decoder, DecoderConv)

    del imageConfig["observationType"] # old configs without the key still default to auto
    assert Dreamer((3, 64, 64), 3, [-1]*3, [1]*3, DEVICE, imageConfig).observationType == "image"


def test_vector_training_step_gradients_and_shapes():
    torch.manual_seed(0); np.random.seed(0)
    config = smallDreamerConfig("synthetic-vector.yml")
    config.freeNats = 0 # otherwise a KL below the free nats gives the prior no gradient, by design
    dreamer = Dreamer((45,), 3, [-1]*3, [1]*3, DEVICE, config)
    fillWithRandomData(dreamer)

    data = dreamer.buffer.sample(config.batchSize, config.batchLength)
    assert data.observations.shape == (4, 16, 45) and data.observations.dtype == torch.float32

    # World-model gradients reach the encoder, decoder and every RSSM / head module.
    actorBefore = copy.deepcopy(dreamer.actor.state_dict())
    criticBefore = copy.deepcopy(dreamer.critic.state_dict())
    fullStates, metrics = dreamer.worldModelTraining(data)
    assert fullStates.shape == (4*16, dreamer.fullStateSize) and not fullStates.requires_grad
    for name in ["encoder", "decoder", "recurrentModel", "priorNet", "posteriorNet", "rewardPredictor", "continuePredictor"]:
        grads = [p.grad for p in getattr(dreamer, name).parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), name
        assert sum(g.abs().sum().item() for g in grads) > 0, name

    behaviorMetrics = dreamer.behaviorTraining(fullStates)
    for name, before in [("actor", actorBefore), ("critic", criticBefore)]:
        after = getattr(dreamer, name).state_dict()
        assert any(not torch.equal(before[k], after[k]) for k in before), name
    assert all(np.isfinite(v) for v in (metrics | behaviorMetrics).values())


def test_vector_training_is_stable_with_large_observations():
    # symlog on encoder inputs and reconstruction targets keeps unnormalized, large-scale vectors finite.
    torch.manual_seed(0); np.random.seed(0)
    dreamer = Dreamer((45,), 3, [-1]*3, [1]*3, DEVICE, smallDreamerConfig("synthetic-vector.yml"))
    fillWithRandomData(dreamer)
    dreamer.buffer.observations[:len(dreamer.buffer)] = np.random.randn(len(dreamer.buffer), 45).astype(np.float32)*1e5
    for _ in range(10):
        fullStates, metrics = trainStep(dreamer)
        assert torch.isfinite(fullStates).all() and all(np.isfinite(v) for v in metrics.values())
    assert metrics["reconstructionLoss"] < 45*symlog(torch.tensor(1e6)).item()**2


def test_vector_world_model_learns_reconstruction():
    # Overfitting one fixed batch checks that the reconstruction gradient reaches the encoder, RSSM and decoder.
    torch.manual_seed(0); np.random.seed(0)
    config = smallDreamerConfig("synthetic-vector.yml")
    config.worldModelLR = 1e-3
    dreamer = Dreamer((45,), 3, [-1]*3, [1]*3, DEVICE, config)
    dreamer.environmentInteraction(makeEnv("SyntheticVector-v0"), 3, seed=1)
    data = dreamer.buffer.sample(config.batchSize, config.batchLength)
    losses = [dreamer.worldModelTraining(data)[1]["reconstructionLoss"] for _ in range(150)]
    assert np.isfinite(losses).all()
    assert np.mean(losses[-15:]) < 0.7*np.mean(losses[:15])


def test_synthetic_env_end_to_end_and_checkpoint(tmp_path):
    torch.manual_seed(0); np.random.seed(0)
    env = makeEnv("SyntheticVector-v0")
    observationShape, actionSize, actionLow, actionHigh = getEnvProperties(env)
    assert observationShape == (45,) and actionSize == 3

    config = smallDreamerConfig("synthetic-vector.yml")
    dreamer = Dreamer(observationShape, actionSize, actionLow, actionHigh, DEVICE, config)
    dreamer.environmentInteraction(env, 2, seed=1)
    assert len(dreamer.buffer) == 2*(100 + 1) and dreamer.buffer.isFirst[:len(dreamer.buffer)].sum() == 2
    for _ in range(5):
        _, metrics = trainStep(dreamer)
        assert all(np.isfinite(v) for v in metrics.values())

    score = dreamer.environmentInteraction(makeEnv("SyntheticVector-v0", renderMode="rgb_array"), 1, seed=1, evaluation=True,
                                           saveVideo=True, filename=str(tmp_path/"video"))
    assert np.isfinite(score) and not list(tmp_path.glob("*.mp4")) # no frames, no video

    dreamer.saveCheckpoint(str(tmp_path/"checkpoint"))
    restored = Dreamer(observationShape, actionSize, actionLow, actionHigh, DEVICE, config)
    restored.loadCheckpoint(str(tmp_path/"checkpoint"))
    observation = torch.randn(1, 45)
    assert torch.equal(restored.encoder(observation), dreamer.encoder(observation))


@pytest.fixture
def headlessEnvName():
    class HeadlessVectorEnv(SyntheticVectorEnv):
        metadata = {"render_modes": []}

        def __init__(self, render_mode=None):
            assert render_mode is None, "This environment does not support rendering"
            super().__init__(observationSize=3, actionSize=1, maxSteps=16)
            self.render_mode = render_mode

        def render(self):
            pytest.fail("Rendering should be skipped for this environment")

    name = "TestHeadlessVector-v0"
    gym.register(id=name, entry_point=HeadlessVectorEnv)
    try:
        yield name
    finally:
        del gym.registry[name]


def test_headless_evaluation_skips_video(headlessEnvName, tmp_path):
    env = makeEnv(headlessEnvName)
    try:
        dreamer = Dreamer(*getEnvProperties(env), DEVICE, smallDreamerConfig("synthetic-vector.yml"))
        score = dreamer.environmentInteraction(env, 1, seed=1, evaluation=True, saveVideo=True, filename=str(tmp_path/"video"))
        assert np.isfinite(score) and not list(tmp_path.glob("*.mp4"))
    finally:
        env.close()


def test_headless_training_checkpoint_evaluation(headlessEnvName, tmp_path, monkeypatch):
    with open(os.path.join(CONFIGS, "synthetic-vector.yml")) as f:
        config = attridict(yaml.safe_load(f))
    config.environmentName = headlessEnvName
    config.dreamer = smallDreamerConfig("synthetic-vector.yml")
    config.gradientSteps = config.replayRatio = config.checkpointInterval = 1
    config.episodesBeforeStart = config.numEvaluationEpisodes = 1
    config.numInteractionEpisodes = 0
    config.saveMetrics = False
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(training, "loadConfig", lambda _: config)
    monkeypatch.setattr(training, "device", DEVICE)

    training.main("unused.yml")

    checkpoints = list((tmp_path/"checkpoints").glob("*.pth"))
    assert len(checkpoints) == 1
    assert torch.load(checkpoints[0], map_location=DEVICE)["totalGradientSteps"] == 1
    assert not list((tmp_path/"videos").glob("*.mp4"))


def test_gym_vector_env_is_float32():
    env = makeEnv("Pendulum-v1")
    observationShape, actionSize, _, _ = getEnvProperties(env)
    assert observationShape == (3,) and actionSize == 1
    observation = env.reset(seed=0)
    assert observation.dtype == np.float32 and observation.shape == (3,)
    observation, reward, terminated, truncated = env.step(np.zeros(1, np.float32))
    assert observation.dtype == np.float32


def test_image_training_step_still_works():
    torch.manual_seed(0); np.random.seed(0)
    dreamer = Dreamer((3, 64, 64), 3, [-1]*3, [1]*3, DEVICE, smallDreamerConfig("car-racing-v3.yml"))
    fillWithRandomData(dreamer)
    fullStates, metrics = trainStep(dreamer)
    assert fullStates.shape == (4*16, dreamer.fullStateSize)
    assert all(np.isfinite(v) for v in metrics.values())
    assert all(p.grad is not None for p in dreamer.encoder.parameters())
