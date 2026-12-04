"""PPO training and visual rollout via stable-baselines3."""

from __future__ import annotations

from pathlib import Path

from ..config import PPOConfig
from ..envs.ppo import CarRacingEnv, env_factory
from ..tools.levels import load_level, resolve_levels


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def train(
    *,
    model_path: Path | str,
    level_path: Path | str | None = None,
    config: PPOConfig = PPOConfig(),
    levels: list[Path] | None = None,
) -> Path:
    """Train (or resume) a PPO model and save it on completion / Ctrl-C.

    ``levels`` lists the tracks to train on; ``level_path`` keeps working for a
    single track.  With several tracks the training uses a vectorised environment
    holding one instance per track.
    """
    from stable_baselines3 import PPO

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    paths = [level_path] if level_path is not None else list(levels or [])
    level_objects = [load_level(path) for path in resolve_levels(paths, recursive=True)]
    if not level_objects:
        raise ValueError("PPO training needs at least one level.")

    vector_env = len(level_objects) > 1
    environments = [CarRacingEnv(level_object) for level_object in level_objects]
    if vector_env:
        from stable_baselines3.common.vec_env import DummyVecEnv as _Dummy

        env = _Dummy([lambda e=env_: e for env_ in environments])
        env_desc = f"{len(environments)} levels"
    else:
        env = environments[0]
        env_desc = str(level_objects[0])

    device = resolve_device(config.device)
    print(f"PPO training on {env_desc} with device {device}")

    if model_path.exists():
        print(f"Loading existing model from {model_path}")
        model = PPO.load(model_path, env=env, device=device)
    else:
        print(f"Creating new PPO model at {model_path}")
        model = PPO("MlpPolicy", env, verbose=config.verbose, device=device)

    try:
        model.learn(total_timesteps=config.total_timesteps)
    except KeyboardInterrupt:
        print("Training interrupted - saving progress.")
    model.save(model_path)
    print(f"Saved model to {model_path}")
    return model_path


def run(
    *,
    model_path: Path | str,
    level_path: Path | str,
    max_steps: int = 1_500,
    device: str = "auto",
) -> float:
    """Watch a trained PPO agent drive; return total reward."""
    import pygame
    from stable_baselines3 import PPO

    from ..tools.levels import load_level

    model_path, level_path = Path(model_path), Path(level_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    env: CarRacingEnv = env_factory(level_path)
    level = load_level(level_path)
    model = PPO.load(model_path, env=env, device=resolve_device(device))

    pygame.init()
    screen = pygame.display.set_mode((int(level.proportions[0]), int(level.proportions[1])))
    pygame.display.set_caption("PPO driver")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 36)

    observation, _ = env.reset()
    total_reward = 0.0
    running = True

    try:
        for _ in range(max_steps):
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_q
                ):
                    running = False
            if not running:
                break

            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)

            pygame.display.flip()
            clock.tick(level.fps)
            env.level.draw(screen, walls=env.chosen_walls)
            gate = level.checkpoints[env.check_number] if level.checkpoints else None
            if gate is not None:
                gate.draw(screen, (100, 0, 100))
            env.car.show(screen)
            screen.blit(font.render(f"Score: {env.score}", True, (255, 255, 255)), (50, 50))
            screen.blit(font.render(f"Steps: {env.steps}", True, (255, 255, 255)), (50, 100))

            if terminated or truncated:
                break
    finally:
        pygame.quit()

    print(f"Episode reward: {total_reward:.3f} | score: {env.score}")
    return total_reward
