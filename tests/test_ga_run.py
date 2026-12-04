from drifting_agent.agents import PolicyNet
from drifting_agent.config import DATA_DIR, INPUT_COUNT
from drifting_agent.training.ga import run_model


def test_headless_ga_model_run(tmp_path) -> None:
    path = tmp_path / "model.pth"
    PolicyNet(INPUT_COUNT).save(path)

    mean_reward, results = run_model(
        model_path=path,
        level_path=DATA_DIR / "levels" / "11.json",
        max_steps=5,
        device="cpu",
        visualize=False,
    )

    assert isinstance(mean_reward, float)
    assert len(results) == 1
    assert results[0]["level"] is not None
    assert results[0]["steps"] == 5
    assert results[0]["device"] == "cpu"
