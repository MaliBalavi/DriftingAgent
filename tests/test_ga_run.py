from clean_igrica.agents import PolicyNet
from clean_igrica.config import DATA_DIR, INPUT_COUNT
from clean_igrica.training.ga import run_model


def test_headless_ga_model_run(tmp_path) -> None:
    path = tmp_path / "model.pth"
    PolicyNet(INPUT_COUNT).save(path)

    reward, info = run_model(
        model_path=path,
        level_path=DATA_DIR / "levels" / "11.json",
        max_steps=5,
        device="cpu",
        visualize=False,
    )

    assert isinstance(reward, float)
    assert info["steps"] == 5
    assert info["device"] == "cpu"
