from dataclasses import replace

from drifting_agent.rewards import (
    CalcRewardOpts,
    RewardScheduler,
    calc_reward_stage_0,
    calc_reward_stage_1,
    calc_reward_stage_2,
)


def test_stages_react_to_crash_and_checkpoint() -> None:
    opts = CalcRewardOpts(
        min_wall_distance=100.0,
        velocity_scalar=10.0,
        crashed=False,
        checkpoint_activated=False,
    )
    crash = replace(opts, crashed=True)
    checkpoint = replace(opts, checkpoint_activated=True)

    for stage in (calc_reward_stage_0, calc_reward_stage_1, calc_reward_stage_2):
        assert stage(checkpoint) > stage(opts)
    # Stage 0 is a warm-up stage and deliberately ignores crashes; later
    # stages penalise them.
    assert calc_reward_stage_0(crash) == calc_reward_stage_0(opts)
    for stage in (calc_reward_stage_1, calc_reward_stage_2):
        assert stage(crash) < stage(opts)


def test_checkpoint_bonus_is_worth_several_frames_of_speed() -> None:
    opts = CalcRewardOpts(
        min_wall_distance=100.0,
        velocity_scalar=100.0,
        crashed=False,
        checkpoint_activated=False,
    )
    checkpoint = replace(opts, checkpoint_activated=True)
    for stage in (calc_reward_stage_0, calc_reward_stage_1, calc_reward_stage_2):
        assert stage(checkpoint) - stage(opts) >= 0.05 - 1e-9


def test_scheduler_switches_after_plateau() -> None:
    scheduler = RewardScheduler(window=2)
    # Three windows of identical rewards count as a flat curve.
    for _ in range(3 * scheduler.window):
        scheduler.record(1.0)
        scheduler.record(1.0)
        scheduler.finish_episode()
    assert scheduler.current_index == 1
