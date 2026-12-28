import numpy as np
import pytest

from kv_interventions.measure.estimators import agreement, estimate
from tests.measured import make_step


def estimates(*steps, **options):
    """Estimate everything, without the intervals.

    Args:
        *steps: The measured steps.
        **options: More arguments of `estimate`.

    Returns:
        The estimates by name.
    """
    return {k: v["estimate"] for k, v in estimate(list(steps), **options)["estimates"].items()}


def test_memory_by_hand():
    """Compute the share of old tool responses over all steps together."""
    tokens = {"P": 10, "S": 20, "O": 160, "N": 10}
    values = estimates(make_step("a"), make_step("b", more={"tokens": tokens}))
    assert values["pi_old"] == pytest.approx(220 / 300)
    assert values["pi_old_without_harness"] == pytest.approx(180 / 300)


def test_what_is_undefined():
    """Give no estimate without repeated actions, and no interval for one trajectory."""
    # Full never repeats an action, and nor does Retain.
    result = estimate([make_step(t, full="ab", retain="cd") for t in "xy"])["estimates"]
    assert result["overlap_retain"] == {"estimate": None, "interval": None}
    assert estimate([make_step("a")])["estimates"]["distance_retain"]["interval"] is None
    assert estimate([])["steps"] == 0


def test_bootstrap_covers_the_truth_when_steps_are_dependent():
    """The interval over trajectories has its nominal coverage.

    The steps of a trajectory have almost the same distance.
    """
    random = np.random.default_rng(0)
    covered = 0
    for repetition in range(200):
        steps = []
        for task in range(40):
            p = random.beta(0.5, 0.5)  # E[p^2] = 0.375
            for _ in range(random.integers(3, 8)):
                retain = np.where(random.random(4) < p, "b", "a")
                steps.append(make_step(str(task), full="aaaa", retain=retain))
        result = estimate(steps, resamples=400, seed=repetition)
        low, high = result["estimates"]["distance_retain"]["interval"]
        covered += low <= 0.375 <= high
    assert 0.88 <= covered / 200 <= 0.99


def test_same_tool_with_other_arguments():
    """Tell another tool from other arguments of the same tool."""
    step = make_step("a", retain="bb", recompute="cc")
    step["conditions"]["recompute"]["tools"] = ["bash:cat"] * 2
    values = estimates(step)
    assert (values["distance_retain"], values["tool_distance_retain"]) == (1, 0)
    assert (values["distance_recompute"], values["tool_distance_recompute"]) == (1, 1)


def test_distance_by_hand():
    """Compute agreement, distance and overlap from few draws."""
    aab, bba = np.array([1, 1, 0]), np.array([0, 0, 1])
    assert agreement(np.equal.outer(aab, aab)) == pytest.approx(1 / 3)
    assert agreement(np.equal.outer(aab, bba)) == pytest.approx(4 / 6)

    values = estimates(make_step("a", full="aa", retain="aa", recompute="bb", no_history="ab"))
    assert values["self_full"] == 1
    assert (values["distance_retain"], values["overlap_retain"]) == (0, 1)
    assert (values["distance_recompute"], values["overlap_recompute"]) == (1, 0)
    # The estimate has no bias, but it is rough for two draws. The true distance is 0.25.
    assert (values["distance_no_history"], values["overlap_no_history"]) == (0, 1)


def test_actions_that_share_words():
    """Actions with a common word are closer than their exact comparison says."""
    values = estimates(
        make_step("a", full=["red fox"] * 2, retain=["fox den"] * 2, recompute=["cat"] * 2)
    )
    assert (values["self_full"], values["exact_self_full"]) == (1, 1)
    assert (values["distance_retain"], values["exact_distance_retain"]) == (pytest.approx(2 / 3), 1)
    assert (values["distance_recompute"], values["exact_distance_recompute"]) == (1, 1)
    assert values["part_cache"] == pytest.approx(1 / 3) and values["exact_part_cache"] == 0


def test_restore_error_by_hand():
    """Compute the distance between Recompute and Retain from three draws."""
    values = estimates(make_step("a", full="aaa", recompute="abb", retain="aab"))
    # Each repeats an action in 1 of 3 pairs, and 2 of the 6 pairs between them are equal.
    assert values["nu_distance"] == pytest.approx(1 / 3 - 2 / 6)
    assert values["tool_nu_distance"] == 0


def test_distances_from_many_draws():
    """Retain has the distribution of Full, and Recompute has another one."""
    random = np.random.default_rng(0)
    steps = []
    for i in range(600):
        full, retain = (random.choice(list("abc"), 16, p=[0.5, 0.3, 0.2]) for _ in range(2))
        recompute = random.choice(list("abd"), 16, p=[0.2, 0.3, 0.5])
        steps.append(make_step(str(i), full=full, retain=retain, recompute=recompute))
    values = estimates(*steps, resamples=300)
    assert values["distance_retain"] == pytest.approx(0, abs=0.01)
    assert values["overlap_retain"] == pytest.approx(1, abs=0.03)
    # Half of 0.3^2 + 0.2^2 + 0.5^2
    assert values["distance_recompute"] == pytest.approx(0.19, abs=0.02)
    assert values["nu_distance"] == pytest.approx(0.19, abs=0.02)


def test_depth_and_rolling_by_hand():
    """Compare each rolling cache with the depth that shows the same tokens."""
    more = {"restored": {"1": 10, "11": 50, "full": 60}}
    draws = {
        "retain": "bb",
        "depth_1": "bb",
        "depth_11": "aa",
        "rolling_12": "bb",
        "rolling_1": "aa",
    }
    values = estimates(make_step("a", **draws, more=more))
    assert (values["distance_depth_1"], values["distance_depth_11"]) == (1, 0)
    assert (values["restored_1"], values["restored_11"]) == (10, 50)
    assert values["loss_distance_rolling_12"] == 1  # against depth 11
    assert values["loss_distance_rolling_1"] == -1  # against Retain


def test_parts_by_hand():
    """Divide the distance of No-History into its three parts."""
    draws = {"full": "aa", "retain": "aa", "recompute": "bb", "no_history": "cc", "prefill": "aa"}
    values = estimates(make_step("a", **draws))
    # The cache brings the action to that of Full, and the text alone does not.
    assert [values[f"part_{x}"] for x in ("text", "cache", "responses")] == [0, 1, 0]
    assert values["nu_distance"] == 1 and values["distance_full_again"] == 0
    assert values["position_distance"] == -1
    assert values["tool_part_cache"] == 0
