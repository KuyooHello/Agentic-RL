import json
import pytest

try:
    from rl.reward import RewardCalculator
except ImportError:
    from AgenticArxiv.rl.reward import RewardCalculator


def _make_task():
    return {
        "id": "unit_search_ai",
        "task": "检索最近7天AI论文，最多5篇",
        "expected_tools": ["get_recently_submitted_cs_papers"],
        "expected_tool_args": [
            {"aspect": "AI", "days": 7, "max_results": 5}
        ],
    }


def _make_result(thought_text: str, extra_call: bool = False, false_finish: bool = False):
    if false_finish:
        history = [{"thought": "直接结束", "action": "FINISH", "observation": "done"}]
        return {"history": history, "iteration_count": len(history)}

    call_action = json.dumps(
        {
            "name": "get_recently_submitted_cs_papers",
            "parameters": {"aspect": "AI", "days": 7, "max_results": 5},
        },
        ensure_ascii=False,
    )
    history = [
        {
            "thought": thought_text,
            "action": call_action,
            "observation": "成功获取 5 篇论文: [{'id': '2501.00001'}]",
        }
    ]
    if extra_call:
        history.append(
            {
                "thought": "再查一遍确认",
                "action": call_action,
                "observation": "成功获取 5 篇论文: [{'id': '2501.00001'}]",
            }
        )
    history.append({"thought": "整理完成", "action": "FINISH", "observation": "done"})
    return {"history": history, "iteration_count": len(history)}


def test_default_mode_strictly_backward_compatible():
    task = _make_task()
    res = _make_result("调用检索工具")
    c_default = RewardCalculator(curriculum_steps=0)
    c_zero = RewardCalculator(curriculum_steps=0, efficiency_bonus_weight=0.0)
    b1, _ = c_default.compute_reward_breakdown(task, res)
    b2, _ = c_zero.compute_reward_breakdown(task, res)
    assert b1.total == b2.total == 1.0


def test_gated_efficiency_separates_concise_vs_bloated_success():
    task = _make_task()
    concise = _make_result("按条件调用检索。")
    bloated = _make_result("详尽分析背景与推理过程。" * 200)

    calc = RewardCalculator(curriculum_steps=0, efficiency_bonus_weight=0.15)
    b_concise, _ = calc.compute_reward_breakdown(task, concise)
    b_bloated, _ = calc.compute_reward_breakdown(task, bloated)

    assert b_concise.total == pytest.approx(1.0, abs=1e-5)
    assert b_concise.total > b_bloated.total + 0.05


def test_gated_efficiency_penalizes_redundant_calls():
    task = _make_task()
    concise = _make_result("按条件调用检索。")
    redundant = _make_result("按条件调用检索。", extra_call=True)

    calc = RewardCalculator(curriculum_steps=0, efficiency_bonus_weight=0.15)
    b_concise, _ = calc.compute_reward_breakdown(task, concise)
    b_redundant, _ = calc.compute_reward_breakdown(task, redundant)

    assert b_concise.total > b_redundant.total + 0.15


def test_gated_efficiency_blocks_false_finish_reward_hacking():
    task = _make_task()
    bloated_success = _make_result("冗长思考" * 200)
    hack_false_finish = _make_result("", false_finish=True)

    calc = RewardCalculator(curriculum_steps=0, efficiency_bonus_weight=0.15)
    b_ok, _ = calc.compute_reward_breakdown(task, bloated_success)
    b_hack, _ = calc.compute_reward_breakdown(task, hack_false_finish)

    assert b_hack.total <= -0.25
    assert b_ok.total > b_hack.total + 1.0


def test_outcome_only_profile_removes_intermediate_shaping():
    task = _make_task()
    res = _make_result("调用检索工具")
    calc = RewardCalculator(
        curriculum_steps=0,
        weights={"format": 0.0, "tool": 0.0, "argument": 0.0, "process": 0.0, "outcome": 1.0},
    )
    bd, _ = calc.compute_reward_breakdown(task, res)
    assert bd.total == pytest.approx(bd.outcome, abs=1e-5)
