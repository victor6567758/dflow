from dflow.context import ContextTrimmer


def test_trimmer_clears_old_tool_results_and_keeps_the_rest():
    messages = [{"role": "user", "content": "q"}] + [{"role": "tool", "content": f"result {i}"} for i in range(4)]
    cleared = ContextTrimmer.CLEARED
    assert ContextTrimmer(keep_last=2).clear_old_results(messages) == [
        {"role": "user", "content": "q"}, {"role": "tool", "content": cleared}, {"role": "tool", "content": cleared},
        {"role": "tool", "content": "result 2"}, {"role": "tool", "content": "result 3"}]
