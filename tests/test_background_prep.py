"""#230: a thread preparing chain work keeps the pipeline 'busy'."""

import threading

import pytest

from aglaia.app import BackgroundPrep


def test_busy_while_a_preparation_thread_runs():
    prep = BackgroundPrep()
    assert not prep.busy()
    go = threading.Event()
    t = prep.spawn(go.wait, name="t", kwargs={"timeout": 5})
    assert prep.busy()
    go.set()
    t.join(5)
    assert not prep.busy()


# The thread dies of its exception, on purpose.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_not_busy_after_the_target_raises():
    prep = BackgroundPrep()

    def boom():
        raise RuntimeError("x")
    t = prep.spawn(boom, name="t")
    t.join(5)
    assert not prep.busy()


def test_a_rerun_waits_for_the_new_chain():
    """It started while the chain was being replaced, wiped the pages, and
    queued them on the stopped chain."""
    prep, state = BackgroundPrep(), {"chain": "old"}
    stopped, go, seen = threading.Event(), threading.Event(), []

    def apply():
        stopped.set()
        go.wait(5)
        state["chain"] = "new"
    a = prep.spawn(apply, name="apply", exclusive=True)
    assert stopped.wait(5)
    b = prep.spawn(lambda: seen.append(state["chain"]), name="rerun", exclusive=True)
    b.join(0.2)
    assert not seen and prep.busy()
    go.set()
    a.join(5)
    b.join(5)
    assert seen == ["new"] and not prep.busy()
