"""#230: a thread preparing chain work keeps the pipeline 'busy'."""

import threading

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


def test_not_busy_after_the_target_raises():
    prep = BackgroundPrep()

    def boom():
        raise RuntimeError("x")
    t = prep.spawn(boom, name="t")
    t.join(5)
    assert not prep.busy()
