# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""A worker terminated while it holds a queue's write lock must release it.

Killed on the spot, it kept the log queue's cross-process lock taken: the
parent's next `put` never left its feeder thread, and pytest hung at exit
joining that feeder."""
import multiprocessing
import sys
import time

import pytest


def _hold_the_write_lock(q, ready):
    from aglaia.workers.worker_lifecycle import exit_cleanly_on_sigterm
    exit_cleanly_on_sigterm()
    with q._wlock:              # what the feeder holds during a write
        ready.set()
        time.sleep(60)


@pytest.mark.skipif(sys.platform == "win32",
                    reason="a Windows mp.Queue has no write lock to leave taken")
def test_a_terminated_worker_releases_the_queue_write_lock():
    ctx = multiprocessing.get_context("spawn")
    q, ready = ctx.Queue(), ctx.Event()
    p = ctx.Process(target=_hold_the_write_lock, args=(q, ready), daemon=True)
    p.start()
    try:
        assert ready.wait(30)
        p.terminate()
        p.join(10)
        assert not p.is_alive()
        assert q._wlock.acquire(timeout=2), "the write lock was left taken"
        q._wlock.release()
    finally:
        if p.is_alive():
            p.kill()
        q.close()
        q.join_thread()
