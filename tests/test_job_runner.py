"""Job-runner tests: in-process execution and idempotent dedup."""

from __future__ import annotations

import asyncio

from app.jobs.runner import CapturingJobRunner, InProcessJobRunner


def test_capturing_runner_dedups_by_key():
    runner = CapturingJobRunner()
    assert runner.submit("k1", lambda: None) is True
    assert runner.submit("k1", lambda: None) is False  # duplicate key
    assert runner.submit("k2", lambda: None) is True
    assert [k for k, _ in runner.submitted] == ["k1", "k2"]


def test_in_process_runner_executes_and_dedups():
    async def scenario():
        runner = InProcessJobRunner()
        ran: list[str] = []

        async def job(tag):
            ran.append(tag)

        assert runner.submit("k1", lambda: job("a")) is True
        assert runner.submit("k1", lambda: job("dupe")) is False
        assert runner.submit("k2", lambda: job("b")) is True
        # Let scheduled tasks run.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return sorted(ran)

    assert asyncio.run(scenario()) == ["a", "b"]


def test_in_process_runner_swallows_job_errors():
    async def scenario():
        runner = InProcessJobRunner()

        async def boom():
            raise RuntimeError("job blew up")

        assert runner.submit("k", lambda: boom()) is True
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        # No exception should propagate to the caller/loop.
        return True

    assert asyncio.run(scenario()) is True
