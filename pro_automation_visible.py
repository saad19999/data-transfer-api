"""pro_automation_visible.py

Refactored, production-friendly automation runner with safe threading.

This module is intentionally dependency-light: Selenium/VPN integrations are optional
and can be plugged in without changing the threading/queue/retry architecture.

Key features:
- ThreadPoolExecutor: each worker thread owns its own (optional) browser session.
- Queue-based task distribution compatible with `num.txt`.
- Safe shared-state handling (locks) + structured logging.
- Retry policy with exponential backoff.
- VPN call throttling to avoid contention.

Usage examples:
    python pro_automation_visible.py --input-file num.txt --threads 3 --dry-run
    python pro_automation_visible.py --threads 5 --max-retries 3 --log-level DEBUG
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Optional, Protocol


class RetriableError(RuntimeError):
    """An error that should trigger an automatic retry."""


@dataclass(frozen=True)
class AutomationTask:
    """A single unit of work read from `num.txt` (usually a phone/ID number)."""

    number: str


@dataclass(frozen=True)
class RetryPolicy:
    """Retry configuration with exponential backoff."""

    max_attempts: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 30.0
    jitter_seconds: float = 0.25

    def delay_for_attempt(self, attempt: int) -> float:
        """Compute the delay (seconds) for attempt number (1-based)."""

        # attempt=1 means first retry delay (after initial failure)
        exp_delay = self.base_delay_seconds * (2 ** max(attempt - 1, 0))
        delay = min(exp_delay, self.max_delay_seconds)
        if self.jitter_seconds:
            delay += random.uniform(0, self.jitter_seconds)
        return delay


@dataclass(frozen=True)
class BrowserConfig:
    """Browser timeouts and visibility."""

    visible: bool = True
    page_load_timeout_seconds: int = 60
    script_timeout_seconds: int = 60
    implicit_wait_seconds: int = 0


@dataclass(frozen=True)
class AppConfig:
    """Application configuration."""

    input_file: str
    threads: int
    retry_policy: RetryPolicy
    browser_config: BrowserConfig
    dry_run: bool
    vpn_cooldown_seconds: float


class AutomationStrategy(Protocol):
    """Pluggable automation logic.

    Implementations should contain the existing business logic that used to live
    in the legacy `pro_automation_visible.py`.

    The runner guarantees:
    - This method is executed inside a single worker thread.
    - Each worker owns a dedicated browser session.
    """

    def execute(self, task: AutomationTask, browser: object, vpn: "VPNManager") -> None:
        raise NotImplementedError


class DemoStrategy:
    """Fallback strategy that keeps the script runnable without external deps."""

    def execute(self, task: AutomationTask, browser: object, vpn: "VPNManager") -> None:
        # Replace this with the actual automation flow.
        logging.getLogger(__name__).info("[DEMO] Processing number=%s", task.number)
        time.sleep(0.15)


class TaskSource:
    """Reads tasks from a file (compatible with num.txt)."""

    def __init__(self, input_file: str) -> None:
        self._input_file = input_file

    def read_tasks(self) -> list[AutomationTask]:
        if not os.path.exists(self._input_file):
            raise FileNotFoundError(
                f"Input file not found: {self._input_file}. "
                "Create it or pass --input-file."
            )

        tasks: list[AutomationTask] = []
        with open(self._input_file, "r", encoding="utf-8") as f:
            for line in f:
                number = line.strip()
                if not number:
                    continue
                tasks.append(AutomationTask(number=number))

        return tasks


class TaskQueue:
    """Queue wrapper with graceful shutdown support."""

    _SENTINEL: AutomationTask = AutomationTask(number="__STOP__")

    def __init__(self) -> None:
        self._queue: queue.Queue[AutomationTask] = queue.Queue()

    def put_all(self, tasks: Iterable[AutomationTask]) -> None:
        for task in tasks:
            self._queue.put(task)

    def stop_workers(self, workers: int) -> None:
        for _ in range(workers):
            self._queue.put(self._SENTINEL)

    def get(self, timeout: float) -> AutomationTask:
        return self._queue.get(timeout=timeout)

    def task_done(self) -> None:
        self._queue.task_done()

    def is_sentinel(self, task: AutomationTask) -> bool:
        return task == self._SENTINEL


class Stats:
    """Thread-safe stats collector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processed = 0
        self._succeeded = 0
        self._failed = 0

    def mark_success(self) -> None:
        with self._lock:
            self._processed += 1
            self._succeeded += 1

    def mark_failure(self) -> None:
        with self._lock:
            self._processed += 1
            self._failed += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "processed": self._processed,
                "succeeded": self._succeeded,
                "failed": self._failed,
            }


class VPNManager:
    """Serialize and throttle VPN actions to avoid contention.

    Many VPN clients cannot handle rapid, concurrent reconnect calls.
    This manager:
    - Uses a lock to ensure one VPN operation at a time.
    - Applies a cooldown so workers don't hammer the VPN.

    Integrate your real VPN operation by implementing `_do_switch()`.
    """

    def __init__(self, cooldown_seconds: float) -> None:
        self._cooldown_seconds = max(0.0, cooldown_seconds)
        self._lock = threading.Lock()
        self._last_switch_at = 0.0

    def switch(self, reason: str) -> None:
        logger = logging.getLogger(__name__)

        with self._lock:
            now = time.monotonic()
            wait_for = (self._last_switch_at + self._cooldown_seconds) - now
            if wait_for > 0:
                logger.debug(
                    "VPN cooldown active (%0.2fs). reason=%s", wait_for, reason
                )
                time.sleep(wait_for)

            logger.info("VPN switch requested. reason=%s", reason)
            self._do_switch(reason=reason)
            self._last_switch_at = time.monotonic()

    def _do_switch(self, reason: str) -> None:
        # Place your real VPN reconnect logic here.
        # Keep it synchronous; this method is already serialized via a lock.
        time.sleep(0.25)


class BrowserSession:
    """Context manager for a per-thread browser session.

    The runner supports Selenium if installed. If Selenium is not available, a
    lightweight dummy browser is used when --dry-run is enabled.
    """

    def __init__(self, config: BrowserConfig, dry_run: bool) -> None:
        self._config = config
        self._dry_run = dry_run
        self._browser: Optional[object] = None

    def __enter__(self) -> object:
        self._browser = self._create_browser()
        self._apply_timeouts(self._browser)
        return self._browser

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[override]
        self._close_browser(self._browser)
        self._browser = None

    def _create_browser(self) -> object:
        logger = logging.getLogger(__name__)

        try:
            from selenium import webdriver  # type: ignore
            from selenium.webdriver.chrome.options import Options  # type: ignore
        except Exception:
            webdriver = None
            Options = None

        if webdriver is None:
            if not self._dry_run:
                raise RuntimeError(
                    "Selenium is not installed. Install selenium or run with --dry-run."
                )
            logger.debug("Using DummyBrowser (dry-run mode).")
            return DummyBrowser()

        options = Options()
        # Visible mode is the default; when not visible we enable headless.
        if not self._config.visible:
            # Use the new headless mode when available.
            options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")

        logger.debug("Starting Chrome WebDriver. visible=%s", self._config.visible)
        return webdriver.Chrome(options=options)

    def _apply_timeouts(self, browser: object) -> None:
        # Selenium timeouts are best-effort guards against indefinite hangs.
        for attr, value in (
            ("set_page_load_timeout", self._config.page_load_timeout_seconds),
            ("set_script_timeout", self._config.script_timeout_seconds),
            ("implicitly_wait", self._config.implicit_wait_seconds),
        ):
            fn = getattr(browser, attr, None)
            if callable(fn):
                try:
                    fn(value)
                except Exception:
                    logging.getLogger(__name__).debug(
                        "Failed to set browser timeout %s=%s", attr, value, exc_info=True
                    )

    def _close_browser(self, browser: Optional[object]) -> None:
        if browser is None:
            return
        quit_fn = getattr(browser, "quit", None)
        if callable(quit_fn):
            try:
                quit_fn()
            except Exception:
                logging.getLogger(__name__).warning(
                    "Failed to close browser cleanly", exc_info=True
                )


class DummyBrowser:
    """Minimal browser API for dry-run execution."""

    def quit(self) -> None:
        return


class AutomationEngine:
    """Executes tasks using a strategy and shared services."""

    def __init__(self, strategy: AutomationStrategy, vpn: VPNManager) -> None:
        self._strategy = strategy
        self._vpn = vpn

    def run(self, task: AutomationTask, browser: object) -> None:
        self._strategy.execute(task=task, browser=browser, vpn=self._vpn)


class Worker:
    """A single browser worker consuming tasks from a queue."""

    def __init__(
        self,
        *,
        worker_id: int,
        task_queue: TaskQueue,
        engine: AutomationEngine,
        stats: Stats,
        retry_policy: RetryPolicy,
        browser_config: BrowserConfig,
        dry_run: bool,
        stop_event: threading.Event,
    ) -> None:
        self._worker_id = worker_id
        self._queue = task_queue
        self._engine = engine
        self._stats = stats
        self._retry_policy = retry_policy
        self._browser_config = browser_config
        self._dry_run = dry_run
        self._stop_event = stop_event
        self._logger = logging.getLogger(f"{__name__}.Worker[{worker_id}]")

    def run_forever(self) -> None:
        threading.current_thread().name = f"browser-worker-{self._worker_id}"

        with BrowserSession(config=self._browser_config, dry_run=self._dry_run) as browser:
            self._logger.debug("Worker started")
            while not self._stop_event.is_set():
                try:
                    task = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                try:
                    if self._queue.is_sentinel(task):
                        self._logger.debug("Stop sentinel received")
                        return

                    self._process_task(task=task, browser=browser)
                finally:
                    self._queue.task_done()

    def _process_task(self, *, task: AutomationTask, browser: object) -> None:
        for attempt in range(1, self._retry_policy.max_attempts + 1):
            try:
                self._logger.info("Processing number=%s (attempt %s)", task.number, attempt)
                self._engine.run(task=task, browser=browser)
                self._stats.mark_success()
                self._logger.info("Success number=%s", task.number)
                return
            except RetriableError as exc:
                self._logger.warning(
                    "Retriable failure number=%s attempt=%s: %s",
                    task.number,
                    attempt,
                    exc,
                    exc_info=True,
                )
                if attempt >= self._retry_policy.max_attempts:
                    self._stats.mark_failure()
                    self._logger.error("Exhausted retries number=%s", task.number)
                    return
                delay = self._retry_policy.delay_for_attempt(attempt)
                time.sleep(delay)
            except Exception:
                # Non-retriable failure.
                self._stats.mark_failure()
                self._logger.exception("Fatal failure number=%s", task.number)
                return


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] [%(threadName)s] %(name)s: %(message)s",
    )


def parse_args(argv: Optional[list[str]] = None) -> AppConfig:
    parser = argparse.ArgumentParser(description="Threaded pro automation runner")
    parser.add_argument(
        "--input-file",
        default="num.txt",
        help="Path to file containing numbers (default: num.txt)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=3,
        help="Number of concurrent browser threads",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max attempts per task (default: 3)",
    )
    parser.add_argument(
        "--retry-base-delay",
        type=float,
        default=1.0,
        help="Base delay for exponential backoff in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--browser-timeout",
        type=int,
        default=60,
        help="Page load/script timeout seconds applied to each browser (default: 60)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browsers headless (invisible)",
    )
    parser.add_argument(
        "--vpn-cooldown",
        type=float,
        default=5.0,
        help="Minimum seconds between VPN switch calls (default: 5.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not require Selenium; execute a demo strategy only",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )

    args = parser.parse_args(argv)

    configure_logging(args.log_level)

    retry = RetryPolicy(
        max_attempts=max(1, args.max_retries),
        base_delay_seconds=max(0.0, args.retry_base_delay),
    )

    browser = BrowserConfig(
        visible=not args.headless,
        page_load_timeout_seconds=max(1, args.browser_timeout),
        script_timeout_seconds=max(1, args.browser_timeout),
    )

    return AppConfig(
        input_file=args.input_file,
        threads=max(1, args.threads),
        retry_policy=retry,
        browser_config=browser,
        dry_run=args.dry_run,
        vpn_cooldown_seconds=max(0.0, args.vpn_cooldown),
    )


def main(argv: Optional[list[str]] = None) -> int:
    config = parse_args(argv)
    logger = logging.getLogger(__name__)

    task_source = TaskSource(config.input_file)
    tasks = task_source.read_tasks()
    if not tasks:
        logger.warning("No tasks found in %s", config.input_file)
        return 0

    task_queue = TaskQueue()
    task_queue.put_all(tasks)

    stop_event = threading.Event()
    stats = Stats()

    vpn = VPNManager(cooldown_seconds=config.vpn_cooldown_seconds)
    strategy: AutomationStrategy = DemoStrategy()
    engine = AutomationEngine(strategy=strategy, vpn=vpn)

    logger.info(
        "Starting automation: tasks=%s threads=%s dry_run=%s",
        len(tasks),
        config.threads,
        config.dry_run,
    )

    # One browser per worker thread.
    workers = [
        Worker(
            worker_id=i + 1,
            task_queue=task_queue,
            engine=engine,
            stats=stats,
            retry_policy=config.retry_policy,
            browser_config=config.browser_config,
            dry_run=config.dry_run,
            stop_event=stop_event,
        )
        for i in range(config.threads)
    ]

    try:
        with ThreadPoolExecutor(max_workers=config.threads) as executor:
            futures = [executor.submit(w.run_forever) for w in workers]
            task_queue.stop_workers(config.threads)

            # Wait for all workers to exit.
            for fut in futures:
                fut.result()
    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Stopping workers...")
        stop_event.set()
        task_queue.stop_workers(config.threads)
        return 130
    finally:
        logger.info("Done. stats=%s", stats.snapshot())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
