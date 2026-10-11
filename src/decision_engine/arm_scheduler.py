"""Automatic arm/disarm scheduler for OmniGuard."""

import threading
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class ArmScheduler:
    def __init__(self, engine, set_setting_fn, get_setting_fn):
        self.engine = engine
        self.set_setting = set_setting_fn
        self.get_setting = get_setting_fn
        self._stop = threading.Event()
        self._manual_override = False  # cleared at next scheduled trigger
        self._thread = threading.Thread(target=self._run, daemon=True, name="arm-scheduler")

    def start(self):
        self._thread.start()
        logger.info("Arm scheduler started.")

    def stop(self):
        self._stop.set()

    def set_manual_override(self):
        """Called when user manually arms/disarms — suppresses scheduler until next trigger."""
        self._manual_override = True

    def _run(self):
        last_action = None  # "arm" | "disarm" — prevents firing twice in same minute
        while not self._stop.wait(30):  # check every 30s
            if self.get_setting("schedule_enabled", "off") != "on":
                last_action = None
                continue

            now = datetime.now()
            weekday = now.weekday()  # 0=Mon … 6=Sun
            is_weekend = weekday >= 5

            arm_time   = self.get_setting("schedule_arm_time",   "22:00")
            disarm_time = self.get_setting("schedule_disarm_time", "07:00")

            # Weekend overrides (optional — fall back to weekday times if not set)
            if is_weekend:
                arm_time   = self.get_setting("schedule_arm_time_weekend",   arm_time)
                disarm_time = self.get_setting("schedule_disarm_time_weekend", disarm_time)

            current_hhmm = now.strftime("%H:%M")

            if current_hhmm == arm_time and last_action != "arm":
                last_action = "arm"
                if self._manual_override:
                    self._manual_override = False
                    logger.info("Arm scheduler: manual override cleared at arm trigger.")
                else:
                    self._apply("arm")

            elif current_hhmm == disarm_time and last_action != "disarm":
                last_action = "disarm"
                if self._manual_override:
                    self._manual_override = False
                    logger.info("Arm scheduler: manual override cleared at disarm trigger.")
                else:
                    self._apply("disarm")

    def _apply(self, action: str):
        """arm = visitor_mode OFF (full alerts), disarm = visitor_mode ON (suppress)."""
        visitor_mode = "off" if action == "arm" else "on"
        self.engine.set_visitor_mode(visitor_mode == "on")
        self.set_setting("visitor_mode", visitor_mode)
        logger.info("Arm scheduler: %s — visitor_mode=%s", action.upper(), visitor_mode)
