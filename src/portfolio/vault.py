"""Login details for the portal, kept in the OS credential store (Windows Credential Manager, or the Linux keyring via the
`keyring` package) and nowhere else: not in files, .env, code, logs, git, prompts or Telegram.

(The OTP still comes through the trading bot's own Telegram bot, configured in .env.)"""

import os
import re
from dataclasses import dataclass, fields
from typing import Dict, List

SERVICE = "ai-trading-bot/integrated-portfolio"
RULES = {
    "mobile": (re.compile(r"[6-9]\d{9}"), "a 10-digit Indian mobile number"),
    "mpin": (re.compile(r"\d{4,6}"), "4 to 6 digits"),
    "customer_id": (re.compile(r"\d*"), "digits, or empty when the mobile number has one customer ID"),
}


class MissingCredentials(Exception):
    """Setup has not been run (or was only partly completed) for this backend."""


class InsecureStore(Exception):
    """The credential store would keep secrets in a plain file or nowhere at all."""


@dataclass(frozen=True, repr=False)
class Credentials:
    mobile: str
    mpin: str
    customer_id: str

    def __repr__(self) -> str:  # never let a secret reach a log line or a traceback
        return "Credentials(<hidden>)"


def problems(values: Dict[str, str]) -> List[str]:
    """What is wrong with each field, as '<field>: expected <format>'; empty when all are valid. Values are never echoed."""
    return [f"{name}: expected {hint}" for name, (pattern, hint) in RULES.items() if not pattern.fullmatch(values.get(name, ""))]


def _backend():
    return _KeyringBackend()


def use_login_session_bus(bus: str = "") -> bool:
    """Point a process started without a desktop session (cron @reboot) at the logged-in user's D-Bus, where the Linux
    keyring lives; without it `keyring` finds no store. True when it set the address, False when one was already set or
    nobody is logged in (or not on Linux)."""
    if os.getenv("DBUS_SESSION_BUS_ADDRESS") or not hasattr(os, "getuid"):
        return False
    bus = bus or f"/run/user/{os.getuid()}/bus"
    if not os.path.exists(bus):
        return False
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return True


class _KeyringBackend:
    """Windows Credential Manager (or whatever secure OS store `keyring` finds); refuses an insecure fallback."""

    def _store(self):
        import keyring

        if use_login_session_bus():
            keyring.core.init_backend()  # it may have been chosen before the bus was known
        backend = keyring.get_keyring()
        kind = f"{type(backend).__module__}.{type(backend).__name__}"
        if kind.startswith(("keyring.backends.fail", "keyrings.alt", "keyring.backends.null")):
            raise InsecureStore(f"no secure credential store available ({kind}); on Linux, log in to the desktop first")
        return keyring

    def save(self, values: Dict[str, str]) -> None:
        store = self._store()
        for name, value in values.items():
            store.set_password(SERVICE, name, value)

    def load(self) -> Dict[str, str]:
        store = self._store()
        return {f: v for f in values_fields() if (v := store.get_password(SERVICE, f)) is not None}

    def forget(self) -> None:
        import keyring.errors

        store = self._store()
        for f in values_fields():
            try:
                store.delete_password(SERVICE, f)
            except keyring.errors.PasswordDeleteError:
                pass


def values_fields() -> List[str]:
    return [f.name for f in fields(Credentials)]


def save(creds: Credentials) -> None:
    """Validate and store every field; nothing is stored if any field is invalid."""
    values = {f: getattr(creds, f) for f in values_fields()}
    wrong = problems(values)
    if wrong:
        raise ValueError("; ".join(wrong))
    _backend().save(values)


def load() -> Credentials:
    """Read the stored credentials; raises MissingCredentials if setup has not been completed."""
    values = _backend().load()
    missing = sorted(f for f in values_fields() if f not in values)
    if missing:
        raise MissingCredentials(f"not set up: {', '.join(missing)} (run: python -m src.portfolio setup)")
    return Credentials(**values)


def forget() -> None:
    """Delete the stored credentials (missing ones are ignored)."""
    _backend().forget()
