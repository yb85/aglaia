# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""What a plugin is handed instead of the host's internals (#127).

A plugin needs three things the app already has: somewhere to keep settings,
somewhere to keep a credential, and somewhere to write a file. Left to itself
it would reach for `sqlite3`, `keyring` and `pathlib` — and then it would be
holding the app's own config DB, the app's own keychain namespace, and a path
to anywhere. `PluginContext` hands it a bounded version of each, and those
modules stay off the import allow-list so reaching around it is a *visible*
violation a reviewer can act on.

Read `docs/plugin-store.md` §1 before assuming this is a security boundary. It
is not: an in-process plugin can `import keyring` and read anything the user
can. What this buys is that accidents are impossible, intent is declared, and
misuse is legible. The boundary is the review.

Layout, all under ``<APP_DATA>/plugins/data/<slug>/``:

    config.db   one `kv` table, this plugin's settings
    files/      scratch — a cached model, a temp render

One file per plugin, so a plugin that corrupts or bloats its store damages
nothing but itself, and uninstalling is a directory removal.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from . import app_data_dir

#: A slug names a directory, a keychain namespace and a config file, so it is
#: validated once, here, and nowhere else has to wonder. Lowercase only: two
#: plugins differing by case would collide on a case-insensitive filesystem.
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$")

#: Keychain service shared by every plugin. The plugin never supplies it.
SECRET_SERVICE = "aglaia.plugin"

#: Separator between slug and key inside the keychain username. U+001F is a
#: control character: `SLUG_RE` cannot produce it and `_check_key` refuses it,
#: so no plugin can build a username that lands in another's namespace.
NS_SEP = "\x1f"

#: Keys are names the user may see in a settings form, not free-form blobs.
KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def validate_slug(slug: str) -> str:
    if not isinstance(slug, str) or not SLUG_RE.match(slug):
        raise ValueError(
            f"invalid plugin slug {slug!r}: 3-40 chars, lowercase letters, "
            f"digits and hyphens, not starting or ending with a hyphen")
    return slug


def _check_key(key: str) -> str:
    if not isinstance(key, str) or not KEY_RE.match(key):
        raise ValueError(
            f"invalid key {key!r}: letters, digits, '_', '.', '-'; "
            f"1-64 chars, starting alphanumeric")
    return key


def plugin_data_dir(slug: str, *, create: bool = True) -> Path:
    """``<APP_DATA>/plugins/data/<slug>/`` — created on access.

    `create=False` for the one caller that is about to DELETE the directory:
    creating it there means uninstall removes a folder it just made, and on a
    failure leaves a fresh empty one behind."""
    d = app_data_dir() / "plugins" / "data" / validate_slug(slug)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


# ── settings ──────────────────────────────────────────────────────────

class PluginConfig:
    """A plugin's own key/value store, in its own SQLite file.

    Values round-trip through JSON, so a plugin gets back the type it put in
    rather than a string it has to parse — the app's own config DB works the
    same way, and a plugin author should not have to learn a second rule."""

    def __init__(self, slug: str, path: Optional[Path] = None) -> None:
        self.slug = validate_slug(slug)
        self.path = Path(path) if path is not None else (
            plugin_data_dir(self.slug) / "config.db")
        self._ensure()

    @contextlib.contextmanager
    def _connect(self):
        """A connection that is committed AND closed.

        `with sqlite3.connect(...) as conn` commits the transaction and leaves
        the connection open — so every get and set leaked a file handle, and
        the handles kept the file alive until the garbage collector felt like
        it. POSIX deletes an open file anyway; Windows does not, which is how
        uninstalling a plugin came to leave its settings on disk."""
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _ensure(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS kv ("
                " key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    # Host-reserved rows. `KEY_RE` refuses a leading underscore, so a plugin
    # calling `get`/`set` can never name one of these — the reserved namespace
    # is unreachable through the plugin-facing API, by construction.
    def _raw_get(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return default

    def _raw_set(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO kv (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value, ensure_ascii=False)))
            conn.commit()

    def _raw_delete(self, key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM kv WHERE key = ?", (key,))
            conn.commit()

    def get(self, key: str, default: Any = None) -> Any:
        _check_key(key)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return default

    def set(self, key: str, value: Any) -> None:
        _check_key(key)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO kv (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value, ensure_ascii=False)))
            conn.commit()

    def delete(self, key: str) -> None:
        _check_key(key)
        with self._connect() as conn:
            conn.execute("DELETE FROM kv WHERE key = ?", (key,))
            conn.commit()

    def all(self) -> dict[str, Any]:
        """The plugin's own settings. Host-reserved rows (the secret index,
        the no-keychain fallback) are not settings and are not listed —
        `all()` feeds a settings form, and a password does not belong in one."""
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM kv").fetchall()
        out: dict[str, Any] = {}
        for r in rows:
            if str(r["key"]).startswith("_"):
                continue
            try:
                out[r["key"]] = json.loads(r["value"])
            except Exception:
                continue
        return out


# ── secrets ───────────────────────────────────────────────────────────

class PluginSecrets:
    """A plugin's own corner of the OS keychain.

    Constructed BY THE HOST with the slug already bound — there is no argument
    a plugin can pass to reach another's namespace, because the namespace is
    not an argument. `keys()` returns names, never values: a settings form
    needs to know whether a password is set, not what it is.

    Falls back to the plugin's own config DB, under a reserved key prefix, when
    no OS keychain is reachable — the same trade the host makes for the Mistral
    key (see `app_data/secrets.py`). `available` says which one is in use so a
    UI can tell the user his credential is on disk in the clear."""

    _FALLBACK_PREFIX = "__secret__."

    def __init__(self, slug: str,
                 config: Optional["PluginConfig"] = None) -> None:
        self.slug = validate_slug(slug)
        self._config = config if config is not None else PluginConfig(slug)

    # -- backend -------------------------------------------------------
    def _env_key(self, key: str) -> str:
        """This secret's name in ``APP_DATA/.env``. Namespaced by slug, and
        uppercased like every other line in that file."""
        import re
        safe = re.sub(r"[^A-Za-z0-9]+", "_", f"{self.slug}_{key}")
        return f"AGLAIA_PLUGIN_{safe.upper()}"

    def _keyring(self, *, for_write: bool = False):
        """The keyring module, or None when it must not be used.

        `for_write` is the whole of the plaintext switch. Headless runs STORE
        in the 0600 .env rather than in a keychain a cron job or systemd unit
        cannot unlock (see `aglaia.app_data.secrets.use_plaintext_store`) —
        but that same function promises "nothing already in a keychain becomes
        unreachable", and reading through this helper broke the promise: with
        the headless store on, a plugin configured in the GUI reported every
        secret as missing, so `--send-to` refused a correctly configured
        destination and told the user to configure it again (#166).
        """
        if for_write:
            try:
                from aglaia.app_data.secrets import plaintext_store
                if plaintext_store():
                    return None
            except Exception:
                pass
        try:
            import keyring
            from keyring.backends.fail import Keyring as _Fail
            backend = keyring.get_keyring()
            if isinstance(backend, _Fail):
                return None
            return keyring
        except Exception:
            return None

    @property
    def available(self) -> bool:
        """True when a real OS keychain is holding these, False when they are
        falling back to the plugin's own (plaintext) config file."""
        return self._keyring() is not None

    def _username(self, key: str) -> str:
        return f"{self.slug}{NS_SEP}{_check_key(key)}"

    # -- api -----------------------------------------------------------
    def get(self, key: str) -> Optional[str]:
        # Order mirrors the app's own key lookup: the plaintext file first,
        # so a headless box reads what it wrote, then the keychain, then the
        # legacy config-DB fallback — nothing stored by an older build
        # becomes unreachable.
        from aglaia.app_data.secrets import _read_env_file
        env = _read_env_file().get(self._env_key(_check_key(key)))
        if env:
            return env
        kr = self._keyring()
        if kr is not None:
            try:
                v = kr.get_password(SECRET_SERVICE, self._username(key))
                if v is not None:
                    return v
            except Exception:
                pass
        v = self._config._raw_get(self._FALLBACK_PREFIX + _check_key(key))
        return str(v) if isinstance(v, str) else None

    def set(self, key: str, value: str) -> None:
        _check_key(key)
        if value is None:
            self.delete(key)
            return
        kr = self._keyring(for_write=True)
        if kr is not None:
            try:
                kr.set_password(SECRET_SERVICE, self._username(key),
                                str(value))
                # One home only: a stale plaintext copy is exactly the
                # thing a keychain was meant to prevent — clear both the
                # .env line and the legacy config-DB row.
                self._config._raw_delete(self._FALLBACK_PREFIX + key)
                from aglaia.app_data.secrets import (_read_env_file,
                                                     _write_env_file)
                values = _read_env_file()
                if values.pop(self._env_key(key), None) is not None:
                    _write_env_file(values)
                self._remember(key)
                return
            except Exception:
                pass
        # No keychain (or a headless run): the 0600 .env in APP_DATA, the
        # same file the Mistral key falls back to.
        from aglaia.app_data.secrets import _read_env_file, _write_env_file
        values = _read_env_file()
        values[self._env_key(key)] = str(value)
        _write_env_file(values)
        self._config._raw_delete(self._FALLBACK_PREFIX + key)
        self._remember(key)

    def delete(self, key: str) -> None:
        _check_key(key)
        kr = self._keyring()
        if kr is not None:
            try:
                kr.delete_password(SECRET_SERVICE, self._username(key))
            except Exception:
                pass
        from aglaia.app_data.secrets import _read_env_file, _write_env_file
        values = _read_env_file()
        if values.pop(self._env_key(key), None) is not None:
            _write_env_file(values)
        self._config._raw_delete(self._FALLBACK_PREFIX + key)
        self._forget(key)

    def keys(self) -> list[str]:
        """Names of the secrets this plugin has stored. Never values.

        Kept as an index in the plugin's config DB because `keyring` has no
        portable "list what I stored" call — the Secret Service can enumerate,
        the macOS backend cannot."""
        idx = self._config._raw_get("__secret_keys__", [])
        return sorted(idx) if isinstance(idx, list) else []

    def _remember(self, key: str) -> None:
        idx = set(self.keys()) | {key}
        self._config._raw_set("__secret_keys__", sorted(idx))

    def _forget(self, key: str) -> None:
        idx = set(self.keys()) - {key}
        self._config._raw_set("__secret_keys__", sorted(idx))

    def purge(self) -> None:
        """Drop every secret this plugin stored — used at uninstall."""
        for key in self.keys():
            self.delete(key)


# ── the context ───────────────────────────────────────────────────────

@dataclass
class PluginContext:
    """Everything a plugin is allowed to reach in the host.

    The host builds it; the plugin receives it. Deliberately small: each field
    replaces one import that is not on the allow-list, and nothing here hands
    out a path, a connection or a credential belonging to anyone else."""

    slug: str
    version: str = "0.0.0"
    config: PluginConfig = None          # type: ignore[assignment]
    secrets: Optional[PluginSecrets] = None
    log: Callable[[str], None] = None    # type: ignore[assignment]

    @property
    def data_dir(self) -> Path:
        """Scratch space for this plugin — created on access."""
        d = plugin_data_dir(self.slug) / "files"
        d.mkdir(parents=True, exist_ok=True)
        return d


def build_context(slug: str, *, version: str = "0.0.0",
                  wants_secrets: bool = False,
                  log: Optional[Callable[[str], None]] = None
                  ) -> PluginContext:
    """The host's constructor. `wants_secrets` comes from the manifest, so a
    plugin that never declared secrets has no object to misuse — and the user
    saw "stores secrets" in the install dialog for one that did."""
    slug = validate_slug(slug)
    config = PluginConfig(slug)
    return PluginContext(
        slug=slug,
        version=str(version),
        config=config,
        secrets=PluginSecrets(slug, config) if wants_secrets else None,
        log=log or (lambda msg: print(f"[plugin:{slug}] {msg}", flush=True)),
    )


# ── declared settings ─────────────────────────────────────────────────
#
# `Field` and `FieldSettings` live here, not in `plugin_api`, so a BUILT-IN
# component (the OpenAI-endpoint OCR engine) can declare settings the same
# way a destination does without importing `plugin_api` — which itself
# imports the OCR package, so that import would be circular. `plugin_api`
# re-exports both; plugins keep importing them from there.

@dataclass(frozen=True)
class Field:
    """One setting a destination needs, described so the GUI can render it
    without knowing what the destination is.

    Same idea as the OCR tab reading engine capability flags instead of
    hard-coding engine names: the host draws a form from data, so a plugin
    nobody anticipated still gets a proper settings panel.

    `kind` is one of ``"str"``, ``"int"``, ``"bool"``, ``"choice"``,
    ``"secret"``, ``"headers"``. A ``secret`` field is rendered masked and
    stored in `ctx.secrets`; every other kind is stored in `ctx.config`.

    ``headers`` is a **list the user grows**: a name, a value, an *Add*
    button, and one removable tag per header already stored. The names live
    in `ctx.config` (they are not secret, and the user must see which headers
    are set); each value lives in `ctx.secrets` under ``<key>.<name>``, and is
    never shown again. Read them with `Destination.headers(key)`.

    It exists because a service that sits behind an authenticating proxy
    needs headers nobody anticipated — Cloudflare Access wants
    ``CF-Access-Client-Id`` and ``CF-Access-Client-Secret``, the next one will
    want something else. A field per proxy would be a new plugin release per
    proxy.
    """

    key: str
    label: str
    kind: str = "str"
    default: Any = ""
    help: str = ""
    required: bool = False
    choices: tuple[str, ...] = ()
    #: For "str": a hint the GUI can show greyed inside an empty box.
    placeholder: str = ""


class FieldSettings:
    """Reads the settings a class declares in `CONFIG_FIELDS` /
    `SECRET_FIELDS` through its `ctx`. Shared by `Destination` and any
    host component that wants the generic settings form
    (`gui/PluginsTab.PluginSettingsDialog`), which needs only these methods,
    the two field tuples, `name` / `display` / `description`, `ctx` and
    `check()`."""

    CONFIG_FIELDS: tuple[Field, ...] = ()
    SECRET_FIELDS: tuple[Field, ...] = ()
    ctx: Optional[PluginContext] = None

    # ── settings, read through the context ────────────────────────────
    def conf(self, key: str, default: Any = None) -> Any:
        """This destination's setting, falling back to the field's declared
        default before the caller's — so a plugin reads `self.conf("port")`
        and gets 587, not None, on a fresh install."""
        if self.ctx is not None:
            got = self.ctx.config.get(key, None)
            if got is not None and got != "":
                return got
        for f in self.CONFIG_FIELDS:
            if f.key == key:
                return f.default if default is None else default
        return default

    def secret(self, key: str) -> str:
        if self.ctx is None or self.ctx.secrets is None:
            return ""
        return self.ctx.secrets.get(key) or ""

    def header_names(self, key: str = "extra_headers") -> list[str]:
        """Names stored in a ``headers`` field, in the order they were added.
        Names only — safe to log, safe to show."""
        raw = self.conf(key, "") or ""
        if isinstance(raw, (list, tuple)):
            return [str(n) for n in raw]
        try:
            got = json.loads(str(raw)) if str(raw).strip() else []
        except Exception:
            return []
        return [str(n) for n in got] if isinstance(got, list) else []

    def headers(self, key: str = "extra_headers") -> dict[str, str]:
        """``{name: value}`` for a ``headers`` field, values read from the
        keychain. A name whose value is missing is skipped rather than sent
        empty: an empty credential header reads to a proxy as a wrong one."""
        out: dict[str, str] = {}
        for name in self.header_names(key):
            value = self.secret(f"{key}.{name}")
            if value:
                out[name] = value
        return out

    def missing_settings(self) -> list[str]:
        """Labels of required fields that are still empty. The host shows
        these instead of letting a send fail on the far end for a reason the
        user could have been told locally."""
        out: list[str] = []
        for f in self.CONFIG_FIELDS:
            if f.required and not str(self.conf(f.key) or "").strip():
                out.append(f.label)
        for f in self.SECRET_FIELDS:
            if f.kind == "headers":
                if f.required and not self.headers(f.key):
                    out.append(f.label)
            elif f.required and not self.secret(f.key):
                out.append(f.label)
        return out
