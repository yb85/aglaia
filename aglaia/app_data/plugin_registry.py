# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Installing plugins — from the registry, and from a local archive (#129/#130).

Two sources, and the difference between them is the whole point:

* **The registry** (`aglaia-plugins`) is PR-reviewed. `index.json` lists every
  plugin with a per-file sha256, so a download that does not match what the
  index says is refused before it is written. Install is one confirm — and a
  disclaimer naming the person who actually wrote it, because reviewing
  something does not make it ours.
* **A local `.aglplugin` archive** was reviewed by nobody. It is validated
  before anything is extracted, scanned for what it imports, and gated behind
  a typed sentence.

What is NOT here, deliberately: dependency installation. Not at install time,
not at runtime, never. A plugin that needs a library Aglaïa does not ship is a
PR against the host, not a `pip install` the installer runs on the user's
behalf. That one rule removes the entire supply-chain surface.

The index is signed (`index.json.minisig`, docs/plugin-store.md §3) with an
offline minisign key whose public half is `INDEX_PUBLIC_KEY` below. An index
whose signature does not verify is refused outright — never shown, never
cached — and the last copy that DID verify is used instead, with the reason
in `IndexResult.error`. Each downloaded file is then checked against the
hash the signed index gives for it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import app_data_dir
from .plugin_ctx import SLUG_RE, PluginConfig, PluginSecrets, plugin_data_dir
from .plugin_manifest import (KINDS, Manifest, ManifestError, ScanResult,
                              api_compatible, parse_manifest, scan_plugin_dir)

#: Where the registry lives. Raw files, so no API token and no rate limit
#: that matters for a once-a-day index fetch.
REGISTRY_REPO = "yb85/aglaia-plugins"
REGISTRY_BRANCH = "main"
REGISTRY_RAW = f"https://raw.githubusercontent.com/{REGISTRY_REPO}/{REGISTRY_BRANCH}"
REGISTRY_WEB = f"https://github.com/{REGISTRY_REPO}"

#: The minisign public key the plugin index must be signed with (the `.pub`
#: file's base64 line, key id A139FDE8B178D01C). Compiled in on purpose: a key
#: fetched next to the index would be replaced along with it. The secret half
#: stays offline with the maintainer. Empty would mean "signing not set up":
#: the index accepted on HTTPS + per-file hashes, `IndexResult.signed` False.
#: Rotating it means shipping a new app.
INDEX_PUBLIC_KEY = "RWQc0Hix6P05oW+V7bZ8L/v4klJktoi8QrGQzBe3WctciGhufX4kwlGi"

#: Archive limits, checked before extraction. A plugin is a few small text
#: files; anything else is either a mistake or a zip bomb.
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_MEMBERS = 200

#: Never extracted. A compiled extension cannot be reviewed by reading it,
#: which makes it exactly the thing this system cannot honestly accept.
BINARY_SUFFIXES = (".so", ".dylib", ".pyd", ".dll", ".exe", ".bin")


def installed_root(kind: str = "") -> Path:
    d = app_data_dir() / "plugins"
    if kind:
        d = d / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class RegistryEntry:
    slug: str
    kind: str
    name: str
    version: str
    summary: str = ""
    author: str = ""
    license: str = ""
    homepage: str = ""
    source_url: str = ""
    capabilities: dict = field(default_factory=dict)
    imports: tuple[str, ...] = ()
    files: dict[str, str] = field(default_factory=dict)
    api: int = 1

    @property
    def web_url(self) -> str:
        """Where to read the code. The index may pin it to the merged commit;
        without that, the directory on the default branch."""
        return self.source_url or f"{REGISTRY_WEB}/tree/{REGISTRY_BRANCH}/{self.kind}/{self.slug}"

    @property
    def first_party(self) -> bool:
        """Written by Aglaïa itself, rather than submitted by someone else.

        It changes what the install dialog can honestly say: "submitted by
        Aglaïa, not by Aglaïa" is not a disclaimer, it is a sentence that
        makes the reader distrust the rest of the dialog.

        Keyed off the maintainer address rather than a flag in the index,
        because a flag is something a submitted manifest could set."""
        return "aglaia@bibli.cc" in (self.author or "").lower()

    def declared(self) -> list[str]:
        labels = {"config": "its own settings",
                  "secrets": "stores secrets in your keychain",
                  "network": "network access",
                  "files": "reads/writes files outside its own folder",
                  "ui": "adds a window to the Plugins menu"}
        return [labels[k] for k, v in (self.capabilities or {}).items()
                if v and k in labels]


@dataclass
class IndexResult:
    entries: list[RegistryEntry] = field(default_factory=list)
    revoked: list[dict] = field(default_factory=list)
    error: str = ""
    #: True when the index verified against `INDEX_PUBLIC_KEY`. The UI says
    #: which guarantee applies.
    signed: bool = False

    def get(self, slug: str) -> Optional[RegistryEntry]:
        for e in self.entries:
            if e.slug == slug:
                return e
        return None

    def is_revoked(self, slug: str, version: str) -> Optional[str]:
        for r in self.revoked:
            if r.get("slug") == slug and str(r.get("version", "")) in (
                    "", version):
                return str(r.get("reason") or "revoked")
        return None


def _client(timeout: float, *, ipv4_first: bool = True):
    """An httpx client that does not stall on a dead IPv6 route.

    `raw.githubusercontent.com` resolves to four IPv6 addresses before four
    IPv4 ones. On a network that advertises IPv6 but does not route it — a
    common home-router state — Python tries them **strictly in order** and
    burns the full connect timeout on each. Measured here: four IPv6
    timeouts, then IPv4 connecting in 0.05 s. That is 24 seconds to fetch
    15 KB, and it is why an install felt like a hang.

    curl is fast on the same machine because it does Happy Eyeballs: it
    starts an IPv4 attempt about 200 ms in and takes whichever answers.
    httpx has no such thing, so this binds the local address to IPv4, which
    makes the resolver hand back A records only.

    Not hard-forced: `ipv4_first=False` gives a plain client, and the callers
    fall back to it. A genuinely IPv6-only network must still work, and it is
    not this code's place to decide the machine has IPv4."""
    import httpx
    limits = httpx.Timeout(timeout, connect=6.0)
    transport = None
    if ipv4_first:
        try:
            transport = httpx.HTTPTransport(local_address="0.0.0.0")
        except Exception:
            transport = None
    return httpx.Client(timeout=limits, follow_redirects=True,
                        transport=transport)


def _cache_path() -> Path:
    return app_data_dir() / "plugins" / "index-cache.json"


def _sig_cache_path() -> Path:
    return app_data_dir() / "plugins" / "index-cache.json.minisig"


def _signature_problem(raw: str, sig: str) -> str:
    """Why `sig` does not vouch for `raw` under `INDEX_PUBLIC_KEY`, or ""."""
    from .minisign import SignatureError, verify
    try:
        verify(raw.encode("utf-8"), sig, INDEX_PUBLIC_KEY)
    except SignatureError as e:
        return str(e)
    return ""


def fetch_index(*, timeout: float = 20.0,
                use_cache_on_error: bool = True) -> IndexResult:
    """Read `index.json` from the registry, falling back to the last copy.

    A network failure must not empty the list a user is looking at — they may
    be offline and still want to see what is installed and what was available
    yesterday. The error travels with the result rather than replacing it."""

    def _get(name: str) -> tuple[Optional[str], str]:
        # A SHORT connect timeout, separate from the read timeout. A host
        # that resolves to several addresses is tried one at a time, and a
        # route that black-holes costs the full connect timeout before the
        # next is tried — so a generous single timeout turns "one dead
        # address" into half a minute of apparent hang.
        e_msg = ""
        for ipv4_first in (True, False):
            try:
                with _client(timeout, ipv4_first=ipv4_first) as c:
                    r = c.get(f"{REGISTRY_RAW}/{name}")
                if r.status_code >= 400:
                    return None, f"the registry answered {r.status_code} for {name}"
                return r.text, ""
            except Exception as e:  # noqa: BLE001
                e_msg = f"cannot reach the registry — {type(e).__name__}"
                # IPv4-only failed; the machine may genuinely be IPv6-only.
                continue
        return None, e_msg

    signing = bool(INDEX_PUBLIC_KEY)
    raw, err = _get("index.json")
    sig: Optional[str] = None
    if raw is not None and signing:
        sig, sig_err = _get("index.json.minisig")
        why = _signature_problem(raw, sig) if sig is not None else sig_err
        if why:
            # Refused outright: not shown, not cached. A mismatch is also
            # what a merge looks like until the maintainer signs it, so the
            # last verified copy is the right thing to fall back to.
            raw, sig, err = None, None, f"the index signature was refused: {why}"

    if raw is not None:
        try:
            _cache_path().parent.mkdir(parents=True, exist_ok=True)
            _cache_path().write_text(raw, encoding="utf-8")
            if sig is not None:
                _sig_cache_path().write_text(sig, encoding="utf-8")
        except OSError:
            pass
    elif use_cache_on_error and _cache_path().is_file():
        try:
            cached = _cache_path().read_text(encoding="utf-8")
            cached_sig = (_sig_cache_path().read_text(encoding="utf-8")
                          if _sig_cache_path().is_file() else None)
        except OSError:
            cached, cached_sig = None, None
        # The cache is re-verified, so a copy written before signing existed,
        # or tampered with on disk, is not trusted either.
        if cached is not None and (not signing or (
                cached_sig is not None
                and not _signature_problem(cached, cached_sig))):
            raw, sig = cached, cached_sig
            err = f"{err} — showing the last copy"

    if raw is None:
        return IndexResult(error=err or "no index")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return IndexResult(error=f"the index is not valid JSON: {e}")

    out = IndexResult(error=err, revoked=list(data.get("revoked") or []),
                      signed=signing)
    for item in data.get("plugins") or []:
        kind = str(item.get("kind") or "")
        slug = str(item.get("slug") or "")
        if kind not in KINDS or not SLUG_RE.match(slug):
            continue
        out.entries.append(RegistryEntry(
            slug=slug, kind=kind, name=str(item.get("name") or slug),
            version=str(item.get("version") or "0"),
            summary=str(item.get("summary") or ""),
            author=str(item.get("author") or ""),
            license=str(item.get("license") or ""),
            homepage=str(item.get("homepage") or ""),
            source_url=str(item.get("source_url") or ""),
            capabilities=dict(item.get("capabilities") or {}),
            imports=tuple(item.get("imports") or []),
            files=dict(item.get("files") or {}),
            api=int(item.get("api", (item.get("requires") or {}).get("api", 1))),
        ))
    return out


@dataclass
class InstallResult:
    ok: bool
    message: str
    slug: str = ""
    path: Optional[Path] = None
    scan: Optional[ScanResult] = None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_member(name: str) -> bool:
    """A member path that cannot escape the plugin's own directory."""
    p = Path(name)
    if p.is_absolute() or ".." in p.parts:
        return False
    if name.startswith(("/", "\\")):
        return False
    return not any(str(name).lower().endswith(s) for s in BINARY_SUFFIXES)


def install_from_registry(entry: RegistryEntry, *,
                          timeout: float = 60.0,
                          on_progress=None) -> InstallResult:
    """Download one registry plugin, verify every file against the index, and
    install it. Nothing is written outside a temp dir until every hash
    matches — a half-installed plugin is a plugin that loads and misbehaves."""
    import httpx
    if not entry.files:
        return InstallResult(False, "the index lists no files for this plugin")

    staged: dict[str, bytes] = {}
    try:
        with _client(timeout) as c:
            total = len(entry.files)
            for i, (rel, want) in enumerate(entry.files.items(), 1):
                if on_progress is not None:
                    on_progress(i, total, rel)
                if not _safe_member(rel):
                    return InstallResult(
                        False, f"the index lists an unsafe path: {rel}")
                url = f"{REGISTRY_RAW}/{entry.kind}/{entry.slug}/{rel}"
                r = c.get(url)
                if r.status_code >= 400:
                    return InstallResult(
                        False, f"{rel} — the registry answered "
                               f"{r.status_code}")
                data = r.content
                if len(data) > MAX_FILE_BYTES:
                    return InstallResult(
                        False, f"{rel} is larger than the "
                               f"{MAX_FILE_BYTES // (1024 * 1024)} MB limit")
                got = _sha256(data)
                want_hex = str(want).split(":", 1)[-1]
                if got != want_hex:
                    return InstallResult(
                        False, f"{rel} does not match the hash the index "
                               f"gives for it, so it was refused.\n\n"
                               f"Usually this means the cached index is out "
                               f"of date and the plugin was updated since — "
                               f"hit Refresh and install again. If it "
                               f"persists, the file really is not what the "
                               f"registry says it should be.")
                staged[rel] = data
    except Exception as e:  # noqa: BLE001
        return InstallResult(False, f"download failed — {type(e).__name__}: {e}")

    return _write_plugin(entry.kind, entry.slug, staged, source="registry")


def read_archive(path: Path) -> tuple[Optional[str], dict[str, bytes], str]:
    """Validate an `.aglplugin` and return `(slug, files, error)`.

    Everything is checked BEFORE anything is written: a zip that is going to
    be refused should never have touched the disk."""
    path = Path(path)
    try:
        zf = zipfile.ZipFile(path)
    except Exception as e:  # noqa: BLE001
        return None, {}, f"not a readable archive: {e}"
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_MEMBERS:
            return None, {}, f"archive has {len(infos)} members; the limit is {MAX_MEMBERS}"
        total = sum(i.file_size for i in infos)
        if total > MAX_ARCHIVE_BYTES:
            return None, {}, (f"archive expands to {total // (1024*1024)} MB; "
                              f"the limit is {MAX_ARCHIVE_BYTES // (1024*1024)} MB")
        files: dict[str, bytes] = {}
        roots: set[str] = set()
        for info in infos:
            if info.is_dir():
                continue
            name = info.filename
            if not _safe_member(name):
                return None, {}, (
                    f"refused: {name}. Archives may not contain absolute or "
                    f"'..' paths, or compiled extensions — a compiled "
                    f"extension cannot be reviewed by reading it.")
            if info.file_size > MAX_FILE_BYTES:
                return None, {}, f"{name} is over the per-file limit"
            parts = Path(name).parts
            # Tolerate both `slug/…` and a flat archive.
            if len(parts) > 1:
                roots.add(parts[0])
                rel = str(Path(*parts[1:]))
            else:
                rel = name
            files[rel] = zf.read(info)
        if len(roots) > 1:
            return None, {}, (f"archive holds several top-level directories "
                              f"({', '.join(sorted(roots))}); a plugin is one")
    if "aglaia-plugin.toml" not in files:
        return None, {}, "no aglaia-plugin.toml in the archive"
    slug = next(iter(roots), "")
    return (slug or None), files, ""


def stage_archive(path: Path) -> tuple[Optional[Manifest], dict[str, bytes],
                                       Optional[ScanResult], str]:
    """Validate + parse + scan an archive without installing it.

    The dialog needs all three before it can ask the user anything: what the
    plugin claims, what it actually imports, and where the two disagree."""
    import tempfile
    slug_hint, files, err = read_archive(path)
    if err:
        return None, {}, None, err
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for rel, data in files.items():
            fp = d / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(data)
        try:
            man = parse_manifest(d / "aglaia-plugin.toml")
        except ManifestError as e:
            return None, files, None, str(e)
        if slug_hint and slug_hint != man.slug:
            return None, files, None, (
                f"the archive's folder is {slug_hint!r} but the manifest says "
                f"{man.slug!r}")
        tops = [r for r in files if r.endswith(".py") and "/" not in r]
        if man.entry not in tops:
            return None, files, None, (
                f"the manifest's entry {man.entry!r} is not in the archive")
        if len(tops) > 1:
            return None, files, None, (
                f"a plugin is ONE top-level module; this has "
                f"{', '.join(sorted(tops))}")
        ok, why = api_compatible(man)
        if not ok:
            return man, files, None, why
        scan = scan_plugin_dir(d, man)
    return man, files, scan, ""


def install_from_archive(path: Path, kind: str) -> InstallResult:
    man, files, scan, err = stage_archive(path)
    if err or man is None:
        return InstallResult(False, err or "unreadable archive")
    return _write_plugin(kind or man.kind or "destinations", man.slug, files,
                         source="zip", scan=scan)


def _write_plugin(kind: str, slug: str, files: dict[str, bytes], *,
                  source: str, scan: Optional[ScanResult] = None
                  ) -> InstallResult:
    if kind not in KINDS:
        return InstallResult(False, f"unknown plugin kind {kind!r}")
    if not SLUG_RE.match(slug):
        return InstallResult(False, f"unusable slug {slug!r}")
    dest = installed_root(kind) / slug
    # Replace atomically-ish: write beside, then swap. A half-written plugin
    # directory is one that loads and misbehaves.
    staging = installed_root(kind) / f".{slug}.staging"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for rel, data in files.items():
            fp = staging / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(data)
        try:
            man = parse_manifest(staging / "aglaia-plugin.toml", kind=kind,
                                 expect_slug=slug)
        except ManifestError as e:
            shutil.rmtree(staging, ignore_errors=True)
            return InstallResult(False, str(e))
        ok, why = api_compatible(man)
        if not ok:
            shutil.rmtree(staging, ignore_errors=True)
            return InstallResult(False, why)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        staging.rename(dest)
    except OSError as e:
        shutil.rmtree(staging, ignore_errors=True)
        return InstallResult(False, f"could not write the plugin: {e}")

    _record(slug, kind, man, source)
    _accept_entry(kind, dest, man)
    return InstallResult(True, f"{man.name} {man.version} installed.",
                         slug=slug, path=dest, scan=scan)


def _accept_entry(kind: str, dest: Path, man: Manifest) -> None:
    """Record the installed module in the SAME acceptance ledger the drop-in
    trust gate uses.

    Consent already happened — in the registry dialog, or by typing the trust
    sentence for an archive. Asking again on the next launch would be asking
    about a decision the user has just made, and a warning that fires when
    nothing is wrong is one people learn to dismiss.

    But it goes in the ledger rather than bypassing it, so the two paths keep
    one source of truth: the sha is recorded, and a plugin whose file changes
    on disk afterwards still reverts to pending and re-asks.

    `processors` and `ocr` only — a destination is loaded by `destinations.py`
    from its own manifest and never enters this table."""
    if kind not in ("processors", "ocr"):
        return
    entry = dest / man.entry
    if not entry.is_file():
        return
    try:
        from . import db as cfg
        from .plugins import sha256_file
        with cfg.session() as conn:
            cfg.acknowledge_plugin(conn, kind, entry, sha256_file(entry))
            conn.commit()
    except Exception as e:  # noqa: BLE001 — a plugin that installs but needs
        # one extra confirmation is a nuisance; a failed install is worse.
        print(f"[plugins] could not pre-accept {man.slug}: {e}")


# ── the installed record ──────────────────────────────────────────────

def _record(slug: str, kind: str, man: Manifest, source: str) -> None:
    """Remember where a plugin came from — the tab shows it for as long as it
    is installed. A one-time warning that vanishes is a warning the user
    forgets he accepted."""
    from . import db as cfg
    try:
        with cfg.session() as conn:
            data = cfg.get(conn, "installed_plugins", {}) or {}
            if not isinstance(data, dict):
                data = {}
            data[slug] = {"kind": kind, "version": man.version,
                          "name": man.name, "author": man.author,
                          "source": source, "license": man.license,
                          "capabilities": man.capabilities}
            cfg.set(conn, "installed_plugins", data)
            conn.commit()
    except Exception:
        pass


def _version_tuple(v: str) -> tuple:
    """A comparable version. Unparseable parts sort as 0 rather than raising —
    a plugin with an odd version string must not break the update check for
    every other one."""
    out = []
    for part in str(v or "0").split("."):
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        out.append(int(digits) if digits else 0)
    return tuple(out) + (0,) * (4 - len(out))


def update_available(slug: str, registry_version: str) -> bool:
    """Is the registry's copy newer than what is installed?

    Strictly newer, not merely different: a registry that has gone BACKWARDS
    — a plugin pulled and an older one published under the same slug — should
    not be offered as an update, and re-offering the same version forever is
    how an update badge becomes wallpaper."""
    rec = installed_record(slug)
    if not rec:
        return False
    return _version_tuple(registry_version) > _version_tuple(rec.get("version"))


def update_from_registry(entry, *, on_progress=None) -> InstallResult:
    """Replace a plugin's CODE, keeping everything it owns.

    Not uninstall-then-install. Uninstall deletes the plugin's data directory,
    its settings and its secrets — which for the stamp remover means every
    hand-traced stamp in the library, and for a destination means the SMTP
    password. Updating must not cost the user their work; `_write_plugin`
    already swaps the code directory atomically and touches nothing else, so
    an update is simply an install over the top.

    Consent is not re-asked: the user is updating something they already chose,
    from the same reviewed registry. The manifest is re-scanned though, and a
    version that declares NEW capabilities is refused rather than waved
    through — "I trusted it when it only read files" is not consent to a
    version that has learned to use the network.
    """
    before = installed_record(entry.slug)
    old_caps = {k for k, v in (before.get("capabilities") or {}).items() if v}
    new_caps = {k for k, v in (entry.capabilities or {}).items() if v}
    gained = sorted(new_caps - old_caps)
    if gained:
        return InstallResult(
            False,
            f"{entry.name} {entry.version} asks for more than the version you "
            f"have: {', '.join(gained)}. Remove it and install the new "
            f"version if you want to allow that.",
            slug=entry.slug)
    return install_from_registry(entry, on_progress=on_progress)


def installed_record(slug: str = "") -> dict:
    from . import db as cfg
    try:
        with cfg.session() as conn:
            data = cfg.get(conn, "installed_plugins", {}) or {}
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return data.get(slug, {}) if slug else data


def set_disabled(slug: str, disabled: bool) -> None:
    from . import db as cfg
    try:
        with cfg.session() as conn:
            data = cfg.get(conn, "installed_plugins", {}) or {}
            rec = dict(data.get(slug) or {})
            rec["disabled"] = bool(disabled)
            data[slug] = rec
            cfg.set(conn, "installed_plugins", data)
            conn.commit()
    except Exception:
        pass


def is_disabled(slug: str) -> bool:
    return bool(installed_record(slug).get("disabled"))


def _forget_entry(kind: str, dest: Path) -> None:
    """Drop the acceptance row when a plugin is removed.

    Otherwise a later install of a DIFFERENT plugin at the same path inherits
    consent the user gave to the old one."""
    try:
        from . import db as cfg
        from .plugins import _manifest_entry
        entry = _manifest_entry(dest)
        if entry is None:
            return
        with cfg.session() as conn:
            cfg.forget_plugin(conn, entry)
            conn.commit()
    except Exception:
        pass


def uninstall(slug: str) -> InstallResult:
    """Remove the code, the settings, the scratch dir and the secrets.

    All four, because "uninstalled" that leaves a password in the keychain is
    not uninstalled."""
    rec = installed_record(slug)
    kind = str(rec.get("kind") or "")
    removed = []
    for k in ([kind] if kind else list(KINDS)):
        d = installed_root(k) / slug
        if d.is_dir():
            # Before the files go: the acceptance row is keyed by the entry
            # module's path, and once the directory is gone there is nothing
            # left to read the manifest from.
            _forget_entry(k, d)
            shutil.rmtree(d, ignore_errors=True)
            removed.append(str(d))
    try:
        cfgdb = PluginConfig(slug)
        PluginSecrets(slug, cfgdb).purge()
    except Exception:
        pass
    data_dir = plugin_data_dir(slug, create=False)
    if data_dir.is_dir():
        shutil.rmtree(data_dir, ignore_errors=True)
        removed.append(str(data_dir))
    # `ignore_errors` is what makes the loop above survive one stubborn file,
    # and it is also what let uninstall report success over a directory that
    # is still there. Check, and say so: settings the user asked to be gone,
    # still on disk, is not a detail to swallow.
    left = [d for d in ([data_dir] + [installed_root(k) / slug
                                      for k in ([kind] if kind else KINDS)])
            if d.exists()]
    from . import db as cfg
    try:
        with cfg.session() as conn:
            data = cfg.get(conn, "installed_plugins", {}) or {}
            data.pop(slug, None)
            cfg.set(conn, "installed_plugins", data)
            conn.commit()
    except Exception:
        pass
    if not removed:
        return InstallResult(False, f"{slug} was not installed")
    if left:
        return InstallResult(False, f"{slug} could not be fully removed — "
                                    f"some of its files are still in use.",
                             slug=slug)
    return InstallResult(True, f"{slug} removed, with its settings and "
                               f"secrets.", slug=slug)


def list_installed() -> list[dict]:
    """Every plugin directory under APP_DATA, with its manifest and record."""
    out: list[dict] = []
    for kind in KINDS:
        root = installed_root(kind)
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name.startswith(("." , "_")):
                continue
            try:
                man = parse_manifest(d / "aglaia-plugin.toml", kind=kind,
                                     expect_slug=d.name)
            except ManifestError as e:
                out.append({"slug": d.name, "kind": kind, "dir": d,
                            "manifest": None, "error": str(e),
                            "record": installed_record(d.name)})
                continue
            out.append({"slug": d.name, "kind": kind, "dir": d,
                        "manifest": man, "error": "",
                        "record": installed_record(d.name)})
    return out
