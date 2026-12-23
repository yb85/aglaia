# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/
"""The `aglaia` subcommand CLI (Typer).

`aglaia [global opts] <command> [opts] [args]`. `gui` is the default command:
`aglaia` and `aglaia ~/book.agl` both open the GUI. See docs/subcommand-cli.md.

:func:`run` is the process entry point (called by ``aglaia/__main__.py`` after
the multiprocessing-spawn wiring).
"""

from __future__ import annotations

import sys
from typing import Annotated, Optional

import typer

from aglaia.cli.commands import gui as _gui
from aglaia.cli.commands import list_cmd as _list
from aglaia.cli.commands import ocr as _ocr
from aglaia.cli.commands import plugins as _plugins
from aglaia.cli.commands import run as _run
from aglaia.cli.commands import server as _server
from aglaia.cli.commands import setup as _setup
from aglaia.cli.commands import skill as _skill
from aglaia.cli.commands import version as _version

#: The base class of the usage errors Typer raises (bad option, missing
#: argument, …). Typer >= 0.26 VENDORS click as `typer._click` and drops the
#: dependency on the standalone package, so `click.ClickException` — which is
#: what an `import click` gives you — no longer catches anything Typer throws,
#: and `import click` itself is an undeclared dependency that may not resolve
#: at all. Taking the class from Typer keeps the handler correct on both sides
#: of that split. (CI caught the regression: MissingParameter / NoSuchOption
#: escaping `run()` as tracebacks instead of becoming exit code 2.)
try:                                              # typer >= 0.26
    from typer._click.exceptions import ClickException as _ClickException
except ImportError:                               # typer <= 0.25
    from click.exceptions import ClickException as _ClickException

#: First-token names that are real commands (not the default `gui`).
KNOWN_COMMANDS = {"gui", "run", "ocr", "setup", "server", "list", "version", "plugins", "skill"}


def _version_callback(value: bool) -> None:
    if value:
        from aglaia.version import get_version
        typer.echo(f"Aglaïa {get_version()}")
        raise typer.Exit()


app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    pretty_exceptions_enable=False,
    help="Aglaïa — webcam book scanner: capture, dewarp, binarize, OCR to PDF/Markdown.",
)


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True,
                     help="Print the version and exit."),
    ] = False,
) -> None:
    """Global options apply to every command."""


app.command("gui")(_gui.gui)
app.command("run")(_run.run)
app.command("ocr")(_ocr.ocr)
app.command("setup")(_setup.setup)
app.command("server")(_server.server)
app.command("list")(_list.list_)
app.add_typer(_plugins.plugins_app, name="plugins")
app.command("version")(_version.version)
app.command("skill")(_skill.skill)


def _prepare_args(argv: Optional[list[str]]) -> list[str]:
    """Inject the default command (`gui`) when the first token isn't a command.

    `aglaia` → `gui`; `aglaia book.agl` → `gui book.agl`. `-h`/`--help`/
    `--version` pass through to the root. Old flat flags (`--headless`, …) fall
    to `gui` as unknown options and error out — the intended clean break."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return ["gui"]
    first = args[0]
    if first in KNOWN_COMMANDS or first in ("-h", "--help", "--version"):
        return args
    return ["gui", *args]


def run(argv: Optional[list[str]] = None) -> int:
    """Dispatch the CLI and return a process exit code."""
    args = _prepare_args(argv)
    # Every command but `gui` is headless, and a headless install must not
    # depend on a keychain: on Linux it is a session service that a cron job,
    # an ssh session or a systemd unit cannot unlock, so a key written there
    # is unreadable exactly where the batch needs it — and the failure looks
    # like a wrong key. Those commands therefore write secrets to the 0600
    # `APP_DATA/.env`. Reading still checks the env var, the file and the
    # keychain, so a key stored by the GUI keeps working.
    # `AGLAIA_SECRETS_PLAINTEXT=0` forces the keychain back.
    if args and args[0] != "gui":
        try:
            from aglaia.app_data.secrets import use_plaintext_store
            use_plaintext_store(True)
        except Exception:
            pass
    command = typer.main.get_command(app)
    try:
        # Outside standalone mode Click does not raise `Exit(n)`: it RETURNS n.
        rv = command(args=args, standalone_mode=False)
        return rv if isinstance(rv, int) else 0
    except typer.Exit as exc:                     # typer.Exit / --version
        return int(getattr(exc, "exit_code", 0))
    except typer.Abort:                           # Ctrl-C
        return 130
    except _ClickException as exc:                # usage errors, etc.
        exc.show()
        return exc.exit_code
    except SystemExit as exc:                     # spec parsers raise SystemExit
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
