# Distribution

How Aglaïa ships: one GitHub release per version tag, with a file for each
system, linked from **aglaia.bibli.cc** (docs at **aglaia.bibli.cc/docs**).

| System | File | Built by |
|---|---|---|
| macOS 15+ (Apple Silicon) | signed and notarized DMG | a Mac, `scripts/release_macos.sh` |
| Windows (x64) | installer and portable ZIP | GitHub, `release.yml`, on the tag |
| Linux (x86_64) | AppImage | GitHub, `release.yml`, on the tag |
| any | Python package on PyPI | GitHub, `publish.yml`, on the tag |

## Make a release

**1. Prepare, on `main`.** Set the version in `pyproject.toml`, add it to the
`<releases>` of `packaging/cc.bibli.aglaia.appdata.xml`, close the `[Unreleased]`
section of `CHANGELOG.md`, and run the suite.

**2. Push the tag.**

```bash
git tag v1.2.3 -m "Aglaïa 1.2.3"
git push origin v1.2.3
```

GitHub builds the Windows and Linux files and the PyPI package. Each build runs
the test suite on its own system first. The release page starts as a
**pre-release**: the website, the app's update check and `releases/latest` keep
the previous version, which is complete.

**3. Build the macOS file, on a Mac**, at any time after the tag:

```bash
git fetch --tags && git checkout v1.2.3
scripts/release_macos.sh v1.2.3
```

It stops at the first failure. In order:

1. checks: Apple Silicon, clean checkout, on the tag, same tag at GitHub, a
   signing identity, no macOS file on the release page yet;
2. `uv sync` for macOS 15 as the oldest system, in its own environment
   (`build/release-venv`; your `.venv` and your Aglaïa data are not touched).
   MLX ships one wheel per macOS version, and this Mac's own would not load on
   an older one;
3. the test suite, then the app (PyInstaller, not signed yet);
4. `--check-bundle` (below), and the oldest macOS each binary accepts;
5. `sign_and_notarize.sh` (signature with the hardened runtime, notarization,
   ticket stapled), then `build_dmg.sh` (the DMG, signed, notarized and stapled
   too), then the checksum;
6. it asks you to type the tag, and only then uploads the DMG, its copy under
   the fixed name the website links to, and `SHA256SUMS.txt`.

If you do not confirm, the files stay in `dist/`: `scripts/release_macos.sh
--upload v1.2.3` sends them later without a new build. `--dry-run` prints the
commands. `--replace` replaces a DMG already published; Homebrew then refuses it
until part 5 below is done again with the new checksum.

**4. Make it the public release.** The upload ends with the list of the files on
the page. To see it again, on any computer:

```bash
scripts/release_macos.sh --check v1.2.3
```

It fails if a file is missing. Only when it says *complete*, write the notes and run
the command it prints:

```bash
gh release edit v1.2.3 --prerelease=false --latest
```

Nothing at GitHub enforces this order: this command, or the "latest" box on the
page, works with a file missing too, and the website's macOS link is then broken.

**5. Point Homebrew at it, on `main`.** Homebrew reads `Casks/` and `Formula/` from
`main`, and nothing updates them by itself. Until this commit it installs the
previous version, so the DMG may come long after the other files. Never do it
before the DMG is on the release page.

- `Casks/aglaia.rb`: `version`, and the `sha256` the script printed (also in
  `SHA256SUMS.txt` on the release page).
- `Formula/aglaia-cli.rb`: `url`, and the `sha256` of the source archive:
  `curl -sL https://github.com/yb85/aglaia/archive/refs/tags/v1.2.3.tar.gz | shasum -a 256`

### Build a file again

For an existing tag, start the workflow by hand and choose `windows-linux` (default),
`windows`, `linux`, `macos` or `all`:

```bash
gh workflow run release.yml -f tag=v1.2.3 -f platforms=linux
```

To try the builds of a branch **before** its tag, add `trial=true`. Everything is
built and checked, nothing is published, and the tag need not exist:

```bash
gh workflow run release.yml --ref release/1.2.3 -f tag=v1.2.3 -f trial=true
```

`macos` is the fallback for when no Mac is available: the same steps on a
`macos-26` runner, if GitHub gives one within about 15 minutes. It stops if the
page already has a DMG. This is to be looked at again in February 2027, when
GitHub plans to have more macOS runners.

### Version

The version comes from the tag: `Aglaia.spec` reads `AGLAIA_VERSION` (`0.0.0-dev`
without it) and writes it in the app, and `build_dmg.sh` reads it back for the
name of the DMG. PyPI takes the one of `pyproject.toml`.

## Required GitHub secrets

The macOS ones serve only the `macos` job started by hand. Settings → Secrets and
variables → Actions:

| Secret | What | How to get it |
|---|---|---|
| `APPLE_CERT_P12_BASE64` | Developer ID Application cert **+ private key** | Keychain Access → export the identity as `.p12`, then `base64 -i cert.p12 \| pbcopy` |
| `APPLE_CERT_PASSWORD` | password set during the `.p12` export | you choose it at export time |
| `APPLE_SIGN_IDENTITY` | cert common name | `Developer ID Application: Your Name (TEAMID)` — see `security find-identity -p codesigning -v` |
| `APPLE_ID` | Apple ID email | your developer account |
| `APPLE_TEAM_ID` | 10-char team id | appleid / developer portal |
| `APPLE_APP_SPECIFIC_PASSWORD` | app-specific password for notarytool | appleid.apple.com → Sign-In & Security → App-Specific Passwords |

On your own Mac, the certificate is in the login keychain, the notarization
password in a `notarytool` profile (`xcrun notarytool store-credentials
aglaia-notary`), and a gitignored `.env` at the root of the checkout sets
`AGLAIA_SIGN_IDENTITY` (and `AGLAIA_NOTARY_PROFILE` if the profile has another
name). At GitHub, the cert/private key never leave the encrypted secret store;
the workflow drops them into an ephemeral keychain that dies with the runner.

## Missing libraries: `--check-bundle`

PyInstaller follows plain imports. A library loaded inside a function under a
`try`, or by name, can be left out: the app starts, and one feature is silently
off. `Aglaia --check-bundle` (`aglaia/bundle_check.py`) imports them all from
inside the packaged app and exits 1 if one fails; each release build runs it.
**A new dependency goes in that list**, and in `Aglaia.spec` if the check fails.

The packaged app has no Python to call: `sys.executable` is Aglaïa. The local
OCR server is therefore the app itself, started with `--mlx-vlm-server`
(`aglaia/workers/vlm/backends.py`).

## Windows installer & code signing

The same tag triggers the `build-windows` job (`windows-latest`): it
PyInstaller-builds the onedir, compiles the Inno Setup installer
(`packaging/aglaia.iss` — Start-menu shortcut + `.agl` association), and
ships `Aglaia-windows-x64-setup.exe` + a portable ZIP.

Authenticode signing is **optional**. Set both secrets below to sign the
exe and the installer; leave them unset and an *unsigned* installer + ZIP
still ship (users get a SmartScreen "unknown publisher" prompt on first
run).

| Secret | What | How to get it |
|---|---|---|
| `WINDOWS_CERT_PFX_BASE64` | Authenticode cert **+ private key** as a `.pfx`, base64-encoded | see below |
| `WINDOWS_CERT_PASSWORD` | password protecting the `.pfx` | you choose it at export time |

> **CA reality (2023+):** OV/EV code-signing certs now require the private
> key on a hardware token or HSM, so a real CA won't hand you an
> exportable `.pfx`. Genuine SmartScreen trust means a cloud-signing
> service (Azure Trusted Signing, DigiCert KeyLocker, SSL.com eSigner),
> which would need the signing steps rewritten — `signtool /f cert.pfx`
> can't consume an HSM key.

### Self-signed cert (no SmartScreen trust)

Fits the existing workflow as-is. The signature is valid and timestamped
but the root isn't trusted, so the "unknown publisher" prompt remains.
Fine for internal distribution or validating the signing plumbing.
Generate one on Windows (PowerShell), keeping the `.pfx` **outside the
repo**:

```powershell
$cert = New-SelfSignedCertificate -Type CodeSigningCert `
  -Subject "CN=bibli.cc, O=bibli.cc" -KeyUsage DigitalSignature `
  -KeySpec Signature -KeyExportPolicy Exportable `
  -KeyAlgorithm RSA -KeyLength 3072 -HashAlgorithm SHA256 `
  -CertStoreLocation Cert:\CurrentUser\My -NotAfter (Get-Date).AddYears(5)

$pw = ConvertTo-SecureString "<choose-a-password>" -Force -AsPlainText
Export-PfxCertificate -Cert "Cert:\CurrentUser\My\$($cert.Thumbprint)" `
  -FilePath "$HOME\aglaia-codesign\aglaia-codesign.pfx" -Password $pw
Remove-Item "Cert:\CurrentUser\My\$($cert.Thumbprint)" -Force
```

Then push the secrets (web UI, or `gh` once authenticated):

```powershell
$b64 = [Convert]::ToBase64String(
  [IO.File]::ReadAllBytes("$HOME\aglaia-codesign\aglaia-codesign.pfx"))
$b64 | Out-File -Encoding ascii "$HOME\aglaia-codesign\WINDOWS_CERT_PFX_BASE64.txt"
gh secret set WINDOWS_CERT_PFX_BASE64 < "$HOME\aglaia-codesign\WINDOWS_CERT_PFX_BASE64.txt"
gh secret set WINDOWS_CERT_PASSWORD   # prompts, hidden input
```

Verify the cert signs before relying on CI (same `signtool` call the
workflow uses; `verify /pa` will report an untrusted chain for a
self-signed cert — that's expected):

```powershell
signtool sign /f aglaia-codesign.pfx /p <password> /fd SHA256 `
  /tr http://timestamp.digicert.com /td SHA256 path\to\Aglaia.exe
```

## Linux AppImage

The same tag triggers the `build-linux` job (`ubuntu-22.04`: glibc 2.35, so that
older distributions can run the result). It builds the app with PyInstaller and
wraps it with `packaging/build_appimage.sh` into `Aglaia-x86_64.AppImage`
(`appimagetool`, `APPIMAGE_EXTRACT_AND_RUN=1` so no FUSE mount is needed on the
runner). The page dewarp runs on the CPU.

`packaging/cc.bibli.aglaia.appdata.xml` describes the app to software centres. Its
name, its `<id>` and the name of the `.desktop` file go together. `appimagetool`
validates it with `appstreamcli`, and stops the build on a warning; the Ubuntu
22.04 version (0.15) refuses some tags that a newer one accepts.

**There is no CUDA build target** (removed 2026-09). It existed to run the page
dewarp on a GPU. The LM solver (#59) fits the same sheet on the CPU in about
0.25 s per page, and the GPU solvers are gone (#362). The `cuda` extra installs
vLLM, for local VLM OCR from a source checkout.

## Local build, not for a release

To try the packaged app on your own computer:

```bash
uv sync --extra macos --extra gui --extra dev --extra package --extra jbig2
uv run pyinstaller Aglaia.spec --clean --noconfirm
```

Without `.env` the app is not signed: it runs on this Mac, and Gatekeeper stops
it on another one. Never publish it: it may need this Mac's version of macOS.

## Website + docs (`site/`)

Astro landing page + [Starlight](https://starlight.astro.build) docs in
one project, deployed to **Cloudflare Pages**
(`.github/workflows/site.yml`). The docs are generated from this very
`docs/` directory by `site/scripts/sync-docs.mjs`, so prose lives in one
place and never drifts. See `site/README.md`.

## Possible future additions

- **Sparkle auto-update** — ship an `appcast.xml` regenerated per release
  so the app self-updates.
- **Intel / universal2 builds** — second runner / target if non-Apple-
  Silicon demand appears (loses the MLX dewarp fast path).
