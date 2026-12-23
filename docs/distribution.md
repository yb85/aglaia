# Distribution

How Aglaïa ships: a signed, notarized macOS `.app` in a DMG, built by
GitHub Actions on a version tag, downloaded from a slick landing page at
**aglaia.bibli.cc** with docs at **aglaia.bibli.cc/docs**.

> **Runtime is macOS-only.** Apple Vision (page/OCR) and Speech (voice
> control) are hard pyobjc dependencies, and `mlx` (dewarp) is Apple
> Silicon. Releases therefore target **Apple Silicon macOS** only.

## Release pipeline (`.github/workflows/release.yml`)

Trigger: push a tag `vX.Y.Z`.

```bash
git tag v0.2.0 -m "Aglaïa 0.2.0"
git push origin v0.2.0
```

The macOS, Windows and Linux builds do not wait for each other: each one runs
the test suite on its own system, then publishes its file. The release page
starts as a **pre-release**, so the website's `releases/latest` links keep the
previous version. When every file is there, make it the public one:

```bash
gh release edit v0.2.0 --prerelease=false --latest
```

To build some files again for the same tag, choose the platforms (`macos` by
default, `windows`, `linux`, `windows-linux` or `all`):

```bash
gh workflow run release.yml -f tag=v0.2.0 -f platforms=macos
```

GitHub cancels a macOS job that gets no runner in about 15 minutes. The DMG can
then be built on a Mac with the steps below and added to the release page. Cancel
the GitHub macOS job first: only one DMG may be published.

The `macos-26` runner (Apple Silicon) then:

1. derives the version from the tag (`v0.2.0` → `0.2.0`),
2. `uv sync` with every extra but `cuda`, for macOS 15 as the oldest system
   (`--python-platform` + `MACOSX_DEPLOYMENT_TARGET`: MLX ships one wheel per
   macOS version, and the runner's own would not load on an older Mac),
3. runs `pytest` (red tests → no release),
4. imports the Developer ID cert into a temporary keychain,
5. builds the `.app` with PyInstaller (signed inline — `AGLAIA_VERSION` +
   `AGLAIA_SIGN_IDENTITY` env),
6. `scripts/sign_and_notarize.sh` (hardened-runtime re-sign → notarytool
   → staple),
7. `scripts/build_dmg.sh` (themed, lzfse-compressed DMG, itself signed,
   notarized and stapled),
8. `shasum -a 256` → `SHA256SUMS.txt`,
9. publishes a GitHub Release with the DMG + checksum and auto-generated
    notes.

Version is single-sourced from the tag: `Aglaia.spec` reads
`AGLAIA_VERSION` (fallback `0.0.0-dev`), bakes it into the Info.plist, and
`build_dmg.sh` reads it back out for the DMG filename.

## Required GitHub secrets

Settings → Secrets and variables → Actions:

| Secret | What | How to get it |
|---|---|---|
| `APPLE_CERT_P12_BASE64` | Developer ID Application cert **+ private key** | Keychain Access → export the identity as `.p12`, then `base64 -i cert.p12 \| pbcopy` |
| `APPLE_CERT_PASSWORD` | password set during the `.p12` export | you choose it at export time |
| `APPLE_SIGN_IDENTITY` | cert common name | `Developer ID Application: Your Name (TEAMID)` — see `security find-identity -p codesigning -v` |
| `APPLE_ID` | Apple ID email | your developer account |
| `APPLE_TEAM_ID` | 10-char team id | appleid / developer portal |
| `APPLE_APP_SPECIFIC_PASSWORD` | app-specific password for notarytool | appleid.apple.com → Sign-In & Security → App-Specific Passwords |

These mirror the local `.env` (`AGLAIA_SIGN_IDENTITY`,
`AGLAIA_NOTARY_PROFILE`) described in `.env.example`. The cert/private key
never leave GitHub's encrypted secret store; the workflow drops them into
an ephemeral keychain that dies with the runner.

## Missing libraries: `--check-bundle`

PyInstaller follows plain imports. A library loaded inside a function under a
`try`, or by name, can be left out: the app starts, and one feature is silently
off. `Aglaia --check-bundle` (`aglaia/bundle_check.py`) imports them all from
inside the packaged app and exits 1 if one fails; each build job runs it.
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

The same tag triggers two `ubuntu-22.04` jobs (glibc 2.35 for portability),
each PyInstaller-building the onedir and wrapping it with
`packaging/build_appimage.sh` (`appimagetool`, `APPIMAGE_EXTRACT_AND_RUN=1`
so no FUSE mount is needed on the runner):

| Job | Extras | Asset | Dewarp |
|---|---|---|---|
| `build-linux` | `gui voice dev package cloud surya` | `Aglaia-x86_64.AppImage` | CPU |

**There is no CUDA build target** (removed 2026-09). It existed to batch the
JAX page-dewarp on a GPU, back when the alternative was Powell. `backend:
auto` now resolves to the **LM solver** (#59), which fits the same sheet on
CPU in ~0.25 s/page — about 100× faster than the path the GPU was racing — so
the CUDA AppImage carried a slim CUDA payload for no gain. Its job had also
been failing since 2026-07 (`xgrammar` publishes no wheel for the runner), so
every release from rc3 on published without it regardless.

The `cuda` extra and `Aglaia.spec`'s slim-CUDA block are kept for a **local**
build: `uv sync --extra cuda`, then `uv run pyinstaller Aglaia.spec`. The spec
ships only the CUDA libs the dewarp actually loads (cuBLAS, nvrtc, nvjitlink,
ptxas, cupti, cudart) and drops ~2.6 GB of dead weight (cuDNN, NCCL, nvshmem,
cuFFT, cuSPARSE, cuSOLVER). JAX version-probes every CUDA lib at init and
silently drops to CPU when one is missing, so `PageDewarper` sets
`JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1`; the bundled libs are the exact pinned
wheels JAX was built against, so the skipped check would always have passed.

## Local build (no CI)

```bash
uv sync --extra macos --extra gui --extra dev --extra package --extra jbig2
AGLAIA_VERSION=0.2.0 uv run pyinstaller Aglaia.spec --clean --noconfirm
./scripts/sign_and_notarize.sh     # needs .env (copy from .env.example)
./scripts/build_dmg.sh
```

Unsigned local builds work too (omit `.env`): the `.app` runs but
Gatekeeper flags it on first launch.

## Website + docs (`site/`)

Astro landing page + [Starlight](https://starlight.astro.build) docs in
one project, deployed to **Cloudflare Pages**
(`.github/workflows/site.yml`). The docs are generated from this very
`docs/` directory by `site/scripts/sync-docs.mjs`, so prose lives in one
place and never drifts. See `site/README.md`.

## Possible future additions

- **Sparkle auto-update** — ship an `appcast.xml` regenerated per release
  so the app self-updates.
- **Homebrew cask** — `brew install --cask aglaia`, bumped by CI on
  release.
- **Intel / universal2 builds** — second runner / target if non-Apple-
  Silicon demand appears (loses the MLX dewarp fast path).
