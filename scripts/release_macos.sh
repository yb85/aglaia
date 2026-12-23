#!/usr/bin/env bash
# Build the macOS file of a release, on a Mac (Apple Silicon). This is the one
# way the DMG is made: a version tag does not start a macOS build at GitHub.
# The steps are those of the `build` job of release.yml, which stays there to
# be started by hand if no Mac is available. See docs/distribution.md.
#
# Usage, from a clean checkout of the tag:
#   scripts/release_macos.sh v1.2.3             build, then ask before the upload
#   scripts/release_macos.sh --upload v1.2.3    upload the files already in dist/
#   scripts/release_macos.sh --check v1.2.3     are all files on the release page?
#
# Options:
#   --replace   replace the macOS files already on the release page
#   --dry-run   print the commands, run only the read-only checks (any system)
#
# Needs: git, uv, gh (logged in), cargo, the Xcode command line tools, and what
# sign_and_notarize.sh needs: the certificate, the notarytool profile, and
# AGLAIA_SIGN_IDENTITY (environment or .env).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE=build REPLACE=0 DRY=0 TAG=""
for arg in "$@"; do
    case "$arg" in
        --upload)  MODE=upload ;;
        --check)   MODE=check ;;
        --replace) REPLACE=1 ;;
        --dry-run) DRY=1 ;;
        -h|--help) awk 'NR>1 && !/^#/ {exit} NR>1 {sub(/^# ?/, ""); print}' "$0"; exit 0 ;;
        v[0-9]*)   TAG="$arg" ;;
        *) echo "✗ unknown argument: $arg (see --help)" >&2; exit 2 ;;
    esac
done
[[ -n "$TAG" ]] || { echo "✗ which tag? e.g. $0 v1.2.3" >&2; exit 2; }

VERSION="${TAG#v}"
APP="dist/Aglaia.app"
DMG="dist/Aglaia-${VERSION}.dmg"
# The website links to this name, which does not change between versions.
DMG_STABLE="dist/Aglaia-macos-arm64.dmg"
SUMS="dist/SHA256SUMS.txt"
MACOS_FILES=("Aglaia-${VERSION}.dmg" Aglaia-macos-arm64.dmg SHA256SUMS.txt)
OTHER_FILES=(Aglaia-windows-x64-setup.exe Aglaia-windows-x64.zip SHA256SUMS-windows.txt
             Aglaia-x86_64.AppImage SHA256SUMS-linux.txt)

die()  { echo "✗ $*" >&2; exit 1; }
# A check that fails: stops the script, or is only reported in a dry run.
stop() { if (( DRY )); then echo "! would stop here: $*"; else die "$*"; fi; }
step() { echo; echo "── $* ──"; }
run()  { echo "+ $*"; (( DRY )) || "$@"; }

# Names of the files on the release page. Nothing if there is no page yet; any
# other failure (network, login) must not look like an empty page.
release_assets() {
    local out
    if out="$(gh release view "$TAG" --json assets --jq '.assets[].name' 2>&1)"; then
        echo "$out"
    elif [[ "$out" != *"release not found"* ]]; then
        echo "$out" >&2
        return 1
    fi
}

refuse_existing() {
    local assets f
    assets="$(release_assets)" || die "cannot read the release page of $TAG"
    (( REPLACE )) && return 0
    for f in "${MACOS_FILES[@]}"; do
        if grep -qxF "$f" <<<"$assets"; then
            stop "$f is already on the release page of $TAG (--replace to replace it)"
        fi
    done
}

# The release may become the public one only when every file is there.
check_release() {
    step "Files on the release page of $TAG"
    local assets f missing=0
    assets="$(release_assets)" || die "cannot read the release page of $TAG"
    for f in "${MACOS_FILES[@]}" "${OTHER_FILES[@]}"; do
        if grep -qxF "$f" <<<"$assets"; then
            echo "  ok       $f"
        else
            echo "  MISSING  $f"; missing=1
        fi
    done
    if (( missing )); then
        echo "✗ $TAG is not complete: do not make it the public release" >&2
        return 1
    fi
    echo "✓ complete. To make it the public release, if it is not yet:"
    echo "    gh release edit $TAG --prerelease=false --latest"
}

# Every binary must run on the oldest macOS the app supports.
check_oldest_macos() {
    local list f v
    list="$(mktemp)"
    find "$APP" -type f \( -perm -u+x -o -name '*.so' -o -name '*.dylib' \) -print0 |
        while IFS= read -r -d '' f; do
            v="$(otool -l "$f" 2>/dev/null | awk '$1=="minos" && !v {v=$2} END {print v}')" || true
            [[ -z "$v" ]] || echo "$v ${f#dist/}"
        done > "$list"
    [[ -s "$list" ]] || die "found no binary to check in $APP"
    cut -d' ' -f1 "$list" | sort -V | uniq -c
    if awk -v max="$MACOSX_DEPLOYMENT_TARGET" '$1+0 > max+0 {print; f=1} END {exit !f}' "$list"; then
        die "these binaries need a macOS newer than $MACOSX_DEPLOYMENT_TARGET"
    fi
    rm -f "$list"
}

upload() {
    step "Upload"
    refuse_existing
    if (( ! DRY )); then
        for f in "${MACOS_FILES[@]}"; do
            [[ -f "dist/$f" ]] || die "dist/$f not found: build it first"
        done
        (cd dist && shasum -a 256 -c SHA256SUMS.txt) || die "$DMG is not the file that was built"
        cmp "$DMG" "$DMG_STABLE" || die "the two DMG differ"
        xcrun stapler validate "$DMG"
        ls -lh "$DMG"
        cat "$SUMS"
        [[ -t 0 ]] || die "nothing uploaded: no terminal to confirm. Then: $0 --upload $TAG"
        local answer
        read -r -p "Type $TAG to upload these files to GitHub: " answer
        [[ "$answer" == "$TAG" ]] || die "nothing uploaded. Later: $0 --upload $TAG"
    fi
    if ! gh release view "$TAG" >/dev/null 2>&1; then
        run gh release create "$TAG" --verify-tag --prerelease --generate-notes \
            --title "Aglaïa $VERSION"
    fi
    local clobber=()
    (( REPLACE )) && clobber=(--clobber)
    # (the odd expansion: bash 3.2 of macOS calls an empty array unset)
    run gh release upload "$TAG" ${clobber[@]+"${clobber[@]}"} "$DMG" "$DMG_STABLE" "$SUMS"
    (( DRY )) && return 0
    echo
    echo "Homebrew: in Casks/aglaia.rb on main, set"
    echo "    version \"$VERSION\""
    echo "    sha256 \"$(cut -d' ' -f1 "$SUMS")\""
    check_release
}

case "$MODE" in
    check)  check_release; exit ;;
    upload) upload; exit ;;
esac

step "Checks before the build"
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
    stop "the app is built on a Mac with Apple Silicon, this is $(uname -sm)"
fi
for tool in git uv gh cargo shasum xcrun codesign otool hdiutil osascript; do
    command -v "$tool" >/dev/null || stop "$tool not found"
done
[[ -z "$(git status --porcelain)" ]] ||
    stop "the checkout is not clean (git status): the app must hold only what is in the tag"
HEAD_SHA="$(git rev-parse HEAD)"
[[ "$(git rev-parse -q --verify "refs/tags/$TAG^{commit}" || true)" == "$HEAD_SHA" ]] ||
    stop "this checkout is not on $TAG (git checkout $TAG)"
[[ "$(gh api "repos/{owner}/{repo}/commits/$TAG" --jq .sha 2>/dev/null || true)" == "$HEAD_SHA" ]] ||
    stop "$TAG at GitHub is not this commit"
[[ -n "${AGLAIA_SIGN_IDENTITY:-}" || -f .env ]] ||
    stop "no AGLAIA_SIGN_IDENTITY and no .env: the app could not be signed"
refuse_existing

# The same settings as the `build` job. MLX ships one wheel per macOS version:
# without the first one this Mac's own is taken, and the app needs its macOS.
export MACOSX_DEPLOYMENT_TARGET=15.0      # = LSMinimumSystemVersion in Aglaia.spec
export UV_PYTHON_PREFERENCE=only-managed  # Homebrew's Python needs this Mac's macOS
export UV_NO_SYNC=1                       # `uv run` must not swap those wheels back
# Its own environment: the developer's .venv keeps its wheels and its extras.
export UV_PROJECT_ENVIRONMENT="$ROOT/build/release-venv"
# The tests and the app get an empty data folder, never the one of this Mac's user.
export AGLAIA_APP_DATA_DIR="$ROOT/build/release-appdata"

step "Dependencies, for macOS $MACOSX_DEPLOYMENT_TARGET"
run rm -rf "$UV_PROJECT_ENVIRONMENT" "$AGLAIA_APP_DATA_DIR" "$APP" "$DMG" "$DMG_STABLE" "$SUMS"
run mkdir -p "$AGLAIA_APP_DATA_DIR"
run uv sync --python-platform aarch64-apple-darwin \
    --extra gui --extra server --extra voice --extra macos --extra dev --extra package \
    --extra jbig2 --extra cloud --extra keyring-bitwarden --extra keyring-1password

step "Tests"
run uv run pytest -q

step "App"
# An EMPTY identity, not an unset one: Aglaia.spec would read it from .env, and
# PyInstaller would sign each library in a burst that Apple's server refuses.
run env AGLAIA_VERSION="$VERSION" AGLAIA_SIGN_IDENTITY= \
    uv run pyinstaller Aglaia.spec --clean --noconfirm

step "No library is missing from the app"
run "$APP/Contents/MacOS/Aglaia" --check-bundle

step "Oldest macOS of the binaries"
run check_oldest_macos

step "Signature and notarization of the app"
run ./scripts/sign_and_notarize.sh

step "DMG, its signature and its notarization"
run ./scripts/build_dmg.sh
# build_dmg.sh leaves the DMG unsigned, without an error, if it has no identity.
run xcrun stapler validate "$DMG"

step "Checksum"
run cp "$DMG" "$DMG_STABLE"
echo "+ shasum -a 256 $(basename "$DMG") > $SUMS"
(( DRY )) || (cd dist && shasum -a 256 "$(basename "$DMG")" | tee SHA256SUMS.txt)

upload
