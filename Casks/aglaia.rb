# Homebrew Cask — installs the signed, notarized Aglaïa.app from the
# GitHub release DMG (Apple Silicon). This is the recommended install for
# the GUI: a real .app (full Dock icon + name, Launchpad, Finder), no
# 2 GB source build. The CLI lives in the `aglaia-cli` formula / pip.
#
# CAVEATS
# - Change `version` and `sha256` only once the DMG is on the release page: it is
#   built on a Mac, after the other files. `scripts/release_macos.sh` prints both
#   (also in SHA256SUMS.txt of the release). See docs/distribution.md.
cask "aglaia" do
  version "1.0.1"
  sha256 "ab48277f39ae43226583e179e4cd38314950eab024734e22f6a4a2a9328d3004"

  url "https://github.com/yb85/aglaia/releases/download/v#{version}/Aglaia-#{version}.dmg",
      verified: "github.com/yb85/aglaia/"
  name "Aglaïa"
  desc "Webcam book scanner — capture, dewarp, binarize, OCR to PDF/Markdown"
  homepage "https://aglaia.bibli.cc/"

  # Apple Silicon only (MLX dewarp), and macOS 15 or later (what PySide6 is built for).
  depends_on arch: :arm64
  depends_on macos: :sequoia

  app "Aglaia.app"

  zap trash: [
    "~/Library/Application Support/Aglaia",
    "~/Library/Caches/Aglaia",
    "~/Library/Logs/Aglaia",
    "~/Library/Preferences/cc.bibli.aglaia.plist",
    "~/Library/Saved Application State/cc.bibli.aglaia.savedState",
  ]
end
