# Homebrew Cask — installs the signed, notarized Aglaïa.app from the
# GitHub release DMG (Apple Silicon). This is the recommended install for
# the GUI: a real .app (full Dock icon + name, Launchpad, Finder), no
# 2 GB source build. The CLI lives in the `aglaia-cli` formula / pip.
#
# CAVEATS
# - Needs a published GitHub release: the `vX.Y.Z` tag's DMG asset
#   (`Aglaia-X.Y.Z.dmg`) and its real sha256. Until a release is cut this
#   cask can't install — replace the placeholder sha256 below per tag:
#     shasum -a 256 dist/Aglaia-1.0.1.dmg   (or read SHA256SUMS.txt in the release)
#   (The release CI already builds + uploads the DMG + SHA256SUMS.txt.)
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
