#!/usr/bin/env bash
# Approved resource downloads for the remote project. No rendering is performed.
set -euo pipefail

cd /home/h/hongshan/cp4281/as3
mkdir -p tools/downloads assets/source

cd tools/downloads
wget -c https://download.blender.org/release/Blender5.0/blender-5.0.1-linux-x64.tar.xz
wget -O blender-5.0.1.sha256 https://download.blender.org/release/Blender5.0/blender-5.0.1.sha256
sha256sum --ignore-missing -c blender-5.0.1.sha256

cd /home/h/hongshan/cp4281/as3
tar -xJf tools/downloads/blender-5.0.1-linux-x64.tar.xz -C tools
wget -c -O assets/source/dragon_recon.tar.gz https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz
tar -xzf assets/source/dragon_recon.tar.gz -C assets

tools/blender-5.0.1-linux-x64/blender --version
ls -lh assets/dragon_recon/dragon_vrip.ply
