#!/usr/bin/env bash
set -euo pipefail

# Builds an Arch Linux .pkg.tar.zst package from a prebuilt PyInstaller onedir bundle
# (includes opencv-contrib-python with CSRT tracking & exact PySide6 compatibility).

VERSION="${1:-2.1.0}"
PKGREL="${2:-1}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAR_PATH="${REPO_ROOT}/dist/FrameTag-Suite-linux-x86_64.tar.gz"
BUILD_TMP="$(mktemp -d)"

trap 'rm -rf "${BUILD_TMP}"' EXIT

if [[ ! -f "${TAR_PATH}" ]]; then
    echo "Error: Expected Linux archive at ${TAR_PATH}" >&2
    exit 1
fi

cp "${TAR_PATH}" "${BUILD_TMP}/"
cp "${REPO_ROOT}/packaging/frametag-suite.desktop" "${BUILD_TMP}/"
cp "${REPO_ROOT}/assets/icon.png" "${BUILD_TMP}/"

cat > "${BUILD_TMP}/PKGBUILD" <<EOF
pkgname=frametag-suite
pkgver=${VERSION}
pkgrel=${PKGREL}
pkgdesc="High-performance desktop suite for video annotation, multi-object tracking (ByteTrack/CSRT), and CV dataset curation"
arch=('x86_64')
url="https://github.com/ARTESHMAN/FrameTag-Suite"
license=('MIT')
depends=('glibc' 'gcc-libs' 'glib2' 'libglvnd' 'dbus' 'fontconfig' 'libxkbcommon-x11' 'xcb-util-cursor' 'xcb-util-icccm' 'xcb-util-image' 'xcb-util-keysyms' 'xcb-util-renderutil' 'xcb-util-wm' 'zlib')
options=('!strip' '!debug')
source=('FrameTag-Suite-linux-x86_64.tar.gz' 'frametag-suite.desktop' 'icon.png')
sha256sums=('SKIP' 'SKIP' 'SKIP')

package() {
  install -dm755 "\${pkgdir}/opt/\${pkgname}"
  cp -a "\${srcdir}/FrameTag-Suite/." "\${pkgdir}/opt/\${pkgname}/"
  chmod 755 "\${pkgdir}/opt/\${pkgname}/FrameTag-Suite"

  install -dm755 "\${pkgdir}/usr/bin"
  cat > "\${pkgdir}/usr/bin/\${pkgname}" <<'WRAPPER'
#!/usr/bin/env bash
exec /opt/frametag-suite/FrameTag-Suite "\$@"
WRAPPER
  chmod 755 "\${pkgdir}/usr/bin/\${pkgname}"

  install -Dm644 "\${srcdir}/frametag-suite.desktop" "\${pkgdir}/usr/share/applications/\${pkgname}.desktop"
  install -Dm644 "\${srcdir}/icon.png" "\${pkgdir}/usr/share/icons/hicolor/512x512/apps/\${pkgname}.png"
}
EOF

# Create unprivileged builder user if running as root inside Docker
if [[ "$(id -u)" -eq 0 ]]; then
    useradd -m -s /bin/bash builder || true
    chown -R builder:builder "${BUILD_TMP}"
    su - builder -c "cd '${BUILD_TMP}' && makepkg --nodeps --noconfirm"
else
    (cd "${BUILD_TMP}" && makepkg --nodeps --noconfirm)
fi

mkdir -p "${REPO_ROOT}/dist"
cp "${BUILD_TMP}"/*.pkg.tar.zst "${REPO_ROOT}/dist/"
ls -lh "${REPO_ROOT}/dist/"*.pkg.tar.zst
