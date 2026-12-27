#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-2.1.0}"
ARCH="${2:-amd64}"
PKG_NAME="frametag-suite"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${REPO_ROOT}/dist/FrameTag-Suite"
OUT_DEB="${REPO_ROOT}/dist/${PKG_NAME}_${VERSION}_${ARCH}.deb"
STAGE_DIR="$(mktemp -d)"

trap 'rm -rf "${STAGE_DIR}"' EXIT

if [[ ! -d "${DIST_DIR}" ]]; then
    echo "Error: Expected PyInstaller onedir bundle at ${DIST_DIR}" >&2
    exit 1
fi

echo "Staging Debian package ${PKG_NAME}_${VERSION}_${ARCH}.deb..."

mkdir -p "${STAGE_DIR}/DEBIAN"
mkdir -p "${STAGE_DIR}/opt/${PKG_NAME}"
mkdir -p "${STAGE_DIR}/usr/bin"
mkdir -p "${STAGE_DIR}/usr/share/applications"
mkdir -p "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps"

cp -a "${DIST_DIR}/." "${STAGE_DIR}/opt/${PKG_NAME}/"
chmod 755 "${STAGE_DIR}/opt/${PKG_NAME}/FrameTag-Suite"

cat > "${STAGE_DIR}/usr/bin/${PKG_NAME}" <<'EOF'
#!/usr/bin/env bash
exec /opt/frametag-suite/FrameTag-Suite "$@"
EOF
chmod 755 "${STAGE_DIR}/usr/bin/${PKG_NAME}"

cp "${REPO_ROOT}/packaging/frametag-suite.desktop" "${STAGE_DIR}/usr/share/applications/${PKG_NAME}.desktop"
cp "${REPO_ROOT}/assets/icon.png" "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps/${PKG_NAME}.png"

INSTALLED_KB="$(du -sk "${STAGE_DIR}/opt" | awk '{print $1}')"

cat > "${STAGE_DIR}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: graphics
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: ARTESHMAN <https://github.com/ARTESHMAN/FrameTag-Suite>
Homepage: https://github.com/ARTESHMAN/FrameTag-Suite
Depends: libc6, libstdc++6, libgl1, libegl1, libglib2.0-0t64 | libglib2.0-0, libdbus-1-3, libfontconfig1, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0, libxcb-shape0, libxcb-xfixes0, libxcb-xinerama0, zlib1g
Description: Video annotation, multi-object tracking, and CV dataset suite
 FrameTag Suite is a high-performance PySide6 desktop workstation for
 video annotation, multi-object tracking (ByteTrack & CSRT), keyframe
 interpolation, dataset QA auditing, and multi-format export/import
 (YOLO, COCO, MOT, Pascal VOC, CSV, Privacy & Overlay MP4).
EOF

cat > "${STAGE_DIR}/DEBIAN/postinst" <<'EOF'
#!/usr/bin/env bash
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
EOF
chmod 755 "${STAGE_DIR}/DEBIAN/postinst"

dpkg-deb --root-owner-group --build "${STAGE_DIR}" "${OUT_DEB}"
echo "Built Debian package: ${OUT_DEB}"
ls -lh "${OUT_DEB}"
