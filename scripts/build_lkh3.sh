#!/bin/bash
# LKH-3 (Helsgaun) into LKH-3/LKH
set -euo pipefail
LKH3_VERSION=${LKH3_VERSION:-3.0.10}
TGZ="LKH-${LKH3_VERSION}.tgz"
URL="http://webhotel4.ruc.dk/~keld/research/LKH-3/${TGZ}"
ARCHIVE="http://web.archive.org/web/2025id_/http://akira.ruc.dk/~keld/research/LKH-3/${TGZ}"
DEST=$(pwd)/LKH-3
mkdir -p "$DEST"
if [ ! -f "$DEST/$TGZ" ]; then
    echo "downloading $URL (timeout 30 s)"
    if ! curl -fsSL --connect-timeout 30 -o "$DEST/$TGZ" "$URL" \
            && ! { echo "trying $ARCHIVE"; curl -fsSL --connect-timeout 30 -o "$DEST/$TGZ" "$ARCHIVE"; }; then
        rm -f "$DEST/$TGZ"
        cat >&2 <<EOF
ERROR: cannot download $URL from this machine.
Download $TGZ elsewhere and copy it into $DEST/, then run this script again:
    curl -o $TGZ $URL    # or: curl -L -o $TGZ $ARCHIVE
EOF
        exit 1
    fi
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar xzf "$DEST/$TGZ" -C "$tmp"
make -C "$tmp/LKH-${LKH3_VERSION}" CC="${CC:-gcc}" > "$tmp/make.log" 2>&1 \
    || { tail -30 "$tmp/make.log" >&2; exit 1; }
cp "$tmp/LKH-${LKH3_VERSION}/LKH" "$DEST/LKH"
{ echo "LKH-${LKH3_VERSION} built $(date)"; "${CC:-gcc}" --version | head -1
  echo "tgz md5 $( (md5sum "$DEST/$TGZ" 2>/dev/null || md5 -r "$DEST/$TGZ") | cut -d' ' -f1)"
  (md5sum "$DEST/LKH" 2>/dev/null || md5 -r "$DEST/LKH"); } > "$DEST/BUILD_INFO"
cat "$DEST/BUILD_INFO"
