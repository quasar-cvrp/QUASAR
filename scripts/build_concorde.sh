#!/bin/bash
# Concorde 03.12.19 
set -euo pipefail
DEST=$(pwd)/concorde
BUILD=$DEST/build
URL_CO=https://www.math.uwaterloo.ca/tsp/concorde/downloads/codes/src/co031219.tgz
URL_QS=https://www.math.uwaterloo.ca/~bico/qsopt/beta/codes
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)
        QS=linux64; CC=${CC:-gcc}; CFLAGS="-O3 -fcommon"; HOST="" ;;
    Darwin-*)
        QS=mac64; CC="clang -arch x86_64"; HOST="--host=x86_64-apple-darwin"
        CFLAGS="-O3 -fcommon -Wno-implicit-function-declaration -Wno-implicit-int -Wno-int-conversion" ;;
    *) echo "unsupported platform $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac
rm -rf "$BUILD" && mkdir -p "$BUILD/qsopt"
cd "$BUILD"
curl -fsSLo co031219.tgz "$URL_CO"
curl -fsSLo qsopt/qsopt.a "$URL_QS/$QS/qsopt.a"
curl -fsSLo qsopt/qsopt.h "$URL_QS/$QS/qsopt.h"
tar xzf co031219.tgz
cd concorde

sed -i.orig 's/h->h_addr,/h->h_addr_list[0],/' UTIL/safe_io.c

for f in config.sub config.guess; do
    curl -fsSLo "$f" "https://git.savannah.gnu.org/cgit/config.git/plain/$f" \
        || cp "$(ls /usr/share/automake*/$f /usr/share/misc/$f 2>/dev/null | head -1)" "$f"
    chmod +x "$f"
done
CC="$CC" CFLAGS="$CFLAGS" ./configure $HOST --with-qsopt="$BUILD/qsopt" > ../configure.log 2>&1 \
    || { tail -30 ../configure.log >&2; exit 1; }
grep -q "^Invalid configuration" ../configure.log && { grep "^Invalid" ../configure.log >&2; exit 1; }
make > ../make.log 2>&1 || { tail -30 ../make.log >&2; exit 1; }
[ -x TSP/concorde ] || { echo "TSP/concorde not built, see $BUILD/make.log" >&2; tail -30 ../make.log >&2; exit 1; }
cp TSP/concorde "$DEST/concorde"
{ echo "built $(date)"; $CC --version | head -1; echo "QSopt $QS"
  (md5sum "$DEST/concorde" 2>/dev/null || md5 -r "$DEST/concorde"); } > "$DEST/BUILD_INFO"
cat "$DEST/BUILD_INFO"
