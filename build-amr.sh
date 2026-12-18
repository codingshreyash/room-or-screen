#!/bin/sh
# Build the decoder and encoder in this checkout.
set -eu
mkdir -p cache
cd cache
name=opencore-amr-0.1.6
sha=483eb4061088e2b34b358e47540b5d495a96cd468e361050fae615b1809dc4a1

check_archive() {
    echo "$sha  amr.tar.gz" | shasum -a 256 --check
}

if [ ! -s amr.tar.gz ] || ! check_archive; then
    for url in "https://downloads.sourceforge.net/project/opencore-amr/opencore-amr/$name.tar.gz" \
               "https://deb.debian.org/debian/pool/main/o/opencore-amr/opencore-amr_0.1.6.orig.tar.gz"; do
        if curl -fsSL --retry 2 --max-time 90 "$url" -o amr.tar.gz && check_archive; then
            break
        fi
    done
fi
check_archive
tar -xzf amr.tar.gz
cd "$name"
./configure --enable-shared --disable-static --prefix="$PWD/local"
make -C amrnb -j4
