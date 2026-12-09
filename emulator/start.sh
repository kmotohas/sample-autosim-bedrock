#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p .emulator
case "$(uname -m)" in
    arm64|aarch64) arch=arm64 ;;
    x86_64) arch=amd64 ;;
    *) exit 1 ;;
esac
docker build --build-arg TARGETARCH="$arch" -t autosim-official-emulator .
exec docker run --rm --memory=2g --user "$(id -u):$(id -g)" -p 127.0.0.1:9297:9297 -v "$PWD/.emulator:/home/emulator/.aws/emulator" autosim-official-emulator -p 9297
