#!/bin/sh
set -eu

if [ "$#" -lt 1 ]; then
    echo "usage: sh scripts/run-container.sh PHOTO_PATH [hockey-pic arguments...]" >&2
    exit 2
fi

photo_path=$1
shift

case "$photo_path" in
    /*) ;;
    *) photo_path="$(pwd)/$photo_path" ;;
esac

if [ ! -e "$photo_path" ]; then
    echo "error: photo path does not exist: $photo_path" >&2
    exit 1
fi
if [ ! -f config.toml ] || [ ! -f roster.csv ]; then
    echo "error: copy config.example.toml to config.toml and roster.example.csv to roster.csv" >&2
    exit 1
fi

mkdir -p data

exec container run --rm \
    --memory 8G \
    --cpus 8 \
    --env OMLX_BASE_URL=http://host.container.internal:8000/v1 \
    --volume "$(pwd)/config.toml:/app/config.toml:ro" \
    --volume "$(pwd)/roster.csv:/app/roster.csv:ro" \
    --volume "$(pwd)/data:/app/data" \
    --volume "$photo_path:/photos:ro" \
    hockey-pic:local analyze /photos --config /app/config.toml "$@"
