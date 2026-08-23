#!/bin/sh
set -eu

container system start
container build \
    --progress plain \
    --memory 8G \
    --cpus 8 \
    --tag hockey-pic:local \
    --file Containerfile \
    .

container run --rm --entrypoint python hockey-pic:local --version
