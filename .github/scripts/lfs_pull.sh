#!/usr/bin/env bash
# Usage: lfs_pull.sh <repository directory> [git lfs pull arguments...]
#
# Fetch Git LFS files from projects.blender.org, retrying with increasing delays: the server
# sometimes refuses or throttles requests from CI machines.

set -u
dir="$1"
shift

for delay in 60 120 240 480; do
  if git -C "$dir" lfs pull "$@"; then
    exit 0
  fi
  echo "::warning::git lfs pull in '$dir' failed, retrying in ${delay}s"
  sleep "$delay"
done

if git -C "$dir" lfs pull "$@"; then
  exit 0
fi

echo "::error::git lfs pull in '$dir' failed, HTTP responses of a traced attempt:"
GIT_TRACE=1 GIT_CURL_VERBOSE=1 git -C "$dir" lfs pull "$@" 2>&1 |
  grep -iE '< HTTP/|> (GET|POST) |www-authenticate|error' | head -n 40
exit 1
