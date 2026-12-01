#!/bin/bash
set -e; cd "$(dirname "$0")"; gcc -O2 coopmat_probe.c -o coopmat_probe -lvulkan; echo built
