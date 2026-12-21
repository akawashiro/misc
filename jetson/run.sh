#! /bin/bash

set -eux -o pipefail

g++ -std=c++17 -O2 -Wall -Wextra jitter.cc -o jitter
./jitter
