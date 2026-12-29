#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -fno-math-errno -march=native -fPIC -shared -Wall pose.cc -o _pose.so.$$.tmp
mv _pose.so.$$.tmp _pose.so
