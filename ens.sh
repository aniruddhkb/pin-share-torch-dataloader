#!/bin/bash
nsys profile -s none --cpuctxsw none --cuda-event-trace=false --trace cuda,nvtx --cuda-graph-trace=node --pytorch=autograd-nvtx --capture-range=cudaProfilerApi --capture-range-end=stop-shutdown -w true --force-overwrite true -x true -o $2 python $1
