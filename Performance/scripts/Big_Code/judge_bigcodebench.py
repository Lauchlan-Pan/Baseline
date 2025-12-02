#!/usr/bin/env python

import sys
from bigcodebench.evaluate import evaluate

if len(sys.argv) < 2:
    print("Usage: python judge_bigcodebench.py <predictions_file>")
    sys.exit(1)

predictions_file = sys.argv[1]

print('Starting BigCodeBench evaluation...', flush=True)

result = evaluate(
    split='instruct', 
    subset='full',
    samples=predictions_file,
    execution='local',
    pass_k='1,5,10',
    parallel=4,
)

print(result, flush=True)