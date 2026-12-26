"""Persistent local YOLO worker for measured batch-one online inference."""
from contextlib import redirect_stdout
import json
import sys
from time import perf_counter

import torch

from data_processing.yolo_world_detector import load_detector


def main():
    with redirect_stdout(sys.stderr):
        detector=load_detector()
    print(json.dumps({"ready":True}),flush=True)
    for line in sys.stdin:
        item=json.loads(line)
        with redirect_stdout(sys.stderr):
            torch.cuda.synchronize()
            start=perf_counter()
            torch.cuda.reset_peak_memory_stats()
            result=detector.detect(item["image"],item["prompts"])
            torch.cuda.synchronize()
        print(json.dumps(dict(detection=result,seconds=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20),allow_nan=False),flush=True)


if __name__=="__main__":
    main()
