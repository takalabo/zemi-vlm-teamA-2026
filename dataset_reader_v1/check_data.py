"""Local smoke check. Does not start training."""
from pathlib import Path
import sys
from team_data import TeamData

if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    with TeamData(source) as ds:
        for task in ("t2t", "i2t", "t2i", "i2i"):
            item = ds.example(task)
            print(task, [a.shape for a in item["imgs"]], ascii(item["text"][:100]))
        print("Fixed evaluation:", {k: len(v) for k, v in ds.evaluation.items()})
        print("OK: dataset_v1")
