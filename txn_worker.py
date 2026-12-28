"""Run a transaction processing benchmark."""
import sys
from exam_work import worker
if __name__ == "__main__":
    worker(sys.argv[1] if len(sys.argv)>1 else "chunk")
