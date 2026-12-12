"""Use installed package, real pinned models and explicit runtime/evidence configuration."""

import json

from localrag.demo import run_demo

if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
