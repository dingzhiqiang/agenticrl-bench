"""One isolated interpreter per point. Only import the submitted transport."""

import asyncio
import inspect
import json
import sys
from pathlib import Path


def main():
    sys.path[:0] = [
        str(Path(__file__).resolve().parent),
        str(Path(sys.argv[1]).resolve()),
    ]
    import vision
    import consumer
    import live
    import producer
    import torch

    torch.set_num_threads(1)
    module, name = sys.argv[2].split(".")
    if module == "pressure":
        import pressure

        print(json.dumps(dict(case=name, metrics=pressure.exercise(name))))
        return
    if module == "vision":
        result = vision.exercise(name)
        print(json.dumps({"case": name, "metrics": result}))
        return
    case = getattr(
        {"producer": producer, "consumer": consumer, "live": live}[module], name
    )
    result = asyncio.run(case()) if inspect.iscoroutinefunction(case) else case()
    print(json.dumps({"case": name, "metrics": result}))


if __name__ == "__main__":
    main()
