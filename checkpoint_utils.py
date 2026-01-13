import inspect

import torch


def load_checkpoint(path, *, map_location=None):
    kwargs = {}
    if map_location is not None:
        kwargs["map_location"] = map_location

    try:
        signature = inspect.signature(torch.load)
        if "weights_only" in signature.parameters:
            kwargs["weights_only"] = True
    except (TypeError, ValueError):
        pass

    return torch.load(path, **kwargs)

