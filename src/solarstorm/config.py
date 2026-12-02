from pathlib import Path
import yaml


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in ("raw_dir", "processed_dir"):
        cfg["data"][k] = Path(cfg["data"][k])
    cfg["output_dir"] = Path(cfg["output_dir"])
    return cfg
