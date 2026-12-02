import argparse

from .config import load_config


def main():
    ap = argparse.ArgumentParser(prog="solarstorm", description=__doc__)
    ap.add_argument("command", choices=["download", "prepare", "train-mappers", "storm", "run-all", "smoke", "vae", "vae-smoke"])
    ap.add_argument("-c", "--config", default=None, help="YAML config (default: configs/default.yaml, or configs/vae.yaml for the vae command)")
    a = ap.parse_args()
    if a.command in ("vae", "vae-smoke"):          # self-contained VAE + GRU pipeline (OMNI hourly data, no CDF files needed)
        from .vae_pipeline import load_vae_config, run_vae
        run_vae(load_vae_config("configs/vae_smoke.yaml" if a.command == "vae-smoke" else (a.config or "configs/vae.yaml")))
        return
    cfg = load_config("configs/smoke.yaml" if a.command == "smoke" else (a.config or "configs/default.yaml"))

    if a.command == "download":
        from .download import download_all
        download_all(cfg)
    elif a.command == "prepare":
        from .data import prepare
        prepare(cfg)
    elif a.command == "train-mappers":
        from .mappers import train_mappers
        train_mappers(cfg)
    elif a.command == "storm":
        from .storm import run_storm
        run_storm(cfg)
    elif a.command == "run-all":
        from .data import prepare
        from .download import download_all
        from .mappers import train_mappers
        from .storm import run_storm
        download_all(cfg); prepare(cfg); train_mappers(cfg); run_storm(cfg)
    elif a.command == "smoke":
        from .mappers import train_mappers
        from .storm import run_storm
        from .synthetic import write_synthetic
        write_synthetic(cfg); train_mappers(cfg); run_storm(cfg)
        print("Smoke test finished OK (synthetic data - metrics are not meaningful).")


if __name__ == "__main__":
    main()
