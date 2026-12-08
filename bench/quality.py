# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Image quality of opt-in options (PLAN.md M11): the latents a server suite saved (bench/run.py, a suite with
"quality" pairs and a "vae"), decoded with the suite's VAE as VAEDecode does, compared pair by pair: PSNR of the
images (RGB in [0, 1]), the largest pixel difference (in 8-bit levels), and the relative L2 difference of the latents.
A pair whose latents are bit for bit equal says so. Every round of the run is compared on its own.

    python bench/quality.py --comfy ~/AI/ComfyUI bench/results/options-quiet-<time>.json

Writes the table into the results file ("quality") and prints it.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import e2e  # noqa: E402
from suites import SUITES  # noqa: E402


def _latent(inst, job):
    t = e2e.outputs(inst, job.replace("#", "_s"))
    lat = [v for k, v in t.items() if k.endswith("/latent_tensor")]
    return lat[0].float() if lat else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    with open(args.results) as f:
        res = json.load(f)
    suite = SUITES[res["suite"]]
    import worker
    comfy_path = os.path.abspath(os.path.expanduser(args.comfy))
    worker.setup_comfy(comfy_path, args.device)
    import torch
    import comfy.sd
    import comfy.utils
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.path.join(comfy_path, "models", *suite["vae"])))
    rows = []
    for run in res["runs"]:
        inst = os.path.join(res["run_dir"], f"r{run['round']}-{run['side']}")
        cache = {}

        def image(job, lat):
            if job not in cache:
                with torch.inference_mode():  # as ComfyUI runs VAEDecode
                    img = vae.decode(lat)
                cache[job] = img.reshape(-1, *img.shape[-3:]).float().cpu()
            return cache[job]
        for a, b in suite["quality"]:
            la, lb = _latent(inst, a), _latent(inst, b)
            row = {"round": run["round"], "side": run["side"], "a": a, "b": b}
            if la is None or lb is None:
                row["missing"] = True
            elif torch.equal(la, lb):
                row.update(identical=True, psnr_db=None, max_levels=0, latent_rel=0.0)
            else:
                ia, ib = image(a, la), image(b, lb)
                mse = torch.mean((ia - ib) ** 2).item()
                row.update(identical=False, psnr_db=round(10 * math.log10(1.0 / mse), 2) if mse > 0 else None,
                           max_levels=int(round((ia - ib).abs().max().item() * 255)),
                           latent_rel=round(((la - lb).norm() / la.norm()).item(), 5))
            rows.append(row)
            print(f"r{row['round']} {a:28} vs {b:30} " + ("missing" if row.get("missing") else "identical" if row["identical"]
                  else f"PSNR {row['psnr_db']:6.2f} dB, max {row['max_levels']:3d}/255, latents {row['latent_rel']:.4f}"), flush=True)
    res["quality"] = rows
    common.dump_json(args.results, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
