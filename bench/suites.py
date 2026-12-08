# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Benchmark suites for bench/run.py (PLAN.md M3). A server suite is a list of jobs queued in order in one fresh
ComfyUI server per side and round; the model files are evicted from the page cache first, so the first job is a
cold start, and a repeated job uses another seed (warm). A job is (name, seed, prompt builder, noise floor).
Settings follow the official ComfyUI templates and the November 2026 benchmark, so the numbers compare with it.
`prepare` jobs run once, before the rounds, with side A: they encode conditionings that every timed job loads,
so the 12B / 32B text encoders stay out of the video suites.
"""
ANIMA = ("unet", "anima-turbo-v1.1-Q4_K_M.gguf")
ANIMA_TE = ("text_encoders", "miaomiaoHarem_anima15_txt.safetensors")
ANIMA_LORA = ("loras", "anima-turbo-lora-v0.2.safetensors")
QWEN21 = ("diffusion_models", "qwen-image-2.1-Q4_K_M.gguf")
QWEN21_TE = ("text_encoders", "Qwen3-VL-8B-Instruct-GGUF/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf")
VIGGLE = ("loras", "Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r256.safetensors")
LTX = ("diffusion_models", "LTX-2.5-Distilled-Q4_K_M.gguf")
LTX_TE = ("text_encoders", "gemma4-12b-with-proj-ltx-2.5-Q5_K_M.gguf")
LTX_AVAE = ("vae", "ltx-2.5-audio-vae-bf16.safetensors")
MINIMAX = ("diffusion_models", "minimax_h3_fl2va_pruned-Q4_K.gguf")
MINIMAX_TE = ("text_encoders", "qwen3vl_32b_obres/Qwen3-VL-32B-Instruct-MiniMax-H3-L0-49-UD-Q2_K_XL.gguf")
MINIMAX_VAE = ("vae", "minimax_h3_video_vae_fp16.safetensors")
QWEN35_9B = ("text_encoders", "qwen35_test/Qwen3.5-9B-Q4_K_M.gguf")
GEMMA4_E2B = ("text_encoders", "gemma4_test/gemma-4-E2B-it-Q4_K_M.gguf")
QWEN25VL = ("text_encoders", "Qwen2.5-VL-7B-Instruct-abliterated/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf")

QWEN_PROMPT = ("Underground techno event poster: black background, a two-line headline in heavy white grotesque capitals, "
               "a scattered pile of overlapping black-and-white halftone portrait photos, thin white grid lines, small "
               "fluorescent orange accent shapes, two-colour risograph print texture, square 1:1 poster format")
FOX = ("A red fox walks through a snowy pine forest at sunrise, golden light between the trees, snowflakes drifting in the air, "
       "cinematic tracking shot. Snow crunches under its paws, a soft wind moves through the pines.")
LTX_NEG = "pc game, console game, video game, cartoon, childish, ugly"
LTX_STAGE1_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"  # video_ltx2_5_t2v, stage 1


def job(name, seed, build, floor=0.01, timeout=3600):
    return {"id": f"{name}#{seed}", "name": name, "seed": seed, "build": build, "floor": floor, "timeout": timeout}


def _save(samples, job_id):
    return {"class_type": "SaveLatent", "inputs": {"samples": samples, "filename_prefix": job_id}}


def anima(size, cfg=1.0, lora=False, steps=8):
    def build(job_id, seed):
        import e2e
        return e2e.anima(job_id, size=size, cfg=cfg, steps=steps, seed=seed, lora=ANIMA_LORA[1] if lora else None)
    return build


def anima_variant(size, advanced=None, compile_model=False, steps=8, cfg=1.0, lora=False):
    """Anima through Unet Loader (GGUF/Advanced) with the given options, or under TorchCompileModel."""
    def build(job_id, seed):
        import e2e
        unet = e2e.advanced_unet(**advanced) if advanced else None
        return e2e.anima(job_id, unet=unet, size=size, steps=steps, seed=seed, cfg=cfg, compile_model=compile_model,
                         lora=ANIMA_LORA[1] if lora else None)
    return build


def anima_options(size, lora=False, cfg=1.0, steps=8, **backend):
    """Anima through GGUF Backend Options (M11): precise_dequant, lora_mode, lora_vram_reserve."""
    def build(job_id, seed):
        import e2e
        return e2e.anima(job_id, size=size, cfg=cfg, steps=steps, seed=seed, lora=ANIMA_LORA[1] if lora else None,
                         backend=backend)
    return build


def qwen21(size=1024, steps=8, lora=False, advanced=None, cfg=1.0):
    """image_qwen_image_2_1 template's graph (GGUF UNet, CLIPLoader (GGUF) Qwen3-VL-8B, TextEncodeQwenImage21), cfg 1,
    euler/simple; with the viggle turbo LoRA r256. Speed only: the steps are fixed for both variants. advanced: Unet
    Loader (GGUF/Advanced) options instead of the basic loader; cfg > 1 batches the two conds when VRAM allows."""
    def build(job_id, seed):
        import e2e
        unet = ({"class_type": "UnetLoaderGGUFAdvanced", "inputs": dict(e2e.ADVANCED, unet_name=QWEN21[1], **advanced)} if advanced
                else {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": QWEN21[1]}})
        wf = {"unet": unet,
              "clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": QWEN21_TE[1], "type": "qwen_image", "device": "default"}},
              "enc": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["clip", 0], "prompt": QWEN_PROMPT, "negative_prompt": "",
                                                                        "resolution": 1024}},
              "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": size, "height": size, "batch_size": 1}}}
        model = ["unet", 0]
        if lora:
            wf["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": VIGGLE[1], "strength_model": 1.0}}
            model = ["lora", 0]
        wf["sampler"] = {"class_type": "KSampler", "inputs": {"model": model, "positive": ["enc", 0], "negative": ["enc", 1],
                         "latent_image": ["latent", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                         "scheduler": "simple", "denoise": 1.0}}
        wf["save"] = _save(["sampler", 0], job_id)
        return wf
    return build


def te_encode(te, clip_type, device="default"):
    """CLIPLoader (GGUF) + CLIPTextEncode; the seed changes the prompt, so a repeat re-encodes with the loaded model."""
    def build(job_id, seed):
        return {"clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": te[1], "type": clip_type, "device": device}},
                "enc": {"class_type": "CLIPTextEncode", "inputs": {"text": f"{FOX} Take {seed}.", "clip": ["clip", 0]}},
                "save": {"class_type": "BenchSaveConditioning", "inputs": {"conditioning": ["enc", 0], "filename": job_id}}}
    return build


def ltx_encode(job_id, seed):
    """video_ltx2_5_t2v's text encoder half: Gemma 4 12B through CLIPLoader (GGUF), saved for the timed jobs."""
    return {"clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": LTX_TE[1], "type": "ltxv", "device": "default"}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": FOX, "clip": ["clip", 0]}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": LTX_NEG, "clip": ["clip", 0]}},
            "save_pos": {"class_type": "BenchSaveCond", "inputs": {"conditioning": ["pos", 0], "name": "ltx_fox_pos"}},
            "save_neg": {"class_type": "BenchSaveCond", "inputs": {"conditioning": ["neg", 0], "name": "ltx_fox_neg"}}}


def _unet(model, advanced):
    """Unet Loader (GGUF), or Unet Loader (GGUF/Advanced) with these options (every other one at its default)."""
    if advanced is None:
        return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": model[1]}}
    import e2e
    return {"class_type": "UnetLoaderGGUFAdvanced", "inputs": dict(e2e.ADVANCED, unet_name=model[1], **advanced)}


def ltx_stage1(width=640, height=352, frames=97, advanced=None):
    """Stage 1 of video_ltx2_5_t2v (8 distilled sigmas, euler_ancestral, LTXVDualCFGGuider 1/1, audio + video latent)
    from the saved conditioning; the latent is saved, not decoded. advanced: Unet Loader (GGUF/Advanced) options."""
    def build(job_id, seed):
        return {"unet": _unet(LTX, advanced),
                "cpos": {"class_type": "BenchLoadCond", "inputs": {"name": "ltx_fox_pos"}},
                "cneg": {"class_type": "BenchLoadCond", "inputs": {"name": "ltx_fox_neg"}},
                "cond": {"class_type": "LTXVConditioning", "inputs": {"positive": ["cpos", 0], "negative": ["cneg", 0], "frame_rate": 24}},
                "avae": {"class_type": "VAELoader", "inputs": {"vae_name": LTX_AVAE[1]}},
                "vlat": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": width, "height": height, "length": frames, "batch_size": 1}},
                "alat": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": frames, "frame_rate": 24, "batch_size": 1,
                                                                          "audio_vae": ["avae", 0]}},
                "av": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["vlat", 0], "audio_latent": ["alat", 0]}},
                "guider": {"class_type": "LTXVDualCFGGuider", "inputs": {"model": ["unet", 0], "positive": ["cond", 0], "negative": ["cond", 1],
                                                                         "video_cfg": 1.0, "audio_cfg": 1.0}},
                "ksel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
                "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
                "sigmas": {"class_type": "ManualSigmas", "inputs": {"sigmas": LTX_STAGE1_SIGMAS}},
                "sampler": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["ksel", 0],
                                                                             "sigmas": ["sigmas", 0], "latent_image": ["av", 0]}},
                "save": {"class_type": "BenchSaveLatentAny", "inputs": {"samples": ["sampler", 0], "name": job_id}}}
    return build


def minimax_encode(job_id, seed):
    """video_minimax_h3_t2v's text encoder half (Qwen3-VL-32B through CLIPLoader (GGUF), MiniMaxH3ImageToVideo), saved."""
    return {"clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": MINIMAX_TE[1], "type": "minimax", "device": "default"}},
            "vae": {"class_type": "VAELoader", "inputs": {"vae_name": MINIMAX_VAE[1]}},
            "i2v": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": FOX, "width": 608,
                                                                    "height": 352, "length": 22}},
            "save": {"class_type": "BenchSaveCond", "inputs": {"conditioning": ["i2v", 0], "name": "mm_fox"}}}


def minimax_sample(width=608, height=352, frames=22, steps=8, advanced=None):
    """video_minimax_h3_t2v's sampling half without the turbo LoRA: BasicGuider, BasicScheduler simple, res_multistep.
    advanced: Unet Loader (GGUF/Advanced) options."""
    def build(job_id, seed):
        return {"unet": _unet(MINIMAX, advanced),
                "cond": {"class_type": "BenchLoadCond", "inputs": {"name": "mm_fox"}},
                "lat": {"class_type": "BenchMiniMaxEmptyLatent", "inputs": {"width": width, "height": height, "length": frames}},
                "guider": {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": ["cond", 0]}},
                "sched": {"class_type": "BasicScheduler", "inputs": {"model": ["unet", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
                "ksel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
                "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
                "sampler": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["ksel", 0],
                                                                             "sigmas": ["sched", 0], "latent_image": ["lat", 0]}},
                "save": {"class_type": "BenchSaveLatentAny", "inputs": {"samples": ["sampler", 0], "name": job_id}}}
    return build


DYNAMIC = {"dynamic_vram": "on"}

SUITES = {
    # CPU timings drift more between rounds (M3 A/A: 6 of 78 CPU cases past 2%, none past 5%)
    "micro": {"kind": "process", "devices": ("cuda", "cpu"), "rounds": 5, "floor": {"cuda": 0.02, "cpu": 0.05}},
    # the same cases on CUDA only (when only the GPU kernels changed, e.g. M9's compiled tier)
    "micro-cuda": {"kind": "process", "runs": "micro", "devices": ("cuda",), "rounds": 3, "floor": {"cuda": 0.02, "cpu": 0.05}},
    "layer": {"kind": "process", "devices": ("cuda",), "rounds": 5, "floor": 0.02},
    # M11: GGUF Backend Options at the layer shapes, this checkout only (--sides .): time and error per option
    "layer-options": {"kind": "process", "devices": ("cuda",), "rounds": 3, "floor": 0.02},
    # GGUF file -> state dict (M4): the CLIP loader on every local text-encoder family (llama.cpp layouts with their
    # tokenizer arrays, the ComfyUI-layout Gemma 4 12B, mmproj files), the UNet loader on two diffusion models;
    # cold (evicted from the page cache) then warm, one process per side and round
    "load": {"kind": "process", "devices": ("cpu",), "rounds": 3, "floor": 0.05, "files": [
        ("clip", LTX_TE), ("clip", QWEN21_TE), ("clip", MINIMAX_TE), ("clip", QWEN35_9B), ("clip", GEMMA4_E2B),
        ("clip", QWEN25VL), ("unet", LTX), ("unet", ANIMA)]},
    # a model kept memory-mapped, partly on the GPU, unloaded and loaded again (M5: restore on unload)
    "unload": {"kind": "process", "devices": ("cuda",), "rounds": 3, "floor": 0.05, "files": [QWEN21]},
    # Anima Q4_K_M, 8 steps: 512² and 1024², the turbo LoRA (patched at load, applied on every forward), cfg 4 (batched)
    "e2e-quick": {"kind": "server", "rounds": 3, "minutes": 2, "models": [ANIMA, ANIMA_TE, ANIMA_LORA], "jobs": [
        job("anima_512", 1, anima(512), 0.02),  # cold: text encoder and model load
        job("anima_512", 2, anima(512), 0.02),
        job("anima_1024", 1, anima(1024)),
        job("anima_1024_lora", 1, anima(1024, lora=True)),
        job("anima_1024_lora", 2, anima(1024, lora=True)),
        job("anima_512_lora", 1, anima(512, lora=True), 0.02),
        job("anima_1024_cfg4", 1, anima(1024, cfg=4.0)),
        job("anima_1024_cfg4", 2, anima(1024, cfg=4.0))]},
    # M11: GGUF Backend Options on Anima, this checkout only (--sides .): the turbo LoRA exact and as a side path,
    # precise dequantization, the LoRA VRAM reserve; same seed per pair, the images compared by bench/quality.py
    "options": {"kind": "server", "rounds": 2, "minutes": 6, "models": [ANIMA, ANIMA_TE, ANIMA_LORA], "jobs": [
        job("anima_512_lora", 1, anima(512, lora=True), 0.02),  # cold: text encoder and model load
        job("anima_512_lora", 2, anima(512, lora=True), 0.02),
        job("anima_512_lora_bypass", 2, anima_options(512, lora=True, lora_mode="bypass"), 0.02),
        job("anima_512", 2, anima(512), 0.02),
        job("anima_512_precise", 2, anima_options(512, precise_dequant=True), 0.02),
        job("anima_1024_lora", 2, anima(1024, lora=True)),
        job("anima_1024_lora_bypass", 2, anima_options(1024, lora=True, lora_mode="bypass")),
        job("anima_1024_lora_reserve", 2, anima_options(1024, lora=True, lora_vram_reserve=True)),
        job("anima_1024", 2, anima(1024)),
        job("anima_1024_precise", 2, anima_options(1024, precise_dequant=True))],
        "quality": [("anima_512_lora#2", "anima_512_lora_bypass#2"), ("anima_1024_lora#2", "anima_1024_lora_bypass#2"),
                    ("anima_1024_lora#2", "anima_1024_lora_reserve#2"), ("anima_512#2", "anima_512_precise#2"),
                    ("anima_1024#2", "anima_1024_precise#2"), ("anima_512#2", "anima_512_lora#2")],
        "vae": ("vae", "qwen_image_vae(1).safetensors")},
    # M11: the same pairs next to a float32 reference (Unet Loader (GGUF/Advanced), model_dtype float32): how far exact
    # and bypass, regular and precise dequantization each land from float32 math; one round, quality only
    "options-ref": {"kind": "server", "rounds": 1, "minutes": 6, "models": [ANIMA, ANIMA_TE, ANIMA_LORA], "jobs": [
        job("anima_512_lora", 2, anima(512, lora=True), 0.02),
        job("anima_512_lora_bypass", 2, anima_options(512, lora=True, lora_mode="bypass"), 0.02),
        job("anima_512_lora_fp32", 2, anima_variant(512, {"model_dtype": "float32"}, lora=True), 0.02),
        job("anima_512", 2, anima(512), 0.02),
        job("anima_512_precise", 2, anima_options(512, precise_dequant=True), 0.02),
        job("anima_512_fp32", 2, anima_variant(512, {"model_dtype": "float32"}), 0.02),
        job("anima_1024_lora", 2, anima(1024, lora=True)),
        job("anima_1024_lora_bypass", 2, anima_options(1024, lora=True, lora_mode="bypass")),
        job("anima_1024_lora_fp32", 2, anima_variant(1024, {"model_dtype": "float32"}, lora=True)),
        job("anima_1024", 2, anima(1024)),
        job("anima_1024_precise", 2, anima_options(1024, precise_dequant=True)),
        job("anima_1024_fp32", 2, anima_variant(1024, {"model_dtype": "float32"}))],
        "quality": [("anima_512_lora_fp32#2", "anima_512_lora#2"), ("anima_512_lora_fp32#2", "anima_512_lora_bypass#2"),
                    ("anima_512_fp32#2", "anima_512#2"), ("anima_512_fp32#2", "anima_512_precise#2"),
                    ("anima_1024_lora_fp32#2", "anima_1024_lora#2"), ("anima_1024_lora_fp32#2", "anima_1024_lora_bypass#2"),
                    ("anima_1024_fp32#2", "anima_1024#2"), ("anima_1024_fp32#2", "anima_1024_precise#2"),
                    ("anima_512_lora#2", "anima_512_lora_bypass#2"), ("anima_1024_lora#2", "anima_1024_lora_bypass#2")],
        "vae": ("vae", "qwen_image_vae(1).safetensors")},
    # M11: precise_dequant with the turbo LoRA (patched in float32, rounded once) next to exact and the float32 reference
    "options-ref-precise": {"kind": "server", "rounds": 1, "minutes": 5, "models": [ANIMA, ANIMA_TE, ANIMA_LORA], "jobs": [
        job("anima_512_lora", 2, anima(512, lora=True), 0.02),
        job("anima_512_lora_precise", 2, anima_options(512, lora=True, precise_dequant=True), 0.02),
        job("anima_512_lora_fp32", 2, anima_variant(512, {"model_dtype": "float32"}, lora=True), 0.02),
        job("anima_1024_lora", 2, anima(1024, lora=True)),
        job("anima_1024_lora_precise", 2, anima_options(1024, lora=True, precise_dequant=True)),
        job("anima_1024_lora_fp32", 2, anima_variant(1024, {"model_dtype": "float32"}, lora=True))],
        "quality": [("anima_512_lora_fp32#2", "anima_512_lora#2"), ("anima_512_lora_fp32#2", "anima_512_lora_precise#2"),
                    ("anima_1024_lora_fp32#2", "anima_1024_lora#2"), ("anima_1024_lora_fp32#2", "anima_1024_lora_precise#2"),
                    ("anima_512_lora#2", "anima_512_lora_precise#2"), ("anima_1024_lora#2", "anima_1024_lora_precise#2")],
        "vae": ("vae", "qwen_image_vae(1).safetensors")},
    # S1: where a step's GPU time goes (steps 3-5 profiled; one side, one round). dequant_dtype leaks between loaders in
    # 0.1.3 (E1), so its jobs come last
    "s1": {"kind": "server", "rounds": 1, "minutes": 5, "profile": True, "models": [ANIMA, ANIMA_TE, ANIMA_LORA], "jobs": [
        job("s1_512_eager", 1, anima(512)), job("s1_1024_eager", 1, anima(1024)),
        job("s1_512_lora", 1, anima(512, lora=True)), job("s1_1024_lora", 1, anima(1024, lora=True)),
        job("s1_512_compile", 1, anima_variant(512, compile_model=True)), job("s1_1024_compile", 1, anima_variant(1024, compile_model=True)),
        job("s1_512_dqbf16", 1, anima_variant(512, {"dequant_dtype": "bfloat16"})),
        job("s1_1024_dqbf16", 1, anima_variant(1024, {"dequant_dtype": "bfloat16"}))]},
    # S3: the dynamic VRAM path (dynamic_vram=on) against the classic one, bit for bit, cfg 1 and cfg 4 (batching), with and
    # without a LoRA; run it in the quiet state and under a cgroup limit (--state ram4). One side, one round.
    "s3": {"kind": "server", "rounds": 1, "minutes": 4, "models": [ANIMA, ANIMA_TE, ANIMA_LORA],
           "pairs": [("s3_512_cfg1_classic#1", "s3_512_cfg1_dynamic#1"), ("s3_1024_cfg4_classic#1", "s3_1024_cfg4_dynamic#1"),
                     ("s3_1024_lora_classic#1", "s3_1024_lora_dynamic#1")],
           "jobs": [job("s3_512_cfg1_classic", 1, anima_variant(512, {"dynamic_vram": "off"})),
                    job("s3_512_cfg1_dynamic", 1, anima_variant(512, {"dynamic_vram": "on"})),
                    job("s3_1024_cfg4_classic", 1, anima_variant(1024, {"dynamic_vram": "off"}, cfg=4.0)),
                    job("s3_1024_cfg4_dynamic", 1, anima_variant(1024, {"dynamic_vram": "on"}, cfg=4.0)),
                    job("s3_1024_lora_classic", 1, anima_variant(1024, {"dynamic_vram": "off"}, lora=True)),
                    job("s3_1024_lora_dynamic", 1, anima_variant(1024, {"dynamic_vram": "on"}, lora=True))]},
    # S3 under VRAM pressure: cond batching compares memory_required * 1.5 with free VRAM, which the dynamic path
    # counts differently (evictable weights). Anima cfg 4 at 1536² and 2048² (fully loaded), Qwen-Image 2.1 partially
    # loaded at cfg 1 and cfg 2.5; 4 steps.
    "s3-vram": {"kind": "server", "rounds": 1, "minutes": 10, "models": [ANIMA, ANIMA_TE, QWEN21, QWEN21_TE],
                "pairs": [(f"s3v_{c}_classic#1", f"s3v_{c}_dynamic#1") for c in ("anima1536_cfg4", "anima2048_cfg4", "qwen1024_cfg1", "qwen1024_cfg25")],
                "jobs": [job(f"s3v_{c}_{name}", 1, build(mode))
                         for c, build in (("anima1536_cfg4", lambda m: anima_variant(1536, {"dynamic_vram": m}, cfg=4.0, steps=4)),
                                          ("anima2048_cfg4", lambda m: anima_variant(2048, {"dynamic_vram": m}, cfg=4.0, steps=4)),
                                          ("qwen1024_cfg1", lambda m: qwen21(1024, 4, advanced={"dynamic_vram": m})),
                                          ("qwen1024_cfg25", lambda m: qwen21(1024, 4, advanced={"dynamic_vram": m}, cfg=2.5)))
                         for name, mode in (("classic", "off"), ("dynamic", "on"))]},
    # Qwen-Image 2.1 Q4_K_M (4.2 GB, partial load on 4 GB) at 1024², 8 steps, with and without the viggle LoRA r256
    "e2e-qwen": {"kind": "server", "rounds": 3, "minutes": 6, "models": [QWEN21, QWEN21_TE, VIGGLE], "jobs": [
        job("qwen21_1024", 1, qwen21()), job("qwen21_1024", 2, qwen21()),
        job("qwen21_1024_viggle", 1, qwen21(lora=True)), job("qwen21_1024_viggle", 2, qwen21(lora=True))]},
    # text encoders from GGUF: load + encode (first job of each), encode only (second)
    "te": {"kind": "server", "rounds": 3, "minutes": 12, "models": [LTX_TE, QWEN21_TE, MINIMAX_TE, QWEN35_9B], "jobs": [
        job("te_gemma4_12b", 1, te_encode(LTX_TE, "ltxv")), job("te_gemma4_12b", 2, te_encode(LTX_TE, "ltxv")),
        job("te_qwen3vl_8b", 1, te_encode(QWEN21_TE, "qwen_image")), job("te_qwen3vl_8b", 2, te_encode(QWEN21_TE, "qwen_image")),
        job("te_qwen3vl_32b", 1, te_encode(MINIMAX_TE, "minimax")), job("te_qwen3vl_32b", 2, te_encode(MINIMAX_TE, "minimax")),
        job("te_qwen35_9b", 1, te_encode(QWEN35_9B, "moss_image")), job("te_qwen35_9b", 2, te_encode(QWEN35_9B, "moss_image"))]},
    # Gemma 4 12B on the GPU runs out of VRAM in 0.1.3 (a 735 MiB dequantization with 1.3 GB usable, "te" above); on
    # 4 GB it is used on the CPU (the loader's device option), as the LTX template's encode in "ltx" (--novram)
    "te-cpu": {"kind": "server", "rounds": 2, "minutes": 10, "models": [LTX_TE], "jobs": [
        job("te_gemma4_12b_cpu", 1, te_encode(LTX_TE, "ltxv", "cpu")), job("te_gemma4_12b_cpu", 2, te_encode(LTX_TE, "ltxv", "cpu"))]},
    # where the CPU encode's time goes (whole prompts profiled; one side, one round)
    "s1-te": {"kind": "server", "rounds": 1, "minutes": 6, "profile": True, "profile_steps": "prompt", "models": [LTX_TE], "jobs": [
        job("s1_gemma4_12b_cpu", 1, te_encode(LTX_TE, "ltxv", "cpu")), job("s1_gemma4_12b_cpu", 2, te_encode(LTX_TE, "ltxv", "cpu"))]},
    # a user switching between two models in one session: time of every switch, anonymous RAM after each job
    "switch": {"kind": "server", "rounds": 3, "minutes": 6, "models": [ANIMA, ANIMA_TE, QWEN21, QWEN21_TE], "jobs": [
        job(f"switch_{m}", i, anima(512) if m == "anima" else qwen21(512), 0.02)
        for i in (1, 2, 3, 4) for m in ("anima", "qwen21")]},
    # models larger than RAM (S2): LTX-2.5 15.7 GB and MiniMax H3 11.4 GB, short template runs from saved conditionings
    "ltx": {"kind": "server", "rounds": 3, "minutes": 8, "models": [LTX, LTX_AVAE],
            "prepare": {"flags": ["--novram"], "jobs": [job("ltx_encode", 0, ltx_encode, timeout=7200)], "outputs": ["ltx_fox_pos", "ltx_fox_neg"]},
            "jobs": [job("ltx_640x352x97", 42, ltx_stage1(), timeout=7200), job("ltx_640x352x97", 43, ltx_stage1(), timeout=7200)]},
    "minimax": {"kind": "server", "rounds": 3, "minutes": 8, "models": [MINIMAX],
                "prepare": {"flags": [], "jobs": [job("minimax_encode", 0, minimax_encode, timeout=7200)], "outputs": ["mm_fox"]},
                "jobs": [job("minimax_608x352x22", 42, minimax_sample(), timeout=7200),
                         job("minimax_608x352x22", 43, minimax_sample(), timeout=7200)]},
    # M7: the same runs on the dynamic VRAM path (Unet Loader (GGUF/Advanced), dynamic_vram on), where comfy-aimdo
    # moves the weights: since M7 read from the GGUF file (file slices), in 0.1.3 copied from its memory map
    "ltx-dyn": {"kind": "server", "rounds": 3, "minutes": 8, "models": [LTX, LTX_AVAE],
                "prepare": {"flags": ["--novram"], "jobs": [job("ltx_encode", 0, ltx_encode, timeout=7200)], "outputs": ["ltx_fox_pos", "ltx_fox_neg"]},
                "jobs": [job("ltx_dyn_640x352x97", 42, ltx_stage1(advanced=DYNAMIC), timeout=7200),
                         job("ltx_dyn_640x352x97", 43, ltx_stage1(advanced=DYNAMIC), timeout=7200)]},
    "minimax-dyn": {"kind": "server", "rounds": 3, "minutes": 8, "models": [MINIMAX],
                    "prepare": {"flags": [], "jobs": [job("minimax_encode", 0, minimax_encode, timeout=7200)], "outputs": ["mm_fox"]},
                    "jobs": [job("minimax_dyn_608x352x22", 42, minimax_sample(advanced=DYNAMIC), timeout=7200),
                             job("minimax_dyn_608x352x22", 43, minimax_sample(advanced=DYNAMIC), timeout=7200)]},
}
