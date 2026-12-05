"""5단계-2: ControlNet(depth)으로 사실적 이미지 생성 (gen env).

synth_render.py가 만든 깊이 조건마다 Stable Diffusion 1.5 + ControlNet depth로 512x512 사진을 만든다.
프롬프트는 종·털색·배경·조명을 무작위로 조합한다 (배경 다양성 = 실사 일반화 목적).

사용: python synth_generate.py --root ~/datasets/synth_catdog [--steps 20] [--limit 0]
"""
import argparse
import json
import random
from pathlib import Path

import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
from PIL import Image
from tqdm import tqdm

COATS = {
    "cat": ["orange tabby", "grey tabby", "black", "white", "calico", "tuxedo black and white", "siamese",
            "brown tabby", "british shorthair grey", "cream"],
    "dog": ["golden retriever", "black labrador", "border collie", "german shepherd", "beagle", "shiba inu",
            "white poodle", "husky", "corgi", "black curly-haired poodle mix", "dachshund", "jack russell terrier"],
}
SCENES = ["on green grass in a park", "on a city sidewalk", "on a sandy beach", "on a wooden floor in a living room",
          "on a dirt forest path", "in snow", "on a concrete pier by the sea", "in a backyard garden",
          "on an asphalt street", "on a tiled kitchen floor", "on fallen autumn leaves", "in a studio with plain backdrop"]
LIGHT = ["natural daylight", "golden hour sunlight", "overcast soft light", "indoor warm light", "bright sunny day"]
NEG = ("cartoon, drawing, illustration, 3d render, cgi, painting, blurry, deformed, extra legs, extra head, "
       "multiple animals, text, watermark, lowres, bad anatomy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/synth_catdog"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--scale", type=float, default=1.0, help="controlnet_conditioning_scale")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    data = json.load(open(root / "render.json"))
    items = data["data"][: args.limit or None]
    cn = ControlNetModel.from_pretrained("lllyasviel/control_v11f1p_sd15_depth", torch_dtype=torch.float16,
                                         variant="fp16")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn, torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    rnd = random.Random(args.seed)
    todo = [e for e in items if not (root / e["img_path"]).exists()]
    for s in tqdm(range(0, len(todo), args.bs)):
        chunk = todo[s:s + args.bs]
        prompts, conds = [], []
        for e in chunk:
            sp = e["species"]
            p = (f"a photo of a {rnd.choice(COATS[sp])} {sp} {rnd.choice(SCENES)}, {rnd.choice(LIGHT)}, "
                 f"full body, realistic, highly detailed fur, sharp focus, dslr")
            e["prompt"] = p
            prompts.append(p)
            conds.append(Image.open(root / e["cond_path"]).convert("RGB"))
        g = [torch.Generator("cuda").manual_seed(args.seed * 100000 + s + i) for i in range(len(chunk))]
        imgs = pipe(prompts, image=conds, negative_prompt=[NEG] * len(chunk), num_inference_steps=args.steps,
                    controlnet_conditioning_scale=args.scale, generator=g).images
        for e, im in zip(chunk, imgs):
            (root / e["img_path"]).parent.mkdir(parents=True, exist_ok=True)
            im.save(root / e["img_path"])
    (root / "render.json").write_text(json.dumps(data))  # 프롬프트 기록
    print("generated", len(todo))


if __name__ == "__main__":
    main()
