"""Optional local OpenCLIP embeddings for P08–P10. No downloads or cloud calls."""

from pathlib import Path

MODEL = "openai/ViT-B-16"
ZH = {
    "大巴": "bus",
    "公交车": "bus",
    "巴士": "bus",
    "客车": "bus",
    "汽车": "car",
    "轿车": "car",
    "小车": "car",
    "标牌": "sign",
    "指示牌": "sign",
    "手推车": "cart",
    "长椅": "bench",
    "垃圾桶": "trash can",
    "井盖": "manhole cover",
    "排水格栅": "drain grate",
    "消防柜": "fire hose cabinet",
    "灭火器": "fire extinguisher",
    "树": "tree",
    "路灯": "streetlight",
    "反光立柱": "reflective bollard",
    "路锥": "traffic cone",
    "玻璃门": "glass door",
    "门": "door",
    "配电箱": "electrical cabinet",
    "自行车": "bicycle",
    "摩托车": "motorcycle",
    "粉色": "pink",
    "灭火器箱": "fire extinguisher cabinet",
    "停车场": "parking lot",
    "入口": "entrance",
    "红": "red",
    "蓝": "blue",
    "白": "white",
    "黑": "black",
    "黄": "yellow",
    "灰": "gray",
}


def prompt(text):
    import re

    if not re.search(r"[\u4e00-\u9fff]", text):
        return text
    tokens = re.findall("|".join(sorted(ZH, key=len, reverse=True)) + "|[a-zA-Z]+", text)
    if not tokens:
        raise ValueError("无匹配的中文视觉词，请使用英文描述或 search_text")
    return "a photo of " + " ".join(ZH.get(token, token) for token in tokens)


class Clip:
    def __init__(self, device="cpu"):
        import open_clip
        import torch
        from open_clip.openai import load_openai_model

        self.device = device
        self.torch = torch
        self.model = load_openai_model(str(Path.home() / ".cache/clip/ViT-B-16.pt"), device=device).eval()
        self.transform = open_clip.image_transform(224, is_train=False)
        self.tokenize = open_clip.get_tokenizer("ViT-B-16")

    def image(self, path, box=None):
        from PIL import Image

        with Image.open(path) as im:
            if box is not None:
                if len(box) != 4 or not (
                    0 <= box[0] < box[2] <= im.width and 0 <= box[1] < box[3] <= im.height
                ):
                    raise ValueError("裁剪框超出图像")
                im = im.crop(box)
            return self.transform(im.convert("RGB"))

    def encode(self, images=None, text=None):
        with self.torch.inference_mode():
            if text is not None:
                out = self.model.encode_text(self.tokenize([prompt(text)]).to(self.device))
            else:
                out = self.model.encode_image(self.torch.stack(images).to(self.model.visual.conv1.weight))
            return self.torch.nn.functional.normalize(out.float(), dim=-1).cpu().numpy()


def build_visual(db, project, device):
    import json

    clip = Clip(device)
    batch = []
    skipped = []

    def flush():
        if batch:
            features = clip.encode(images=[image for _, image in batch])
            db.executemany(
                "INSERT INTO visual VALUES(?,?,?)",
                ((ref, MODEL, vec.astype("<f2").tobytes()) for (ref, _), vec in zip(batch, features)),
            )
            batch.clear()

    for ref, kind, evidence, attributes in db.execute(
        "SELECT id,kind,evidence_refs,attributes FROM nodes WHERE kind IN ('Observation','View','Episode')"
    ):
        refs = json.loads(evidence)
        box = json.loads(attributes).get("bbox_2d")
        if not refs or (kind == "Observation" and not box):
            skipped.append(ref)
            continue
        try:
            image = clip.image(project / refs[-1], box)
        except (OSError, ValueError):
            skipped.append(ref)
            continue
        batch.append((ref, image))
        if len(batch) == 32:
            flush()
    flush()
    db.execute("INSERT INTO metadata VALUES(?,?)", ("skipped_visual", json.dumps(skipped)))
