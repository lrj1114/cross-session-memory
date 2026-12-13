"""Whole-object perception and conservative grouping for DAAAM observations."""

import base64
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np


_PATTERNS = {
    "human_fragment": r"\b(?:shirt|t-shirt|jacket|vest|trousers|pants|jeans|sleeve|hoodie|glove|shoes?|human (?:arm|leg|hand|face))\b|上衣|裤子|反光背心|袖子|人体局部",
    "vehicle_fragment": r"\b(?:(?:(?:car|vehicle|bus|truck) )?(?:headlights?|taillights?|wheel(?:s| arch)?|tires?|tyres?|hubcaps?|windshield|grille|bumper|fender)|(?:car|vehicle) (?:door|mirror)|(?:license|number) plate)\b|汽车零件|轮胎|车轮|车灯|车门踏板|车门|车身局部",
    "person": r"\b(?:person|pedestrian|human|rider|man|woman|child|worker|boy|girl|people|cyclist|men|women)\b|行人|人员|骑行者|男子|女子|人群",
    "fire_cabinet": r"\b(?:fire[- ](?:hydrant|hose|extinguisher) (?:cabinet|box)|fire[- ](?:cabinet|box))\b|消防柜|消防箱|消火栓箱",
    "fire_hydrant": r"\b(?:fire )?hydrant\b|消火栓|消防栓",
    "fire_extinguisher": r"\bfire[- ]extinguisher\b|灭火器",
    "emergency_sign": r"\b(?:emergency exit|fire safety sign|fire sign|exit sign)\b|安全出口|消防标识",
    "electrical_box": r"\b(?:electrical|junction|utility|control) (?:box|cabinet)\b|配电箱",
    "drain_grate": r"\b(?:grate|grating|manhole cover)\b|格栅|井盖",
    "bench": r"\b(?:bench(?:es)?|park bench)\b|长椅",
    "traffic_cone": r"\b(?:traffic|road|striped|orange) cones?\b|路锥|交通锥",
    "temporary_sign": r"\b(?:temporary|portable|a-frame) (?:traffic )?sign\b|临时标牌",
    "sign": r"\b(?:signs?|signboard|signpost|placard)\b|标牌|警示牌|指示牌|标志牌",
    "barrier": r"\b(?:barrier|barricade|bollard)\b|隔离设施|路障|隔离柱",
    "railing": r"\b(?:railing|handrail|guardrail|fence)\b|护栏|栏杆|围栏",
    "building": r"\b(?:building|facade|façade|wall|brickwork)\b|建筑|外立面|墙体",
    "pillar": r"\b(?:pillar|column)\b|立柱|柱子",
    "door": r"\b(?:door frame|glass door|doorway|door|gate)\b|门框|玻璃门|出入口",
    "lamp_post": r"\b(?:lamp post|light pole|street ?lamp|lamp pole|streetlight|lighting fixture)\b|灯杆|路灯",
    "tree": r"\b(?:tree|trunk)\b|树木|树干",
    "bicycle": r"\b(?:bicycle|e-bike|electric bicycle|motorcycle|scooter)\b|自行车|电动车|摩托车",
    "bus": r"\b(?:bus|coach|shuttle)\b|大巴|公交车",
    "car": r"\b(?:car|van|truck|sport utility vehicle|suv|vehicle|sedan|minivan)\b|车辆|轿车|货车|汽车",
    "cart": r"\b(?:trolley|handcart|cart|stroller|tricycle)\b|小推车|手推车|三轮车",
    "suitcase": r"\b(?:suitcase|luggage)\b|行李箱",
    "trash_can": r"\b(?:trash ?can|garbage ?bin|waste ?bin|dustbin|recycling ?bin)\b|垃圾桶|垃圾箱",
    "solar_fan": r"\b(?:solar[- ]?(?:powered )?fan|tripod[- ]?mounted .*?fan)\b|太阳能风扇",
    "shelf": r"\b(?:shelf|shelves|storage rack|metal rack|display rack)\b|货架|置物架",
    "furniture": r"\b(?:desk|office ?chair|swivel ?chair|table|reception ?counter)\b|办公桌|办公椅|桌子|前台",
    "background_noise": r"\b(?:ground marking|pavement marking|road marking|carpet|doormat|floor mat|shadow)\b|地面格线|地面标线|地毯|地面阴影",
}

_CLASSES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in _PATTERNS.items()}
_FRAGMENT_CLASSES = {"human_fragment", "vehicle_fragment", "background_noise"}
_NON_ENTITIES = _FRAGMENT_CLASSES | {"person"}
KEY_FACILITIES = frozenset({
    "fire_cabinet", "fire_hydrant", "fire_extinguisher", "emergency_sign", "electrical_box",
    "drain_grate", "bench", "traffic_cone", "temporary_sign", "sign", "barrier", "railing",
})
STRUCTURAL_CLASSES = frozenset({"building", "pillar"})
_MOVABLE = {
    "fire_extinguisher", "traffic_cone", "temporary_sign", "barrier", "bicycle", "bus", "car", "cart", "suitcase",
    "trash_can", "solar_fan", "shelf", "furniture",
}
_FIXED = {
    "fire_cabinet", "fire_hydrant", "emergency_sign", "electrical_box", "drain_grate", "bench",
    "railing", "building", "pillar", "door", "lamp_post", "tree",
}
VOCABULARY = (
    "person", "rider", "bench", "building facade", "pillar", "railing", "door", "lamp post", "tree",
    "fire cabinet", "fire hydrant box", "fire hose cabinet", "fire hydrant", "fire extinguisher",
    "emergency exit sign", "electrical junction box", "drain grate", "manhole cover", "traffic cone",
    "temporary traffic sign", "warning sign", "traffic barrier", "bollard",
    "car", "truck", "bus", "bicycle", "electric bicycle", "motorcycle", "handcart",
)
MAPPING_VOCABULARY = (
    "person", "rider", "bench", "pillar", "railing", "door", "lamp post",
    "fire cabinet", "fire hydrant box", "fire hose cabinet", "fire hydrant", "fire extinguisher",
    "emergency exit sign", "electrical junction box", "drain grate", "manhole cover", "traffic cone",
    "temporary traffic sign", "warning sign", "traffic barrier", "bollard", "trash can", "garbage bin",
    "desk", "office chair",
    "car", "truck", "bus", "bicycle", "electric bicycle", "motorcycle", "handcart",
)
_MENTION_ONLY = re.compile(
    r"(?:\bon\b|\bof\b|\bfor\b|\bwith\b|\bprinted\b|\bshowing\b|\bdepicting\b|\bdrawing\b|\bpicture\b|图中|印有|表示)",
    re.IGNORECASE,
)


def classify_caption(description):
    """Use the caption's object noun before contextual nouns as a legacy fallback."""
    caption = str(description).strip()
    first = re.split(r"\.(?:\s|$)|[。\n;；]", caption, maxsplit=1)[0]
    matches = [(m.start(), rank, name) for rank, (name, pattern) in enumerate(_CLASSES.items())
               if (m := pattern.search(first))]
    if not matches:
        return "unclassified"
    position, _, class_name = min(matches)
    if _MENTION_ONLY.search(first[:position]) and class_name in _NON_ENTITIES | {"fire_extinguisher"}:
        return "unclassified"
    return class_name


def normalize_label(label):
    canonical = str(label).strip().lower().replace(" ", "_")
    if canonical in {"cabinet", "柜子"}:
        return "cabinet"
    return canonical if canonical in _CLASSES else classify_caption(label)


def classify_mobility(class_name, description="", crop=None, reviewer=None):
    """Return a complete initial mobility record and preserve the method used."""
    reviewed = reviewer(crop, description, class_name) if reviewer and crop is not None else None
    if reviewed is not None:
        if not isinstance(reviewed, dict) or reviewed.get("mobility") not in {"movable", "immovable"}:
            raise ValueError("VLM review must provide movable or immovable mobility")
        if not isinstance(reviewed.get("reason"), str) or not reviewed["reason"].strip():
            raise ValueError("VLM review must provide its visual basis")
        raw_cls = reviewed.get("class_name")
        if raw_cls is None or not str(raw_cls).strip():
            assigned = class_name
        elif str(raw_cls).strip().lower() == "unclassified":
            assigned = "unclassified"
        else:
            assigned = normalize_label(raw_cls)
            if assigned == "unclassified":
                assigned = class_name
        vlm_name = str(reviewed.get("name_zh") or "").strip()
        if vlm_name and _CLASSES["vehicle_fragment"].search(vlm_name):
            assigned = "vehicle_fragment"
        elif vlm_name and _CLASSES["human_fragment"].search(vlm_name):
            assigned = "human_fragment"
        mobility, reason, method = reviewed["mobility"], reviewed["reason"], "vlm"
        if assigned in _FIXED and mobility == "movable":
            mobility = "immovable"
            reason = f"{reason}（已按固定设施常识校准为不可移动）"
    else:
        assigned = class_name
        if class_name in _FIXED:
            mobility, reason = "immovable", "Legacy caption or detector category suggests fixed installation"
        elif class_name in _MOVABLE:
            mobility, reason = "movable", "Legacy caption or detector category suggests a portable or mobile object"
        else:
            mobility, reason = "movable", "Attachment is unverified; provisional movable classification"
        method = "category_fallback"
    return {
        "class_name": assigned,
        "mobility_initial": mobility,
        "mobility": mobility,
        "mobility_changed": False,
        "mobility_reason": reason,
        "mobility_method": method,
        "key_facility": assigned in KEY_FACILITIES,
    }


class BilingualVLMReviewer:
    """Review naming and installation from a crop with a local multimodal server."""

    def __init__(self, endpoint, model, *, timeout=60, log_path=None, mode="targeted"):
        url = urlsplit(endpoint)
        if url.scheme not in {"http", "https"} or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("The VLM endpoint must be hosted locally")
        self.endpoint, self.model, self.timeout = endpoint, model, timeout
        self.log_path = Path(log_path) if log_path else None
        self.mode = mode

    def __call__(self, crop, description, class_name):
        from PIL import Image

        if self.mode == "targeted":
            # Only invoke 4-bit 7B VLM for targeted verification on cabinet/box/extinguisher,
            # bench, drain_grate, bicycle/cart, and unclassified/anomalous_sign candidates so it
            # never overwrites accurate GroundingDINO+SAM2+DAM-3B classes (cars, lamps, trash cans, etc.).
            box_like = class_name in {"electrical_box", "cabinet", "fire_cabinet", "fire_extinguisher"} or bool(
                re.search(r"\b(?:junction|electrical|metal(?:lic)?)\s+(?:box|cabinet)\b|箱|柜", str(description or ""), re.I)
            ) or (
                class_name == "sign"
                and bool(re.search(r"\b(?:2x2\s+grid|four\s+(?:smaller\s+)?images|fire|extinguisher|vertically-oriented)\b", str(description or ""), re.I))
            )
            bench_like = class_name == "bench"
            grate_like = class_name == "drain_grate"
            vehicle_small_like = class_name in {"bicycle", "cart"}
            unclassified_like = class_name == "unclassified"
            anomalous_sign = (
                class_name == "sign"
                and not box_like
                and bool(re.search(r"\b(?:tripod|circular\s+frame|alternating\s+\w+\s+and\s+\w+\s+segments|fan|solar|windmill|blades?)\b", str(description or ""), re.I))
            )
            if not any((box_like, bench_like, grate_like, vehicle_small_like, unclassified_like, anomalous_sign)):
                return None

        if isinstance(crop, (str, Path)):
            with Image.open(crop) as image:
                crop = image.convert("RGB")
        elif isinstance(crop, np.ndarray):
            crop = Image.fromarray(crop)
        if max(crop.size) > 768:
            crop = crop.copy()
            crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        crop.save(output, format="JPEG", quality=90)
        image_url = "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")

        if self.mode == "targeted" and bench_like and not box_like:
            prompt = (
                "请仔细看图片中橙色方框里的主体物体：它是不是一把户外园区长椅？"
                "（注意：如果是垃圾箱、室内办公桌/办公椅、或树干，请回答 NO。）"
                "只回答 YES 或 NO，不要输出其他文字。"
            )
            body = {
                "model": self.model,
                "temperature": 0,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]}],
            }
            request = Request(self.endpoint, data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)["choices"][0]["message"]["content"].strip().upper()
            is_bench = reply.startswith("YES") or ("YES" in reply and "NO" not in reply)
            if is_bench:
                parsed = {
                    "class_name": "bench",
                    "name_zh": "园区长椅",
                    "mobility": "immovable",
                    "reason": "VLM 视觉确认：户外园区长椅（固定设施，不可移动）",
                }
            else:
                parsed = {
                    "class_name": "unclassified",
                    "name_zh": "非长椅（已纠偏）",
                    "mobility": "immovable",
                    "reason": "VLM 视觉否决：橙框内不是户外长椅（实为垃圾箱/室内办公桌椅/树干等，已移出长椅类别）",
                }
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "old_class": class_name,
                        "old_description": description,
                        "raw_reply": reply,
                        "vlm": parsed,
                    }, ensure_ascii=False) + "\n")
            return parsed

        if self.mode == "targeted" and grate_like:
            prompt = (
                "请仔细观察图片中橙色方框里的主体，从以下三项中选出最符合的一项（只回答字母 A、B 或 C）：\n"
                "A. 真实的立体金属井盖或镂空下水格栅（能看清金属盖板、边框或排水孔洞）\n"
                "B. 地面白色或黄色油漆喷涂标线（如路面圆圈、车道线、箭头、自行车/文字喷漆符号）\n"
                "C. 地面阴影、树影、地砖接缝、路面污渍，或画面太模糊看不清\n"
                "只输出一个字母（A、B 或 C），不要输出其他文字。"
            )
            body = {
                "model": self.model,
                "temperature": 0,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]}],
            }
            request = Request(self.endpoint, data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)["choices"][0]["message"]["content"].strip().upper()
            choice = reply[:1] if reply[:1] in {"A", "B", "C"} else ("A" if "A" in reply and "B" not in reply and "C" not in reply else "C")
            if choice == "A":
                parsed = {
                    "class_name": "drain_grate",
                    "name_zh": "井盖/格栅",
                    "mobility": "immovable",
                    "reason": "VLM 视觉确认：真实地面井盖或下水格栅（固定设施，不可移动）",
                }
            elif choice == "B":
                parsed = {
                    "class_name": "background_noise",
                    "name_zh": "地面油漆标线",
                    "mobility": "immovable",
                    "reason": "VLM 视觉否决：橙框内为地面油漆喷涂标线/圆圈符号，非真实井盖",
                }
            else:
                parsed = {
                    "class_name": "background_noise",
                    "name_zh": "地面阴影/模糊路面",
                    "mobility": "immovable",
                    "reason": "VLM 视觉否决：橙框内仅为地面阴影、接缝或画面模糊，非真实井盖/格栅",
                }
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "old_class": class_name,
                        "old_description": description,
                        "raw_reply": reply,
                        "vlm": parsed,
                    }, ensure_ascii=False) + "\n")
            return parsed

        if self.mode == "targeted" and box_like:
            prompt = (
                "请仔细看图片中橙色方框里的主体物体：它是不是消防器材（银色金属灭火器箱/消防柜，或红色灭火器）？"
                "（注意区分普通灰金属配电箱、普通道路警示牌，以及灭火器箱/红色灭火器。）"
                "只回答 YES 或 NO，不要输出其他文字。"
            )
            body = {
                "model": self.model,
                "temperature": 0,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]}],
            }
            request = Request(self.endpoint, data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)["choices"][0]["message"]["content"].strip().upper()
            is_fire = reply.startswith("YES") or ("YES" in reply and "NO" not in reply)
            if is_fire:
                is_red_ext = bool(re.search(r"\bextinguisher\b|灭火器", str(description or ""), re.I)) and not bool(
                    re.search(r"\b(?:cabinet|box)\b|箱|柜", str(description or ""), re.I)
                )
                if is_red_ext:
                    parsed = {
                        "class_name": "fire_extinguisher",
                        "name_zh": "灭火器",
                        "mobility": "movable",
                        "reason": "红色灭火器（VLM 视觉确认）",
                    }
                else:
                    parsed = {
                        "class_name": "fire_cabinet",
                        "name_zh": "银色金属灭火器箱",
                        "mobility": "immovable",
                        "reason": "银色金属灭火器箱，内放灭火器，正面有红色灭火器标识（VLM 视觉确认，固定设施不可移动）",
                    }
            elif class_name == "sign":
                parsed = {
                    "class_name": "sign",
                    "name_zh": "标牌/警示牌",
                    "mobility": "movable",
                    "reason": "VLM 视觉确认非灭火器箱，保留原标牌类别",
                }
            else:
                parsed = {
                    "class_name": "electrical_box",
                    "name_zh": "配电/金属柜箱",
                    "mobility": "immovable",
                    "reason": "普通金属柜/配电箱，正面未见红色灭火器标识（VLM 视觉确认，固定设施不可移动）",
                }
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "old_class": class_name,
                        "old_description": description,
                        "raw_reply": reply,
                        "vlm": parsed,
                    }, ensure_ascii=False) + "\n")
            return parsed
        allowed = (
            "unclassified, bench, trash_can, furniture, shelf, sign, temporary_sign, traffic_cone, barrier, railing, "
            "electrical_box, cabinet, drain_grate, door, pillar, building, lamp_post, tree, car, bus, "
            "bicycle, cart, suitcase, solar_fan, fire_cabinet, fire_hydrant, fire_extinguisher, emergency_sign, "
            "person, human_fragment, vehicle_fragment, background_noise"
        )
        clue = str(description or "").strip()[:160]
        prompt = (
            "观察图片中橙色方框里的目标物体，严格只描述你亲眼在框内看到的真实物体，禁止猜测或套用未看到的特征。"
            "分类参考：\n"
            "- 高大照明路灯/灯杆选 `lamp_post`（注意：地面矮桩/矮柱选 `pillar` 或 `barrier`，不要误选路灯）；\n"
            "- 道路标牌/指示牌/警示牌选 `sign`，井盖/下水格栅选 `drain_grate`，室外垃圾箱选 `trash_can`，货架选 `shelf`；\n"
            "- 仅地面油漆喷涂标线（如白色/黄色圆圈、自行车道符号、箭头、文字）、地面格线、地毯或阴影（非立体物体），一律选 `background_noise`（不要把地面白色喷漆圆圈/符号误判成 `drain_grate` 井盖）；\n"
            "- 画面太模糊看不清、或不属于列表任何类别时选 `unclassified`，并在 `what_i_see` 中客观描述颜色与形状。"
            f"像素掩码原始英文线索（仅作弱参考，与画面矛盾时以画面为准）：{clue}。"
            "只返回一个合法 JSON：{\"what_i_see\":\"一句话客观描述橙框内物体\",\"name_zh\":\"2-8字中文名\","
            "\"class_name\":\"英文类别\",\"mobility\":\"movable或immovable\",\"reason\":\"简短中文理由\"}。"
            f"class_name 必须从以下词中选一个：{allowed}。"
            "mobility 判断参考：movable 包括车辆/三轮车/路锥/落地临时标牌/小推车/行李箱/垃圾箱/办公椅/可移围挡/货架；"
            "immovable 包括长椅/消防柜/消火栓/建筑墙体/立柱/门/护栏/灯杆/树木/井盖/固定标牌/固定柜箱。"
        )
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]}],
        }
        request = Request(self.endpoint, data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout) as response:
            reply = json.load(response)["choices"][0]["message"]["content"].strip()
        if reply.startswith("```"):
            reply = reply.partition("\n")[2].rpartition("```")[0].strip()
        m = re.search(r"\{.*\}", reply, re.S)
        raw_json = m.group(0) if m else reply
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            def _grab(key):
                km = re.search(rf'"{key}"\s*:\s*"([^"]*)"', raw_json)
                return km.group(1).strip() if km else ""
            parsed = {
                "what_i_see": _grab("what_i_see"),
                "name_zh": _grab("name_zh"),
                "class_name": _grab("class_name") or class_name,
                "mobility": _grab("mobility"),
                "reason": _grab("reason") or "VLM 依据裁剪图完成视觉复核",
            }
        if parsed.get("mobility") not in {"movable", "immovable"}:
            cls_norm = normalize_label(parsed.get("class_name", class_name))
            parsed["mobility"] = "immovable" if cls_norm in _FIXED else "movable"
        if not isinstance(parsed.get("reason"), str) or not parsed["reason"].strip():
            parsed["reason"] = "VLM 依据裁剪图完成视觉复核"
        what = str(parsed.get("what_i_see") or "").strip()
        if what and what not in parsed["reason"]:
            parsed["reason"] = f"{what}；{parsed['reason']}"
        if parsed.get("class_name") == "fire_extinguisher" and re.search(r"模糊|看不清|看起来像|黑|黄|白|绿", parsed["reason"]):
            parsed["class_name"] = "unclassified"
        if parsed.get("class_name") == "drain_grate" and re.search(r"bike\s*lane|bicycle\s*(?:symbol|lane|path)|painted\s+on|白色.*?(?:圆圈|标线|符号)|路面.*?喷漆", f"{description} {parsed.get('reason','')}", re.I):
            parsed["class_name"] = "background_noise"
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "old_class": class_name,
                    "old_description": description,
                    "vlm": parsed,
                }, ensure_ascii=False) + "\n")
        return parsed


def _contain_ratio(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(area_a, area_b))


def filter_human_event_boxes(
    humans,
    *,
    min_conf=0.50,
    nms_iou=0.45,
    contain_thresh=0.70,
    min_height_px=60,
    min_width_px=25,
):
    """Filter raw person detections for Event Memory: drop low-conf/tiny boxes and NMS overlaps."""
    cands = []
    for h in humans or []:
        box = h.get("bbox_xyxy") or []
        if len(box) != 4:
            continue
        conf = float(h.get("confidence") or 0.0)
        if conf < min_conf:
            continue
        x0, y0, x1, y1 = [float(v) for v in box]
        if (y1 - y0) < min_height_px or (x1 - x0) < min_width_px:
            continue
        cands.append(h)
    cands.sort(key=lambda r: float(r.get("confidence") or 0.0), reverse=True)
    kept = []
    for row in cands:
        b = row["bbox_xyxy"]
        if any(_iou(o["bbox_xyxy"], b) >= nms_iou or _contain_ratio(o["bbox_xyxy"], b) >= contain_thresh for o in kept):
            continue
        kept.append(row)
    return kept


def detect_instances(rgb, detector, segmenter, *, reviewer=None, vocabulary=VOCABULARY, min_mask_area=32,
                     cross_class_nms_iou=0.6, max_box_area_ratio=0.45, subtract_humans=False,
                     depth=None, max_depth_m=None):
    """Run box detection before segmentation and separate human episode inputs."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.shape[0] or not image.shape[1]:
        raise ValueError("RGB input must be a nonempty H×W×3 uint8 image")
    if min_mask_area < 1:
        raise ValueError("minimum mask area must be positive")
    width, height = image.shape[1], image.shape[0]
    img_area = float(width * height)
    depth_arr = np.asarray(depth, dtype=float) if depth is not None else None
    objects, humans = [], []
    detections = sorted(detector(image, vocabulary), key=lambda d: -float(d["confidence"]))
    for detection in detections:
        class_name = normalize_label(detection["label"])
        if class_name in _FRAGMENT_CLASSES or class_name == "unclassified":
            continue
        box = np.asarray(detection["bbox_xyxy"], dtype=float)
        confidence = float(detection["confidence"])
        if box.shape != (4,) or not np.isfinite(box).all() or not 0 <= confidence <= 1:
            raise ValueError("invalid detector box or confidence")
        box = np.clip(box, 0, [width, height, width, height])
        x0, y0 = np.floor(box[:2]).astype(int)
        x1, y1 = np.ceil(box[2:]).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        box_area = float((x1 - x0) * (y1 - y0))
        if class_name != "person" and max_box_area_ratio and box_area / img_area > max_box_area_ratio:
            continue
        if class_name != "person" and depth_arr is not None and max_depth_m is not None:
            patch = depth_arr[y0:y1, x0:x1]
            valid = patch[np.isfinite(patch) & (patch > 0.25)]
            if valid.size < 16 or float(np.percentile(valid, 35)) > float(max_depth_m):
                continue
        row = {
            "class_name": class_name,
            "bbox_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "confidence": confidence,
            "description": str(detection.get("description") or detection["label"]),
        }
        if class_name == "person":
            if not any(_iou(other["bbox_xyxy"], row["bbox_xyxy"]) >= .45 for other in humans):
                humans.append(row)
        else:
            if not any(_iou(other["bbox_xyxy"], row["bbox_xyxy"]) >= cross_class_nms_iou for other in objects):
                objects.append(row)
    objects = suppress_contained_label_boxes(objects)
    if not objects:
        return {"objects": [], "humans": humans}
    obj_boxes = [row["bbox_xyxy"] for row in objects]
    human_union = None
    if subtract_humans and humans:
        h_boxes = [row["bbox_xyxy"] for row in humans]
        all_masks = list(segmenter(image, obj_boxes + h_boxes))
        if len(all_masks) != len(obj_boxes) + len(h_boxes):
            raise ValueError("segmenter must return one mask per prompt box")
        masks = all_masks[:len(obj_boxes)]
        h_masks = all_masks[len(obj_boxes):]
        human_union = np.zeros(image.shape[:2], dtype=bool)
        for h_row, hm in zip(humans, h_masks):
            hx0, hy0, hx1, hy1 = h_row["bbox_xyxy"]
            hm_bool = np.asarray(hm, dtype=bool)
            if hm_bool.shape == image.shape[:2]:
                human_union[hy0:hy1, hx0:hx1] |= hm_bool[hy0:hy1, hx0:hx1]
    else:
        masks = list(segmenter(image, obj_boxes))
        if len(masks) != len(objects):
            raise ValueError("segmenter must return one mask per object box")
    retained = []
    for row, mask in zip(objects, masks):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != image.shape[:2]:
            raise ValueError("SAM2 mask must have original RGB dimensions")
        x0, y0, x1, y1 = row["bbox_xyxy"]
        bounded = np.zeros_like(mask)
        bounded[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        if human_union is not None:
            bounded &= ~human_union
        if np.count_nonzero(bounded) < min_mask_area:
            continue
        crop = image[y0:y1, x0:x1]
        row.update(classify_mobility(row["class_name"], row["description"], crop, reviewer))
        if row["class_name"] == "person":
            humans.append({key: row[key] for key in ("class_name", "bbox_xyxy", "confidence", "description")})
        elif row["class_name"] not in _FRAGMENT_CLASSES:
            retained.append(dict(row, mask=bounded))
    return {"objects": retained, "humans": humans}


def _iou(left, right):
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    area = width * height
    union = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1]) - area
    return area / union if union > 0 else 0.0


def _ioa(inner, outer):
    width = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    inter = width * height
    inner_area = max(0, inner[2] - inner[0]) * max(0, inner[3] - inner[1])
    return inter / inner_area if inner_area > 0 else 0.0


_LABEL_SUBPART_CLASSES = frozenset({"sign", "temporary_sign", "emergency_sign"})
_CONTAINER_CLASSES = frozenset({"fire_cabinet", "electrical_box", "cabinet", "bus", "car", "trash_can"})


def suppress_contained_label_boxes(objects, ioa_threshold=0.75):
    """Drop label/sign boxes mostly contained inside a larger cabinet/vehicle box."""
    containers = [o for o in objects if o.get("class_name") in _CONTAINER_CLASSES]
    if not containers:
        return objects
    kept = []
    for row in objects:
        if row.get("class_name") in _LABEL_SUBPART_CLASSES:
            bx = row["bbox_xyxy"]
            area = max(0, bx[2] - bx[0]) * max(0, bx[3] - bx[1])
            contained = False
            for c in containers:
                cbx = c["bbox_xyxy"]
                c_area = max(0, cbx[2] - cbx[0]) * max(0, cbx[3] - cbx[1])
                if c_area > area and _ioa(bx, cbx) >= ioa_threshold:
                    contained = True
                    break
            if contained:
                continue
        kept.append(row)
    return kept


class OpenVocabularySAM2:
    """Lazy local GroundingDINO or YOLO-World with SAM2 box prompts."""

    def __init__(self, detector_path, sam_weights, *, device=None, confidence=.25):
        self.detector_path, self.sam_weights = Path(detector_path), Path(sam_weights)
        if not self.detector_path.exists():
            raise FileNotFoundError(self.detector_path)
        if not self.sam_weights.is_file():
            raise FileNotFoundError(self.sam_weights)
        if "sam2" not in self.sam_weights.name.lower():
            raise ValueError("use a SAM2 checkpoint with sam2 in its filename")
        if not 0 <= confidence <= 1:
            raise ValueError("detection confidence must be in [0, 1]")
        self.device, self.confidence = device, confidence
        self._detector = self._segmenter = self._vocabulary = None

    def _detect(self, image, vocabulary):
        from PIL import Image

        if self.detector_path.is_dir():
            return self._grounding_dino(Image.fromarray(image), vocabulary)
        from ultralytics import YOLOWorld

        if self._detector is None:
            self._detector = YOLOWorld(str(self.detector_path))
        if self._vocabulary != tuple(vocabulary):
            self._detector.set_classes(list(vocabulary))
            self._vocabulary = tuple(vocabulary)
        result = self._detector.predict(Image.fromarray(image), conf=self.confidence,
                                        device=self.device, verbose=False)[0]
        return [
            {"label": result.names[int(label)], "confidence": float(score), "bbox_xyxy": box.tolist()}
            for label, score, box in zip(result.boxes.cls.cpu(), result.boxes.conf.cpu(), result.boxes.xyxy.cpu())
        ]

    def _grounding_dino(self, image, vocabulary):
        from park_memory.realtime_perception import GroundedSafetyDetector

        if self._detector is None:
            import torch

            device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self._detector = GroundedSafetyDetector(device=device, threshold=self.confidence,
                                                    model_path=self.detector_path)
        detector = self._detector
        prompt = ". ".join(vocabulary) + "."
        inputs = detector.processor(
            images=image, text=prompt, return_tensors="pt",
            size={"shortest_edge": detector.short_side, "longest_edge": int(detector.short_side * 1.667)},
        ).to(detector.device)
        with detector.torch.inference_mode():
            outputs = detector.model(**inputs)
        result = detector.processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs.input_ids, threshold=self.confidence, text_threshold=.22,
            target_sizes=[(image.height, image.width)],
        )[0]
        return [{"label": label, "confidence": score, "bbox_xyxy": box}
                for label, score, box in zip(result["text_labels"], result["scores"].cpu().tolist(),
                                             result["boxes"].cpu().tolist())]

    def _segment(self, image, boxes):
        from PIL import Image
        from ultralytics import SAM

        if self._segmenter is None:
            self._segmenter = SAM(str(self.sam_weights))
        result = self._segmenter.predict(Image.fromarray(image), bboxes=boxes,
                                         device=self.device, verbose=False)[0]
        # Ultralytics postprocessing can drop prompts and sort masks by quality.
        # Assign each resulting mask to one prompt using original-image geometry.
        masks = [] if result.masks is None else result.masks.data.cpu().numpy()
        supports = [tuple(row) for row in result.boxes.xyxy.cpu().tolist()]
        pairings = sorted(
            (-_iou(box, support), box_index, mask_index)
            for box_index, box in enumerate(boxes) for mask_index, support in enumerate(supports)
            if _iou(box, support) > 0
        )
        aligned = [np.zeros(image.shape[:2], dtype=bool) for _ in boxes]
        used_boxes, used_masks = set(), set()
        for _, box_index, mask_index in pairings:
            if box_index not in used_boxes and mask_index not in used_masks:
                aligned[box_index] = masks[mask_index]
                used_boxes.add(box_index)
                used_masks.add(mask_index)
        return aligned

    def detect_instances(self, rgb, **options):
        return detect_instances(rgb, self._detect, self._segment, **options)

    def warmup(self):
        """Load both configured models using the same box-prompt API as frames."""
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        self._detect(image, VOCABULARY)
        self._segment(image, [[16, 16, 96, 96]])

    def segment(self, rgb, *, on_humans=None, **options):
        """Return DAAAM SegmentationService-compatible boxes and binary masks."""
        result = self.detect_instances(rgb, **options)
        if on_humans and result["humans"]:
            on_humans(result["humans"])
        mapping = {label: index for index, label in enumerate((*_PATTERNS, "cabinet"))}
        detections = [[*obj["bbox_xyxy"], obj["confidence"], mapping[obj["class_name"]]]
                      for obj in result["objects"]]
        return (np.asarray(detections, dtype=float).reshape(-1, 6),
                [obj["mask"] for obj in result["objects"]])


def rgbd_position(mask, depth, intrinsics, camera_to_world, *, minimum_pixels=12):
    """Find a robust world position inside an instance mask with depth in metres."""
    depth = np.asarray(depth, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    intrinsics = np.asarray(intrinsics, dtype=float)
    camera_to_world = np.asarray(camera_to_world, dtype=float)
    if depth.ndim != 2 or depth.shape != mask.shape or minimum_pixels < 1:
        raise ValueError("mask and depth must have matching two-dimensional shapes")
    if (intrinsics.shape != (3, 3) or camera_to_world.shape != (4, 4)
            or not np.isfinite(intrinsics).all() or not np.isfinite(camera_to_world).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
        raise ValueError("invalid intrinsics or camera pose")
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(x) < minimum_pixels:
        return None
    z = depth[y, x]
    low, high = np.quantile(z, [.20, .70])
    middle = (low <= z) & (z <= high)
    z, x, y = z[middle], x[middle], y[middle]
    cloud = np.column_stack(((x - intrinsics[0, 2]) * z / intrinsics[0, 0],
                             (y - intrinsics[1, 2]) * z / intrinsics[1, 1], z))
    center = np.median(cloud, axis=0)
    world = camera_to_world[:3, :3] @ center + camera_to_world[:3, 3]
    return world.tolist()


def preserve_native_object_candidates(hydra_config):
    """Copy Hydra config with native caption-only object merges disabled."""
    config = deepcopy(hydra_config)
    functors = config["backend"]["update_functors"]
    # Native <= 0 selects geometry-only containment. Cosine similarity cannot
    # reach 1.1, so this preserves the candidates for merge_objects below.
    functors["objects"]["daaam_object_embedding_merge_threshold"] = 1.1
    if "metadata_sync" in functors:
        functors["metadata_sync"]["merge_threshold"] = 1.1
    return config



def _compatible_similarities(left, right):
    values = []
    for name in sorted(set(left) & set(right)):
        a, b = np.asarray(left[name], dtype=float), np.asarray(right[name], dtype=float)
        if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            continue
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm > 0:
            values.append(float(np.clip(a @ b / norm, -1, 1)))
    return values


def merge_objects(objects, *, min_similarity=.85, bench_radius_m=2.5, default_radius_m=.5):
    """Complete-link same-class/same-mobility merge, preserving every input row."""
    if not 0 <= min_similarity <= 1 or not all(
            math.isfinite(radius) and radius > 0 for radius in (bench_radius_m, default_radius_m)):
        raise ValueError("invalid merge threshold or radius")
    kinds = {"fg_merged": 0, "fe_unmerged": 1, "bg_recovered": 2}
    ranked = sorted(objects, key=lambda row: (kinds.get(row.get("source_kind"), 3),
                                               -row.get("observation_count", 0), row["node_id"]))
    groups, audit = [], []

    def pair(left, right):
        name = left["class_name"]
        if (name in _NON_ENTITIES | {"unclassified"} or name != right["class_name"]
                or left["mobility"] != right["mobility"]
                or left.get("dynamic") or right.get("dynamic")):
            return None
        if left.get("instance_key") and right.get("instance_key") and left["instance_key"] != right["instance_key"]:
            return None
        left_position, right_position = left["position_m"], right["position_m"]
        distance = math.dist(left_position, right_position)
        radius = bench_radius_m if name == "bench" else default_radius_m
        if distance > radius:
            return None
        similarities = _compatible_similarities(left.get("features", {}), right.get("features", {}))
        if not similarities or min(similarities) < min_similarity:
            return None
        return {"distance_m": distance, "minimum_cosine_similarity": min(similarities)}

    for row in ranked:
        for group in groups:
            scores = [pair(row, member) for member in group]
            if all(score is not None for score in scores):
                audit.append({"from_node_id": row["node_id"], "to_node_id": group[0]["node_id"],
                              "class_name": row["class_name"], "mobility": row["mobility"],
                              "checks": [{"peer_node_id": member["node_id"], **score}
                                         for member, score in zip(group, scores)]})
                group.append(row)
                break
        else:
            groups.append([row])
    return groups, audit
