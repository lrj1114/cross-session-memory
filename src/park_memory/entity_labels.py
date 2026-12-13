"""Readable names and inspectable mission relevance from existing descriptions.

These are display/queue rules, not new perception or identity evidence. Original
categories, descriptions and IDs are never rewritten. A safety-related class is
not a finding that the object is dangerous.
"""
from __future__ import annotations

from functools import lru_cache
import re


_TERMS = (
    ('fire_extinguisher', '灭火器', r'fire extinguisher|灭火器'),
    ('fire_hydrant', '消防栓', r'fire hydrant|消防栓|消火栓'),
    ('fire_hose', '消防水带', r'fire hose|消防水带'),
    ('fire_cabinet', '消防箱', r'fire (?:equipment |hose |extinguisher )?(?:cabinet|box)|消防箱'),
    ('emergency_exit', '应急出口', r'emergency exit|fire exit|evacuation (?:sign|exit)|安全出口|应急出口|疏散指示'),
    ('alarm', '报警器', r'(?:fire |smoke )?alarm|smoke detector|报警器|烟感'),
    ('traffic_cone', '路锥', r'traffic cone|safety cone|路锥|交通锥'),
    ('bollard', '路桩', r'bollard|路桩'),
    ('manhole_cover', '井盖', r'manhole cover|井盖'),
    ('drain', '排水口／格栅', r'drain(?:age)? (?:grate|cover|opening)|catch basin(?: grate)?|drain|排水口|排水沟'),
    ('pothole', '坑洞', r'pothole|坑洞'),
    ('smoke', '烟雾', r'smoke|烟雾'),
    ('flame', '火焰', r'flame|火焰'),
    ('spill', '地面积液', r'spill|puddle|积液|积水'),
    ('curb_ramp', '路缘坡道', r'curb cut|curb ramp|路缘坡道'),
    ('ramp', '坡道', r'ramp|坡道'),
    ('curb', '路缘石', r'curb|kerb|路缘石|路沿'),
    ('staircase', '楼梯', r'staircase|stairs|stairway|steps|楼梯|台阶'),
    ('barrier', '围挡／挡杆', r'barrier|barricade|crossbar|围挡|挡杆'),
    ('railing', '护栏', r'railing|guardrail|handrail|护栏|扶手'),
    ('fence', '围栏', r'fence|围栏'),
    ('door_handle', '门把手', r'doorknob|door handle|门把手'),
    ('latch', '门闩', r'latch|门闩'),
    ('door', '门', r'door|gate|门'),
    ('electrical_box', '电气箱', r'electrical (?:box|cabinet|panel)|distribution (?:box|cabinet)|配电箱|电气箱'),
    ('cable', '线缆', r'cable|electrical wire|线缆|电线'),
    ('socket', '插座', r'electrical outlet|power outlet|socket|插座'),
    ('traffic_light', '信号灯', r'traffic light|traffic signal|信号灯'),
    ('license_plate', '车牌', r'licen[cs]e plate|number plate|车牌'),
    ('tire', '轮胎', r'(?:(?:car|vehicle|bicycle|motorcycle|bus) )?(?:tire|tyre)|轮胎'),
    ('wheel', '车轮', r'(?:(?:car|vehicle|bicycle|motorcycle|bus) )?wheel|车轮'),
    ('windshield', '挡风玻璃', r'(?:(?:car|vehicle|bus) )?(?:windshield|windscreen)|挡风玻璃'),
    ('rearview_mirror', '后视镜', r'rearview mirror|side mirror|后视镜'),
    ('headlight', '前照灯', r'headlight|headlamp|前照灯'),
    ('taillight', '尾灯', r'taillight|tail light|尾灯'),
    ('crosswalk', '人行横道标线', r'crosswalk(?: stripe)?|人行横道|斑马线'),
    ('line_marking', '线条／标线', r'(?:dashed |solid )?line(?: segment)?|标线'),
    ('arrow', '箭头标记', r'arrow|箭头'),
    ('motorcycle', '摩托车', r'motorcycle|motorbike|摩托车'),
    ('bicycle', '自行车', r'bicycle|bike|自行车'),
    ('vehicle', '车辆', r'car|truck|van|bus|vehicle|汽车|车辆'),
    ('person', '行人', r'person|man|woman|boy|girl|people|pedestrian|individual|行人|男子|女子'),
    ('clothing', '衣物', r'sweater|shirt|trousers|pants|jacket|coat|uniform|dress|衣服|裤子'),
    ('shoe', '鞋', r'shoe|sandal|boot|sneaker|鞋'),
    ('bag', '包', r'handbag|backpack|bag|手提包|背包'),
    ('suitcase', '行李箱', r'suitcase|行李箱'),
    ('hair', '头发', r'hair|头发'),
    ('poster', '海报', r'poster|海报'),
    ('plaque', '铭牌', r'plaque|铭牌'),
    ('sign', '标志牌', r'signboard|signage|sign|notice|标志牌|标牌'),
    ('whiteboard', '白板', r'whiteboard|白板'),
    ('screen', '显示屏', r'display screen|monitor|screen|显示屏'),
    ('mirror', '镜面', r'mirror|镜面'),
    ('concrete_block', '混凝土块', r'concrete block|混凝土块'),
    ('cushion', '坐垫', r'cushion|坐垫'),
    ('bench', '长椅', r'bench|长椅'),
    ('chair', '椅子', r'chair|seat|椅子'),
    ('table', '桌子', r'table|desk|桌子'),
    ('cabinet', '柜体', r'cabinet|柜体'),
    ('planter', '花盆', r'flowerpot|plant pot|planter|花盆'),
    ('flower', '花卉', r'rose|flower|orchid|花卉|玫瑰|兰花'),
    ('hedge', '绿篱', r'hedge|绿篱'),
    ('grass', '草地', r'grass|lawn|草地|草坪'),
    ('sky', '天空', r'sky|天空'),
    ('cloud', '云', r'cloud|云朵'),
    ('tree', '树木', r'tree|树木'),
    ('plant', '植物', r'plant|shrub|bush|leaves|植物|灌木'),
    ('bin', '垃圾桶', r'trash can|trashcan|garbage can|waste bin|bin|垃圾桶'),
    ('pole', '立杆', r'pole|立杆'),
    ('pillar', '柱子', r'pillar|column|柱子'),
    ('window', '窗户', r'window|窗户'),
    ('wall', '墙体', r'wall|墙体'),
    ('floor', '地面', r'floor|pavement|ground surface|地面'),
    ('road', '道路', r'road|roadway|道路'),
    ('mat', '地垫', r'mat|carpet|地垫|地毯'),
    ('light', '灯具', r'light|lamp|灯具'),
    ('vent', '通风口', r'vent|通风口'),
    ('pipe', '管道', r'pipe|管道'),
    ('box', '箱体', r'box|箱体'),
    ('building', '建筑', r'building|建筑'),
)
_RULES = [(kind, label, re.compile(r'(?<![a-z])(?:'+pattern+r')(?:s|es)?(?![a-z])', re.I))
          for kind, label, pattern in _TERMS]
_LABELS = {kind: label for kind, label, _ in _TERMS}
_LABELS.update(car='汽车', truck='卡车', pedestrian='行人', trashcan='垃圾桶',
               trash_can='垃圾桶', fire_equipment='消防设施', traffic_sign='交通标志')
_GENERIC = {'', 'other', 'unknown', 'object', 'unselected', 'unknown_object', '未知', '物体'}
_SAFETY_GROUPS = {
    **dict.fromkeys(('fire_extinguisher', 'fire_hydrant', 'fire_hose', 'fire_cabinet', 'alarm', 'fire_equipment'), 'fire_safety'),
    **dict.fromkeys(('person', 'pedestrian', 'vehicle', 'car', 'truck', 'motorcycle', 'bicycle'), 'people_vehicles'),
    **dict.fromkeys(('door', 'emergency_exit', 'staircase', 'ramp', 'curb_ramp',
                    'railing', 'barrier', 'traffic_cone', 'bollard', 'traffic_light'), 'access_safety'),
    **dict.fromkeys(('manhole_cover', 'drain', 'pothole', 'spill'), 'ground_safety'),
    **dict.fromkeys(('smoke', 'flame'), 'fire_safety'),
    **dict.fromkeys(('electrical_box', 'cable', 'socket'), 'electrical_safety'),
}


@lru_cache(maxsize=32768)
def _name(category, description):
    # Only the subject clause contributes a name. A poster depicting a person
    # or a bag with a car-shaped clasp must not become a pedestrian or vehicle.
    lead = re.split(r'\b(?:with|featuring|adorned|depicting|showing|containing|covered|displaying|that)\b|[.;。；]',
                    description.strip(), maxsplit=1, flags=re.I)[0][:160]
    candidates = []
    for kind, label, pattern in _RULES:
        match = pattern.search(lead)
        if match:
            candidates.append((match.start(), -(match.end()-match.start()), kind, label))
    if candidates:
        _, _, kind, label = min(candidates)
        return kind, label, 'description_keyword'
    if category not in _GENERIC:
        return category, _LABELS.get(category, category.replace('_', ' ')), 'category'
    if description.strip():
        text = description.strip()
        return 'unclassified', text[:52] + ('…' if len(text) > 52 else ''), 'description_excerpt'
    return 'unclassified', '待补充名称', 'unknown'


def presentation_fields(entity):
    category = str(entity.get('category') or '').strip().lower()
    description = str(entity.get('description') or '')
    kind, label, source = _name(category, description)
    return {'display_name': label, 'display_category': kind, 'display_name_source': source}


def classify_safety(entity):
    """Facility-inspection priority, never a safety/absence determination.

    Whole people/vehicles remain motion context. Parts such as wheels are not
    independent patrol assets. Unknown captions are retained for later review;
    unlabeled live tracks stay provisional so delayed DAAAM semantics can arrive.
    """
    fields = presentation_fields(entity)
    kind = fields['display_category']
    attributes = entity.get('attributes') or {}
    if any(attributes.get(k) is True for k in ('safety_relevant', 'hazard', 'blocked', 'damaged', 'fire', 'smoke')):
        return {'safety_relevant': True, 'safety_group': 'reported_condition',
                'safety_priority': 'focus',
                'safety_reason': '已有属性记录需要优先检查；不代表风险已确认'}
    group = _SAFETY_GROUPS.get(kind)
    if group:
        priority = ('critical' if group == 'fire_safety' else
                    'context' if group == 'people_vehicles' or kind == 'door' else 'focus')
        return {'safety_relevant': True, 'safety_group': group,
                'safety_priority': priority,
                'safety_reason': '安全巡检关注类别：' + fields['display_name']}
    if kind == 'unclassified' and not str(entity.get('description') or '').strip():
        return {'safety_relevant': True, 'safety_group': 'unclassified',
                'safety_priority': 'pending_semantics',
                'safety_reason': '等待本帧语义返回，暂存轨迹；不计为已识别的巡检重点'}
    if kind == 'unclassified':
        return {'safety_relevant': False, 'safety_group': 'unclassified',
                'safety_priority': 'deferred',
                'safety_reason': '现有描述未能识别为巡检设施；保留原始观测待复核'}
    return {'safety_relevant': False, 'safety_group': 'background',
            'safety_priority': 'deferred',
            'safety_reason': '当前任务延后此类对象的身份关联；原始观测保留'}
