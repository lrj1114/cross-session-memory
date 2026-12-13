"""Name the published comparison recordings by capture time in the viewer."""

BASELINE_SESSION = "20260813_152548"
COMPARISON_SESSION = "20260827_151638"


def _label_fields(record, *fields):
    for field in fields:
        text = record.get(field)
        if isinstance(text, str):
            record[field] = text.replace("第 1 期", "08-13 录制").replace("第 2 期", "08-27 录制")


def label_recordings(data):
    """Refresh display text in place while preserving session IDs and evidence."""
    views = data["session_views"]
    views["all"]["label"] = "两次录制总览"
    views[BASELINE_SESSION]["label"] = "08-13 15:25 · 基准录制"
    views[COMPARISON_SESSION]["label"] = "08-27 15:16 · 对照录制"
    badge_labels = {1: "08-13 · 基准录制", 2: "08-27 · 对照录制"}
    for record in data["objects"]:
        label = badge_labels.get(record.get("observed_phase"))
        if label:
            suffix = " · 原图补录" if record.get("observation_origin") == "recovered" else ""
            record["period_label"] = label + suffix
        _label_fields(record, "description")
        if record.get("safety"):
            _label_fields(record["safety"], "description_zh", "review_note_zh")
        for observation in record.get("history", []):
            _label_fields(observation, "summary")
    for event in data["events"]:
        _label_fields(event, "actor_desc", "summary_zh")
    return data


def label_recording_markup(markup):
    """Update the controls shared by the published page and its v2 copy."""
    labels = (
        ("巡检期次", "巡检录制"),
        ("第 1 期底图核对", "基准底图核对"),
        ("第2期 08-27 人物/交互", "08-27 对照录制事件"),
        ("第 2 期单期事件", "08-27 对照录制事件"),
        ("return object.period_label || (object.observed_phase ? `第 ${object.observed_phase} 期` : '');",
         "return object.period_label || '';"),
    )
    for original, label in labels:
        markup = markup.replace(original, label)
    return markup
