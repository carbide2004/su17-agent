"""Tool names and JSON contracts shared by the model client and the executor."""
from __future__ import annotations

from copy import deepcopy
import math

ID = {"type": "string", "minLength": 1, "maxLength": 96}
TEXT = {"type": "string", "minLength": 1, "maxLength": 2000}
BOX = {"type": "array", "minItems": 4, "maxItems": 4,
       "items": {"type": "number", "minimum": 0, "maximum": 1}}
MODEL_STATUSES = ("completed", "partial", "not_confirmed", "unsupported")


def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": list(required), "additionalProperties": False}}}


TOOLS = (
    _tool("get_state", "刷新飞控状态。当前飞控状态已经随任务上下文传入；不需要刷新时直接执行任务。"),
    _tool("observe", "拍摄一张新的前视 RGB-D。若要证明是转向完成后的新图，after_action_id 填已完成的动作 ID；没有先转向则不填。",
          {"after_action_id": ID}),
    _tool("measure", "在保存的同一帧里测距。ROI 为左上原点归一化 [x1,y1,x2,y2]。框住物体内部的一块清晰表面，避开边缘、镂空和背景。第二个框用于估计两个可见区域代表点的地面间距。",
          {"frame_id": ID, "roi": BOX, "reference_roi": BOX}, ("frame_id", "roi")),
    _tool("list_observations", "列出本任务看过的方向、帧和测量证据，不返回图像。"),
    _tool("recall", "按帧编号回看本任务的原始 RGB，不重拍。", {"frame_id": ID}, ("frame_id",)),
    _tool("look", "请求原地转向，角度单位为度，右转为正。飞控确认完成后才算成功。",
          {"yaw_delta_deg": {"type": "number", "minimum": -45, "maximum": 45}}, ("yaw_delta_deg",)),
    _tool("hold", "停止任务运动，定位有效时请求保持当前位置。"),
    _tool("ask_user", "缺少任务条件时向用户追问。", {"question": TEXT}, ("question",)),
    _tool("finish", "提交结论。已完成或部分完成须引用本任务的帧、测量或工具结果。",
          {"status": {"type": "string", "enum": list(MODEL_STATUSES)}, "summary": TEXT,
           "evidence_ids": {"type": "array", "maxItems": 16, "items": ID}},
          ("status", "summary", "evidence_ids")),
)


def schemas(allowed, *, settled_actions=None, evidence_ids=None):
    output = deepcopy([t for t in TOOLS if t["function"]["name"] in allowed])
    for tool in output:
        function = tool['function']
        p = function['parameters']
        if function['name'] == 'observe' and settled_actions is not None:
            if settled_actions:
                p['properties']['after_action_id']['enum'] = list(settled_actions)
            else:
                del p['properties']['after_action_id']
        if function['name'] == 'finish' and evidence_ids:
            p['properties']['evidence_ids']['items']['enum'] = list(evidence_ids)
        for name, spec in p['properties'].items():
            if name not in p['required']:
                p['properties'][name] = {'anyOf': [spec, {'type': 'null'}], 'default': None}
    return output


def _validate(value, schema):
    kind = schema["type"]
    if kind == "string":
        return (isinstance(value, str) and bool(value.strip())
                and schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 3000)
                and ("enum" not in schema or value in schema["enum"]))
    if kind == "number":
        return (type(value) in (float, int) and schema["minimum"] <= value <= schema["maximum"]
                and math.isfinite(value))
    if kind == "array":
        return (isinstance(value, list) and schema.get("minItems", 0) <= len(value) <= schema["maxItems"]
                and all(_validate(v, schema["items"]) for v in value))
    raise ValueError(f"unsupported schema: {kind}")


def parse_call(call, allowed):
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        raise ValueError("expected one tool call")
    name, args = call["name"], call["arguments"]
    if not isinstance(name, str) or name not in allowed:
        raise ValueError("tool not enabled")
    schema = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == name)
    if not isinstance(args, dict) or not set(args) <= set(schema["properties"]):
        raise ValueError("tool arguments contain unrecognized fields")
    # Some tool decoders emit null for omitted optional arguments.
    args = {k: v for k, v in args.items() if v is not None or k in schema["required"]}
    missing = set(schema["required"]) - set(args)
    if missing:
        raise ValueError("missing argument: " + ", ".join(sorted(missing)))
    for k, v in args.items():
        if not _validate(v, schema["properties"][k]):
            raise ValueError(f"invalid argument: {k}")
    if any(k in args and not (args[k][0] < args[k][2] and args[k][1] < args[k][3])
           for k in ("roi", "reference_roi")):
        raise ValueError("ROI must have positive width and height")
    return name, args
