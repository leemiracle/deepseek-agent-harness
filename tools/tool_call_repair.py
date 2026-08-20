#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tool_call_repair.py — T 组件修复层：把"模型以纯文本吐出的工具调用"升格为结构化。

灵感源：openclaw packages/tool-call-repair（2900+ 行，见 Agent框架案例/openclaw/notes/02）
工业事实：模型（尤其中小/开源模型）常把工具调用写成纯文本而非结构化 tool_calls——
丢弃 = 工具面失效；本模块解析三种野语法并 promote。

支持语法（按命中率排序）：
  A. JSON-ish：```json {"name": "...", "arguments": {...}} ``` 或裸 JSON（含 tool_use 包裹）
  B. XML-ish：<tool_call>{"name":..., "arguments":...}</tool_call>（Qwen/多家训练格式）
  C. named-bracket：tool_name({"k": "v"}) / tool_name(key="v")（函数调用风格）

用法（CLI 自测）: python3 tools/tool_call_repair.py
被 agent_host.py 调用: from tools.tool_call_repair import repair_text_tool_calls
"""
import json
import re
import sys
from pathlib import Path

# --- 语法 A/B 共用：从文本中捞 JSON 对象并验证 tool-call 形状 ---
_JSON_OBJ = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.S)
_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S | re.I)
_TOOL_USE_TAG = re.compile(r'<tool[\s_-]use[^>]*>\s*(.*?)\s*</tool[\s_-]use>', re.S | re.I)
# --- 语法 C：name(...) 或 name(key=value) ---
_CALL_PAREN = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(\s*(\{.*?\}|\".*?\"|[^()]*?)\s*\)", re.S)


def _looks_like_call(d):
    """JSON 对象是否是工具调用形状：name+arguments / function.name / tool 字段族"""
    if not isinstance(d, dict):
        return False
    if "name" in d and ("arguments" in d or "parameters" in d or "args" in d):
        return True
    if "function" in d and isinstance(d["function"], dict) and "name" in d["function"]:
        return True
    if {"tool", "tool_name", "action"} & set(d):
        return True
    return False


def _normalize(d):
    """形状归一到 {name, arguments(dict), _syntax}"""
    if "function" in d and isinstance(d["function"], dict):
        args = d["function"].get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        return {"name": d["function"]["name"], "arguments": args}
    args = d.get("arguments", d.get("parameters", d.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"_raw": args}
    name = d.get("name", d.get("tool_name", d.get("tool", d.get("action"))))
    return {"name": name, "arguments": args}


def _parse_kwargs(s):
    """'k="v", n=3' → dict（语法 C 的裸参数形态）"""
    out = {}
    for m in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*("(?:[^"\\]|\\.)*"|\'[^\']*\'|[^,()]+)', s):
        k, v = m.group(1), m.group(2).strip()
        if v and v[0] in "\"'":
            v = v[1:-1]
        else:
            try:
                v = json.loads(v)
            except (json.JSONDecodeError, ValueError):
                pass
        out[k] = v
    return out


def repair_text_tool_calls(text, known_tools=None):
    """纯文本 → [{name, arguments, _syntax}, ...]（按出现顺序，去重）

    known_tools：宿主工具名集合。语法 C（named-bracket）无显式意图标记，
    **必须** name ∈ known_tools 才算中——否则代码里的普通函数调用全是噪音
    （openclaw 同款策略：promote 依赖工具注册表上下文）。None = 语法 C 关闭。
    """
    found, seen = [], set()

    def push(item, syntax):
        key = (item["name"], json.dumps(item.get("arguments", {}), sort_keys=True))
        if item["name"] and key not in seen:
            seen.add(key)
            item["_syntax"] = syntax
            found.append(item)

    # B. <tool_call> 标签优先（明确意图，且内容必是 JSON）
    import itertools
    for m in itertools.chain(_TOOL_CALL_TAG.finditer(text), _TOOL_USE_TAG.finditer(text)):
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if _looks_like_call(d):
            push(_normalize(d), "xml-tag")
    if found:
        return found
    # A. fenced ```json / 裸 JSON 对象
    for m in _JSON_OBJ.finditer(text):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if _looks_like_call(d):
            push(_normalize(d), "json")
    if found:
        return found
    # C. named-bracket：name({...}) 或 name(k=v)
    for m in _CALL_PAREN.finditer(text):
        name, payload = m.group(1), m.group(2).strip()
        if name in ("if", "for", "while", "print", "len", "str", "int", "dict", "list", "json",
                    "def", "class", "super", "range", "format", "assert", "raise", "isinstance"):
            continue  # 代码噪音：普通函数调用不是工具调用
        if payload.startswith("{"):
            try:
                args = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(args, dict):
                continue
        elif "=" in payload:
            args = _parse_kwargs(payload)
        elif not payload:
            args = {}
        else:
            continue
        if known_tools is None or name not in known_tools:
            continue  # 语法 C 保守门：不在工具表 = 代码噪音
        push({"name": name, "arguments": args}, "named-bracket")
    return found


def to_openai_tool_calls(repairs, id_prefix="repair"):
    """升格为 OpenAI tool_calls 形态（agent_host 的消息流可直接吞）"""
    return [{"id": f"{id_prefix}-{i}", "type": "function",
             "function": {"name": r["name"],
                          "arguments": json.dumps(r.get("arguments", {}), ensure_ascii=False)}}
            for i, r in enumerate(repairs)]


# ---- CLI 自测（零依赖，6 用例覆盖三语法+噪音+去重+升格）----
def _self_test():
    cases = [
        # A1 fenced json
        ('看看文件\n```json\n{"name": "read_file", "arguments": {"path": "src/main.rs"}}\n```\n',
         [("read_file", "json")]),
        # A2 裸 JSON + function 包裹（OpenAI 形状）
        ('我需要 {"function": {"name": "grep_tree", "arguments": {"pattern": "unsafe"}}} 来搜',
         [("grep_tree", "json")]),
        # B <tool_call> 标签（Qwen 训练格式）
        ('<tool_call>\n{"name": "run_verify", "arguments": {"cmd": "echo hi"}}\n</tool_call>',
         [("run_verify", "xml-tag")]),
        # C named-bracket + kwargs
        ('先 read_file(path="README.md", offset=1) 看看', [("read_file", "named-bracket")]),
        # 噪音：普通代码函数调用不误报
        ('print(json.dumps({"name": "x"})) 和 len(str(3))', []),
        # 去重：同调用出现两次只报一次
        ('{"name": "rl_smoke", "arguments": {}} 然后 {"name": "rl_smoke", "parameters": {}}',
         [("rl_smoke", "json")]),
    ]
    ok = True
    KT = {"read_file", "grep_tree", "run_verify", "rl_smoke", "llm_smoke"}  # 模拟宿主工具表
    for text, want in cases:
        got = [(r["name"], r["_syntax"]) for r in repair_text_tool_calls(text, known_tools=KT)]
        match = len(got) == len(want) and all(
            g[0] == w[0] and (w[1] is None or g[1] == w[1]) for g, w in zip(got, want))
        ok = ok and match
        mark = "✓" if match else "✗"
        print(f"  [{mark}] {want}: got={got}")
    # 升格形态验证
    tcs = to_openai_tool_calls(repair_text_tool_calls(cases[2][0]))
    shape = (tcs and tcs[0]["type"] == "function"
             and json.loads(tcs[0]["function"]["arguments"]) == {"cmd": "echo hi"})
    ok = ok and shape
    print(f"  [{'✓' if shape else '✗'}] promote→OpenAI tool_calls 形态")
    print("tool_call_repair self-test:", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_self_test())
