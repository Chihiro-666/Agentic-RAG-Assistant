"""Content-addressed retrieval snapshots and request-local citation records."""
import hashlib
import json
import re


MARKER = re.compile(r"\[(E-[0-9a-f]{24})\]")


def evidence_id(kind, source, parent_id, text):
    key = json.dumps([kind, source, parent_id, text], ensure_ascii=False, separators=(",", ":"))
    return "E-" + hashlib.sha256(key.encode()).hexdigest()[:24]


def format_chunk(kind, source, parent_id, text):
    body = text.strip()
    ref = evidence_id(kind, source, parent_id, body)
    return f"父块 ID：{parent_id}\n证据 ID：{ref}\n文件名：{source}\n内容：{body}"


def snapshot(chunk, tool_name):
    header, sep, text = chunk.partition("\n内容：")
    if not sep:
        return None
    fields = dict(line.split("：", 1) for line in header.splitlines() if "：" in line)
    kind = "parent" if tool_name == "retrieve_parent_chunks" else "child"
    source, parent = fields.get("文件名", ""), fields.get("父块 ID", "")
    return {"id": evidence_id(kind, source, parent, text), "source": source,
            "parent_id": parent, "kind": kind, "text": text}


def citation_catalog(answers):
    catalog = {}
    for ans in answers:
        for fact_id, item in ans.get("evidence", {}).items():
            ref = item.get("evidence_id")
            if not ref:
                continue
            entry = catalog.setdefault(ref, {"source": item["source"], "parent_id": item["parent_id"],
                                             "text": item["text"], "origins": []})
            entry["origins"].append({"call_id": item["call_id"], "question": ans["question"],
                                     "fact": ans["facts"][int(fact_id)], "quote": item["quote"]})
    return catalog


def _terms(text):
    """Chinese character pairs and whole Latin terms, independent of a tokenizer."""
    text = re.sub(r"是什么|什么是|请问|什么|多少|是否|如何|哪些", " ", text.casefold())
    terms = set(re.findall(r"[a-z0-9]+", text))
    for word in re.findall(r"[\u3400-\u9fff]+", text):
        terms.update(word[i:i+2] for i in range(len(word) - 1))
    return terms


def related_passages(answer):
    """Find short, verbatim background passages in this subquestion's actual tool results."""
    terms = _terms(answer["question"])
    missing_terms = _terms(" ".join(answer["gaps"]))
    origins = {}
    for step in answer["rounds"]:
        for ref in step["returned_ids"]:
            origins.setdefault((step["call"]["name"], ref), step["call_id"])

    candidates = []
    for chunk in answer.get("contexts", []):
        for tool in ("search_child_chunks", "retrieve_parent_chunks"):
            record = snapshot(chunk, tool)
            if record and (tool, record["id"]) in origins:
                break
        else:
            continue
        body = record["text"]
        # A hybrid-search hit may use synonyms with no literal term overlap.
        # Keep the retrieval order as a fallback; prefer lexical matches when present.
        best_score = -1
        excerpt = ""
        for line in re.finditer(r"[^\r\n]+", body):
            tokens = _terms(line[0])
            overlap = len(tokens & terms) + len(tokens & missing_terms)
            # Prefer a focused sentence to a long product overview on tied matches.
            score = overlap + overlap / (1 + len(tokens))
            if score <= best_score:
                continue
            # Include the description under a matching heading; stop at the next section.
            passage = line[0].strip()
            if passage.startswith("#"):
                passage = re.split(r"\n(?=#{1,6}\s)", body[line.start():], maxsplit=1)[0].strip()
                if "\n" not in passage:
                    continue
            if any(passage in v["quote"] for v in answer.get("evidence", {}).values()):
                continue
            best_score, excerpt = score, passage[:240].rstrip()
        if excerpt:
            candidates.append((best_score, record, excerpt, origins[tool, record["id"]]))

    selected = []
    seen = []
    for _, record, quote, call_id in sorted(candidates, key=lambda item: -item[0]):
        if any(quote in previous or previous in quote for previous in seen):
            continue
        selected.append((record, quote, call_id))
        seen.append(quote)
        if len(selected) == 2:
            break
    return selected
