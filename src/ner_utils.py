import spacy
from itertools import permutations

nlp = spacy.load("en_core_web_sm")


def clean_span_text(span_text):
    span_text = span_text.strip()
    for prefix in ["the ", "a ", "an "]:
        if span_text.lower().startswith(prefix):
            return span_text[len(prefix):].strip()
    return span_text


def spans_overlap(s1, s2):
    return not (s1["end"] <= s2["start"] or s2["end"] <= s1["start"])


def remove_overlapping_spans(spans):
    spans = sorted(spans, key=lambda x: (-(x["end"] - x["start"]), x["start"]))

    selected = []
    for span in spans:
        overlap = False
        for kept in selected:
            if spans_overlap(span, kept):
                overlap = True
                break
        if not overlap:
            selected.append(span)

    return sorted(selected, key=lambda x: x["start"])


def generate_candidate_spans(doc, use_ner=True, use_noun_chunks=True):
    spans = []

    if use_ner:
        for ent in doc.ents:
            spans.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })

    if use_noun_chunks:
        for chunk in doc.noun_chunks:
            spans.append({
                "text": chunk.text,
                "label": "NOUN_CHUNK",
                "start": chunk.start_char,
                "end": chunk.end_char
            })

    unique_spans = []
    seen = set()
    for s in spans:
        key = (s["start"], s["end"])
        if key not in seen:
            seen.add(key)
            unique_spans.append(s)

    unique_spans = remove_overlapping_spans(unique_spans)

    for s in unique_spans:
        s["text"] = clean_span_text(s["text"])

    return unique_spans


def get_span_root(doc, start_char, end_char):
    span = doc.char_span(start_char, end_char, alignment_mode="expand")
    if span is None:
        return None
    return span.root


def get_dep_role(doc, span_dict):
    root = get_span_root(doc, span_dict["start"], span_dict["end"])
    if root is None:
        return "unknown"
    return root.dep_.lower()


def dependency_pair_score(doc, s1, s2):
    root1 = get_span_root(doc, s1["start"], s1["end"])
    root2 = get_span_root(doc, s2["start"], s2["end"])

    if root1 is None or root2 is None:
        return 0

    score = 0
    dep1 = root1.dep_.lower()
    dep2 = root2.dep_.lower()

    if "subj" in dep1:
        score += 2
    if "subj" in dep2:
        score += 2

    if "obj" in dep1:
        score += 1
    if "obj" in dep2:
        score += 1

    if dep1 == "pobj":
        score += 1
    if dep2 == "pobj":
        score += 1

    if root1.head.text.lower() == "with" or root2.head.text.lower() == "with":
        score += 2

    path_bonus = max(0, 5 - abs(root1.i - root2.i))
    score += path_bonus * 0.2

    return score


def is_semantically_plausible_pair(doc, s1, s2):
    dep1 = get_dep_role(doc, s1)
    dep2 = get_dep_role(doc, s2)

    if "subj" in dep1 and (dep2 in ["pobj", "dobj", "obj"] or "obj" in dep2):
        return True

    if "subj" in dep2 and (dep1 in ["pobj", "dobj", "obj"] or "obj" in dep1):
        return True

    allowed_ner_pairs = {
        ("PERSON", "ORG"),
        ("ORG", "PERSON"),
        ("PERSON", "GPE"),
        ("GPE", "PERSON"),
        ("ORG", "GPE"),
        ("GPE", "ORG"),
        ("PERSON", "NORP"),
        ("NORP", "PERSON")
    }
    if (s1["label"], s2["label"]) in allowed_ner_pairs:
        return True

    if dep1 in ["dobj", "obj"] and dep2 == "pobj":
        return False
    if dep2 in ["dobj", "obj"] and dep1 == "pobj":
        return False

    if "subj" in dep1 or "subj" in dep2:
        return True

    return False


def generate_candidate_pairs_filtered(doc, spans, max_char_distance=100, min_dep_score=2.5):
    pairs = []

    for i, s1 in enumerate(spans):
        for j, s2 in enumerate(spans):
            if i == j:
                continue

            distance = abs(s1["start"] - s2["start"])
            if distance > max_char_distance:
                continue

            score = dependency_pair_score(doc, s1, s2)

            if score < min_dep_score:
                continue

            if not is_semantically_plausible_pair(doc, s1, s2):
                continue

            pairs.append((s1, s2, score))

    return pairs