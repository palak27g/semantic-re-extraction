from src.ner_utils import nlp, generate_candidate_spans, generate_candidate_pairs_filtered
from src.re_model import predict_relation_with_confidence


def mark_entities(text, ent1_start, ent1_end, ent2_start, ent2_end):
    entities = sorted(
        [
            ("E1", ent1_start, ent1_end),
            ("E2", ent2_start, ent2_end)
        ],
        key=lambda x: x[1],
        reverse=True
    )

    marked_text = text
    for label, start, end in entities:
        marked_text = (
            marked_text[:start]
            + f"[{label}] "
            + marked_text[start:end]
            + f" [/{label}]"
            + marked_text[end:]
        )

    return marked_text


def deduplicate_bidirectional_relations(results):
    best = {}

    for r in results:
        pair_key = tuple(sorted([
            (r["subject"], r["subject_type"]),
            (r["object"], r["object_type"])
        ]))

        if pair_key not in best or r["confidence"] > best[pair_key]["confidence"]:
            best[pair_key] = r

    return list(best.values())


def full_relation_extraction_pipeline(text, confidence_threshold=0.6, max_char_distance=100, min_dep_score=2.5):
    doc = nlp(text)

    spans = generate_candidate_spans(doc, use_ner=True, use_noun_chunks=True)
    pairs = generate_candidate_pairs_filtered(
        doc,
        spans,
        max_char_distance=max_char_distance,
        min_dep_score=min_dep_score
    )

    results = []

    for s1, s2, dep_score in pairs:
        marked_text = mark_entities(
            text,
            s1["start"], s1["end"],
            s2["start"], s2["end"]
        )

        relation, confidence = predict_relation_with_confidence(marked_text)

        if relation != "Other" and confidence >= confidence_threshold:
            results.append({
                "subject": s1["text"],
                "subject_type": s1["label"],
                "object": s2["text"],
                "object_type": s2["label"],
                "relation": relation,
                "confidence": round(confidence, 4),
                "dep_score": round(dep_score, 2),
                "marked_text": marked_text
            })

    results = deduplicate_bidirectional_relations(results)
    results = sorted(results, key=lambda x: (x["confidence"], x["dep_score"]), reverse=True)

    return results