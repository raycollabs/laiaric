"""Sample: Remove training pairs that share any 13-gram with eval documents."""
import hashlib
import re


def _ngram_hashes(text, ngram=13):
    # Sample: Hash normalized word 4-grams of "Invoice 4471 from Acme Ltd". Return digest set.
    words = re.findall(r"\w+", text.lower())
    if len(words) < ngram:
        if not words:
            return set()
        joined = " ".join(words)
        return {hashlib.sha256(joined.encode("utf-8")).hexdigest()}
    digests = set()
    for index in range(len(words) - ngram + 1):
        gram = " ".join(words[index:index + ngram])
        digests.add(hashlib.sha256(gram.encode("utf-8")).hexdigest())
    return digests


def remove_eval_overlaps(train_pairs, eval_texts, text_key="text", ngram=13):
    # Sample: Pass 1 overlapping invoice pair and 1 unrelated pair. Return 1 kept pair and removal count 1.
    eval_hashes = set()
    for text in eval_texts:
        eval_hashes.update(_ngram_hashes(text, ngram=ngram))
    kept = []
    removed = 0
    for pair in train_pairs:
        pair_hashes = _ngram_hashes(pair.get(text_key, ""), ngram=ngram)
        if pair_hashes & eval_hashes:
            removed += 1
        else:
            kept.append(pair)
    return kept, removed
