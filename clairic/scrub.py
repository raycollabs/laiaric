"""Sample: Reject C:\\Users\\rigmain\\Documents\\note.txt, scrub email and phone strings, and remove duplicate texts."""
import re
from datasketch import MinHash, MinHashLSH

FORBIDDEN_DIR_NAMES = ("documents", "my documents")
FORBIDDEN_FILE_PATTERNS = ("set-anthropic-key.cmd", "set-gemini-key.cmd", "set-deepseek-key.cmd", "set-relace-key.cmd")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}")
SECRET_RE = re.compile(r"(?:sk-ant-[A-Za-z0-9_-]{10,}|AIza[0-9A-Za-z_-]{20,}|hf_[A-Za-z0-9]{15,})")


def assert_safe_source_path(raw_path):
    # Sample: Pass C:\\Users\\rigmain\\Documents\\note.txt. Raise ValueError PRIVATE_PATH_FORBIDDEN.
    parts = [part.lower() for part in re.split(r"[\\/]+", str(raw_path)) if part]
    if any(part in FORBIDDEN_DIR_NAMES for part in parts):
        raise ValueError(f"PRIVATE_PATH_FORBIDDEN: {raw_path}")
    filename = parts[-1] if parts else ""
    if filename in FORBIDDEN_FILE_PATTERNS or "private" in parts:
        raise ValueError(f"PRIVATE_PATH_FORBIDDEN: {raw_path}")
    return str(raw_path)


def scrub_pii(text):
    # Sample: Pass "Mail dev@acme.example or call 555-123-4567." Return text with [EMAIL] and [PHONE].
    cleaned = SECRET_RE.sub("[SECRET]", text)
    cleaned = EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = PHONE_RE.sub("[PHONE]", cleaned)
    return cleaned


def deduplicate_texts(records, text_key="text", threshold=0.85, num_perm=64):
    # Sample: Pass 2 near-identical invoice strings. Return 1 kept record.
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept = []
    for idx, item in enumerate(records):
        text = item.get(text_key, "")
        tokens = set(re.findall(r"\w+", text.lower()))
        mh = MinHash(num_perm=num_perm)
        for token in tokens or {""}:
            mh.update(token.encode("utf-8"))
        if lsh.query(mh):
            continue
        lsh.insert(str(idx), mh)
        kept.append(item)
    return kept
