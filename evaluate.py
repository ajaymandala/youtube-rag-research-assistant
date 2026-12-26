"""Small deterministic retrieval benchmark over the original practice transcripts."""
from pathlib import Path
from rag import Index, parse_captions, chunk_segments
CASES=[
    ("What is supplier OTIF?", "Supplier OTIF means"),
    ("How calculate shipping cost per shipment?", "Shipping cost per shipment equals"),
    ("What is the reorder point?", "Reorder points combine"),
    ("How does cosine similarity work?", "Cosine similarity compares"),
    ("What is prompt injection?", "Prompt injection is"),
    ("What happens if retrieval fails?", "assistant should abstain"),
    ("How is on-time delivery measured?", "On-time delivery rate measures"),
    ("What is the capital of Antarctica?", None),
]
index=Index([c for f in Path(__file__).parent.glob("sample_*.txt") for c in chunk_segments(parse_captions(f.read_text()),f.stem,max_chars=420,overlap=1)])
passed=0
for question,expected in CASES:
    hits=index.search(question,k=3,minimum=.12)
    ok=(not hits) if expected is None else any(expected.lower() in c.text.lower() for c,_ in hits)
    passed+=int(ok)
    print(f"{'PASS' if ok else 'FAIL'} | {question}")
print(f"Passed {passed}/{len(CASES)} (tiny deterministic smoke benchmark; not a production accuracy estimate).")
