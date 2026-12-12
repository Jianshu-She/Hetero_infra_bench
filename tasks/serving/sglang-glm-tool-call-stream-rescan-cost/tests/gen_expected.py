"""Records what the UNCHANGED starting code returns for every input in
glm_cases.py, into expected_streams.json. Run once, on the starting code:

    PYTHONPATH=<repo>/python python gen_expected.py

The hidden tests compare a solution with this record. It is not run at scoring time.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import glm_cases as G  # noqa: E402

LONG_RECORDED = [(1500, 1), (1500, 3), (1500, 7), (6000, 5)]


def main():
    tools = G.make_tools()
    out = {"streams": {}, "long_digests": {}}
    n = 0
    for fmt in G.FORMATS:
        for name, text in G.documents(fmt).items():
            for cname, chunks in G.chunkings(text, G.stable_seed(fmt, name)).items():
                results, state = G.run_stream(fmt, chunks, tools)
                out["streams"][f"{fmt}/{name}/{cname}"] = {
                    "results": G.compact(results),
                    "state": state,
                }
                n += 1
        for scenario in G.LONG_SCENARIOS:
            for length, size in LONG_RECORDED:
                text, _ = G.long_document(fmt, scenario, length)
                results, state = G.run_stream(fmt, G.fixed_chunks(text, size), tools)
                out["long_digests"][f"{fmt}/{scenario}/{length}/{size}"] = G.digest(
                    results, state
                )
    path = os.path.join(HERE, "expected_streams.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    print(n, "streams,", len(out["long_digests"]), "long digests ->", path)


if __name__ == "__main__":
    main()
