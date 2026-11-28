"""Compare browser verdicts against the archived validator on the demo component."""

import itertools
import json
import re
import subprocess

from build_demo import ROOT, build_case
from proof_length.algebra import parse_term
from proof_length.evaluate import verify_response


NODE = """
const vm = require("node:vm");
const fs = require("node:fs");
const context = vm.createContext({});
for (const path of ["docs/case-g0170.js", "docs/demo.js"]) {
  vm.runInContext(fs.readFileSync(path, "utf8"), context, { filename: path });
}
const samples = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(samples.map(({ input, reversed }) =>
  context.verifyRewriteChain(context.REWRITE_CASE, input, reversed)
)));
"""


def samples(case, reversed_):
    start, goal = (case[key] for key in (("goal", "start") if reversed_ else ("start", "goal")))
    terms = case["graph"]
    for size in range(4):
        for intermediate in itertools.product(terms, repeat=size):
            chain = (start, *intermediate, goal)
            yield chain, "\n".join(chain), reversed_

    chain = (start, goal)
    yield chain, "  \n" + "\r\n".join(f"\t {term} " for term in chain), reversed_
    yield (goal, start), f"{goal}\n{start}", reversed_
    yield (), " \n\t ", reversed_
    for term in ("a", "constructor", "__proto__"):
        # A syntactically invalid term and an out-of-component term must be rejected.
        chain = (start, term, goal)
        yield chain, "\n".join(chain), reversed_


def main():
    case = build_case()
    inputs = [sample for direction in (False, True) for sample in samples(case, direction)]
    for direction in (False, True):
        for example in case["examples"].values():
            chain = example[::-1] if direction else example
            inputs.append((chain, "\n".join(chain), direction))

    result = subprocess.run(
        ["node", "-e", NODE],
        cwd=ROOT,
        input=json.dumps([{"input": value, "reversed": rev} for _, value, rev in inputs]),
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    browser = json.loads(result.stdout)
    for (chain, _, reversed_), verdict in zip(inputs, browser, strict=True):
        start, goal = (case[key] for key in (("goal", "start") if reversed_ else ("start", "goal")))
        max_leaves = case["maxLeaves"]
        expected = verify_response(
            json.dumps({"chain": chain}), "ok", parse_term(start, max_leaves),
            parse_term(goal, max_leaves), case["minimum"], max_leaves
        )
        match expected.status:
            case "valid":
                assert (verdict["status"], verdict["length"], verdict["excess"]) == (
                    "valid", expected.length, expected.excess
                ), (chain, verdict, expected)
            case "step":
                failing_step = int(re.search(r"Transition (\d+)", expected.detail).group(1))
                assert (verdict["status"], verdict["transition"]) == (
                    "step", failing_step
                ), (chain, verdict, expected)
            case "endpoints" | "no_chain":
                status = "empty" if expected.status == "no_chain" else "endpoints"
                assert verdict["status"] == status, (chain, verdict, expected)
            case "term_syntax":
                assert verdict["status"] == "step", (chain, verdict, expected)
            case _:
                raise AssertionError((chain, verdict, expected))
    print(f"Browser and Python checker agree on {len(inputs)} chains across both directions")


if __name__ == "__main__":
    main()
