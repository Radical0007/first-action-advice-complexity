"""Recalculate held-out totals, paired intervals, finite and continuous coverage."""

from pathlib import Path
import csv
import numpy as np

HOME = Path(__file__).resolve().parent
TABLES = HOME / "menus/results"
CERT = HOME.parent / "certification"


def rows(file):
    with file.open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def main():
    ids = [g + str(i) for g in "AB" for i in range(100, 120)]
    fits = {r["fleet"]: r for r in rows(TABLES / "fleets.csv")}
    sample = {r["fleet"]: r for r in rows(TABLES / "certificates.csv")}
    cover = {r["fleet"]: r for r in rows(CERT / "continuum/cover.csv")}
    scores = {r["fleet"]: r for r in rows(CERT / "selection.csv")}
    assert sorted(fits) == sorted(cover) == sorted(sample) == sorted(scores) == ids
    perfect = []
    for tag in ids:
        fit, proof, score, checked = fits[tag], sample[tag], scores[tag], cover[tag]
        assert fit["entries"] == proof["minimum"] == checked["training_min"]
        assert int(fit["n_test"]) == 450 and proof["certified_training_pass"] == "50"
        assert int(proof["locked_training_pass"]) == (46 if tag == "A105" else 50)
        with np.load(TABLES / (tag + ".npz"), allow_pickle=False) as data:
            z = np.vstack([data["train"], data["test"]])
            assert len(np.unique(z, axis=0)) == 500 and len(data["train"]) == 50
            assert np.all(z[:, 0] == round(float(data["p0"]) * 10000))
            assert np.all(z.sum(axis=1) == np.rint(data["d"] * 10000).sum())
        if score["selected"] == "450":
            perfect.append(tag)
        if checked["rounded_original_covers_all"] == "1":
            assert tag in perfect
    assert (
        len(perfect) == 33
        and sum(int(cover[t]["rounded_original_covers_all"]) for t in perfect) == 27
    )
    assert scores["A106"]["selected"] == "449" and scores["A105"]["selected"] == "439"
    assert sum(int(r["test_checks"]) for r in sample.values()) == 50400
    rng = np.random.default_rng(20261212)
    draws = np.zeros(20000)
    for group in "AB":
        differences = [
            (int(scores[t]["selected"]) - int(scores[t]["minimax"])) / 450
            for t in ids
            if t[0] == group
        ]
        draws += rng.choice(differences, (20000, 20), replace=True).sum(axis=1) / 40
    assert np.array_equal(np.round(np.percentile(draws, [2.5, 97.5]) * 100, 2), [13.12, 20.21])
    budget = rows(TABLES / "budget.csv")
    assert len(budget) == 360
    expected = {
        "A": [[3101, 3112, 3650, 4252, 4742], [3101, 3310, 3380, 4167, 5697]],
        "B": [[4798, 4798, 5737, 6879, 8816], [4798, 4798, 5643, 8187, 8754]],
    }
    for group in "AB":
        for ix, method in enumerate(["A4C-Menu", "Priority-Portfolio-Menu"]):
            for bits in range(5):
                block = [
                    r
                    for r in budget
                    if r["group"] == group
                    and int(r["bits"]) == bits
                    and r["method"] == (method if bits else "LLF-Time")
                ]
                assert len(block) == 20 and sum(int(r["n"]) for r in block) == 9000
                assert sum(int(r["passed"]) for r in block) == expected[group][ix][bits]
    print(
        "PASS. 18,000 test plans, 50,400 decisions, 33 perfect test sets and 27 universal fitted menus."
    )


if __name__ == "__main__":
    main()
