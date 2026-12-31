"""Evaluate only the frozen aux8 candidate against the verified reference."""
import argparse
import json
from pathlib import Path

import numpy as np

import phone_reach as phone
import reach_model as reach
from pilot import train_aperture as source
if __package__:
    from . import train_phone_aux as aux
else:
    import train_phone_aux as aux

REFERENCE = "71324f0ebb92fff8547dbf9fb908cf382081ef1de6bc2f3730feaf424da72b6f"
CANDIDATE = "f7b6d5011a3d71fafb701f3eb0ef3287a74941745c306e9ad38906e96e82bcfa"


def restore(path, digest):
    if source.digest(path) != digest:
        raise ValueError("Checkpoint does not match preregistered SHA-256")
    with np.load(path, allow_pickle=False) as z:
        return tuple(z[k] for k in phone.KEYS)


def main(folder, trial, report):
    if not __debug__:
        raise ValueError("Cannot skip data checks")
    if report.exists():
        raise FileExistsError(report)
    selection = json.loads((trial/"validation.json").read_bytes())
    if selection["candidate_for_review"] != "aux8.npz":
        raise ValueError("Unexpected candidate selection")
    reference = restore(phone.ASSET, REFERENCE)
    candidate = restore(trial/"aux8.npz", CANDIDATE)
    groups, commit = source.load_data(folder, reach.ROOT)
    if commit != selection["dataset"]:
        raise ValueError("Source mismatch")
    test = groups["test"]
    ref_score = aux.evaluate(reference, test)
    trial_score = aux.evaluate(candidate, test)
    veto = aux.screen(ref_score, trial_score)
    info = dict(reference_sha256=REFERENCE, candidate_sha256=CANDIDATE, dataset=commit,
                selection_sha256=source.digest(trial/"validation.json"),
                participants=source.SPLIT["test"], count=len(aux.prior.subset(test)[0]),
                reference=ref_score, candidate=trial_score, failed=veto, passed=not veto)
    source.dump(report, info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder","trial","report"):
        parser.add_argument(key, type=Path)
    main(**vars(parser.parse_args()))
