"""Team 12 - generate the fixed validation (50) and test (100) configurations.

Training samples object/goal configurations at random inside the agent (shapes: cube, sphere,
cylinder; width 3-6 cm; 0.20-0.42 m from the robot base). The held-out sets below are fixed with
their own seeds and are never used for training:
  * validation: training shapes, new positions / sizes / rotations
  * test:       new positions, 1 in 4 use a capsule (a shape never seen in training) and
                sizes extend slightly beyond the training range (2.5-6.5 cm)
Run:  python tools/make_eval_configs.py
"""
import json, math, pathlib, random

R_MIN, R_MAX, MIN_SEP = 0.20, 0.42, 0.15


def polar(r, t):
    return r * math.cos(math.radians(t)), r * math.sin(math.radians(t))


def sample(rng, shape, size_lo, size_hi):
    c = dict(shape=shape, size=round(rng.uniform(size_lo, size_hi), 3),
             objR=round(rng.uniform(R_MIN, R_MAX), 3), objThetaDeg=round(rng.uniform(0, 360), 1),
             objYawDeg=round(rng.uniform(0, 360), 1))
    while True:
        c["goalR"] = round(rng.uniform(R_MIN, R_MAX), 3)
        c["goalThetaDeg"] = round(rng.uniform(0, 360), 1)
        (x1, y1), (x2, y2) = polar(c["objR"], c["objThetaDeg"]), polar(c["goalR"], c["goalThetaDeg"])
        if math.hypot(x1 - x2, y1 - y2) >= MIN_SEP:
            return c


def main():
    rv, rt = random.Random(1001), random.Random(2002)
    # Dec 2026: enlarged from 20/20 (TA feedback on the progress report: more independent layouts).
    # The first 20 of each set are identical to the progress-report sets (same seeds, same order).
    val = [sample(rv, i % 3, 0.03, 0.06) for i in range(50)]
    test = [sample(rt, 3 if i % 4 == 3 else i % 3, 0.025, 0.065) for i in range(100)]
    out = pathlib.Path(__file__).resolve().parents[1] / "ArmRobot/Assets/StreamingAssets/team12_eval_configs.json"
    out.write_text(json.dumps({"seed": 1001, "val": val, "test": test}, indent=1))
    print(f"wrote {out} ({len(val)} val, {len(test)} test)")


if __name__ == "__main__":
    main()
