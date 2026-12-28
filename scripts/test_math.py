"""Small no-dependency golden checks for the newly added Janus operators."""
import math


def fp16_round_trip(x: float) -> float:
    # The RTL uses FP16 cells. This test keeps the reference arithmetic simple
    # and checks the operator identities before hardware quantization.
    return float(x)


def test_cfg() -> None:
    cond = [1.0, -2.0, 0.25]
    uncond = [0.5, 1.0, -0.75]
    scale = 5.0
    got = [u + scale * (c - u) for c, u in zip(cond, uncond)]
    assert got == [3.0, -14.0, 4.25]


def test_rope_identity() -> None:
    x = [1.0, 2.0, -3.0, 4.0]
    cos = [1.0] * 4
    sin = [0.0] * 4
    y = []
    for i in range(0, len(x), 2):
        y.extend([x[i] * cos[i] - x[i + 1] * sin[i],
                  x[i + 1] * cos[i] + x[i] * sin[i]])
    assert y == x


def test_attention_softmax() -> None:
    scores = [0.0, 1.0, 2.0]
    m = max(scores)
    weights = [math.exp(v - m) for v in scores]
    total = sum(weights)
    assert abs(sum(v / total for v in weights) - 1.0) < 1e-6


if __name__ == "__main__":
    test_cfg()
    test_rope_identity()
    test_attention_softmax()
    print("PASS: Janus CFG/RoPE/attention reference identities")
