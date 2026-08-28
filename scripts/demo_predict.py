"""Print predictions for five hand-chosen example URLs (not from the test set).

Three look like ordinary sites (HTTPS host-only pages); two look like
phishing-style strings. Stdout is also written to
``results/example_app_output.txt`` so the README can quote it.

Note: PhiUSIIL legitimate URLs are mostly host-only homepages. A real
article URL such as ``https://www.wikipedia.org/wiki/Machine_learning``
is typically scored as phishing by this model because extra path slashes
are rare in the legitimate class. That behaviour is a dataset limitation,
not an app bug.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import load_bundle, predict_url

EXAMPLES = [
    ("legit-looking", "https://www.wikipedia.org"),
    ("legit-looking", "https://www.bbc.co.uk"),
    ("legit-looking", "https://www.google.com"),
    ("phishing-looking", "http://192.168.4.20/secure/paypal/login/verify-account"),
    (
        "phishing-looking",
        "http://bit.ly/confirm-password-update@free-wallet-bonus.example",
    ),
]


def format_report() -> str:
    bundle = load_bundle()
    lines = [
        f"model: {bundle.get('model_name')}",
        f"selection: {bundle.get('selection_rule')}",
        "-" * 72,
    ]
    for kind, url in EXAMPLES:
        rec = predict_url(url, bundle=bundle)
        prob = rec["phishing_probability"]
        prob_s = "n/a" if prob is None else f"{prob:.4f}"
        flags = rec["suspicious"] or ["(none)"]
        lines.extend(
            [
                f"kind: {kind}",
                f"url: {url}",
                f"prediction: {rec['prediction']}",
                f"P(phishing): {prob_s}",
                "flags: " + "; ".join(flags),
                "-" * 72,
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    text = format_report()
    out = ROOT / "results" / "example_app_output.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
