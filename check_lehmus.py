"""Quick connectivity check for Lehmus AI. Run this first (on the University
network or VPN): it sends one tiny request to each configured model.

  python check_lehmus.py
"""
import warnings

warnings.filterwarnings("ignore")

import litellm

from mathset import config

for label, model_id in [("main", config.MAIN_MODEL_ID), ("writer", config.WRITER_MODEL_ID),
                        ("guard", config.GUARD_MODEL_ID)]:
    name = f"{config.LEHMUS_MODEL_PREFIX}{model_id}"
    try:
        resp = litellm.completion(
            model=name, api_base=config.LEHMUS_API_BASE, api_key=config.LEHMUS_API_KEY,
            messages=[{"role": "user", "content": "Reply with the single word OK."}],
            max_tokens=20, timeout=60,
        )
        print(f"[OK]   {label:6} {name}: {resp.choices[0].message.content!r}")
    except Exception as exc:
        print(f"[FAIL] {label:6} {name}: {type(exc).__name__}: {str(exc)[:200]}")

print("\nIf every model fails: check the VPN, the key in .env, and try "
      "LEHMUS_MODEL_PREFIX=openai/responses/ in .env.")
