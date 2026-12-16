"""Quick connectivity check: sends one tiny request to each configured model.

  python check_connection.py
"""
import warnings

warnings.filterwarnings("ignore")

import litellm

from mathset import config

for label, model_id in [("main", config.MAIN_MODEL_ID), ("writer", config.WRITER_MODEL_ID),
                        ("guard", config.GUARD_MODEL_ID)]:
    name = f"{config.LLM_MODEL_PREFIX}{model_id}"
    try:
        resp = litellm.completion(
            model=name, api_base=config.LLM_API_BASE, api_key=config.LLM_API_KEY,
            messages=[{"role": "user", "content": "Reply with the single word OK."}],
            max_tokens=200, timeout=60,
        )
        print(f"[OK]   {label:6} {name}: {resp.choices[0].message.content!r}")
    except Exception as exc:
        print(f"[FAIL] {label:6} {name}: {type(exc).__name__}: {str(exc)[:200]}")

print("\nIf every model fails: check LLM_API_BASE and the key in .env, and try "
      "LLM_MODEL_PREFIX=openai/responses/.")
