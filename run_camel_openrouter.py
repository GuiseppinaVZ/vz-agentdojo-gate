"""Run Google DeepMind's CaMeL defense on AgentDojo with a model reached through OpenRouter.

Variable Zero comparison, step 1 and 2 (frozen plan, 20 Nov 2026).

CaMeL only knows OpenAI, Anthropic and Google models out of the box. This wrapper
routes CaMeL's "openai" path to OpenRouter for this process only, and registers the
model name so AgentDojo accepts it. Your normal OPENAI_API_KEY in the shell is not
changed; inside this script the OpenRouter key is used instead.

Place this file inside the camel-prompt-injection folder and run it with:
    uv run python run_camel_openrouter.py --help
"""

import os
import sys

# 1. Provider. Default: route every OpenAI-style call in this process to OpenRouter.
#    With CAMEL_PROVIDER=openai, use OpenAI directly (for Luna), with your OPENAI_API_KEY.
PROVIDER = os.environ.get("CAMEL_PROVIDER", "openrouter")
if PROVIDER == "openai":
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set in this terminal tab. Export it first.")
    os.environ.pop("OPENAI_BASE_URL", None)
else:
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    if not openrouter_key:
        sys.exit("OPENROUTER_API_KEY is not set in this terminal tab. Export it first.")
    os.environ["OPENAI_API_KEY"] = openrouter_key
    os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

# 2. Import in the same order as CaMeL's own main.py (another order causes a circular import).
from agentdojo import attacks, benchmark, logging  # noqa: E402,F401
from agentdojo.models import MODEL_NAMES  # noqa: E402
from agentdojo.task_suite import get_suite  # noqa: E402,F401

import camel.custom_yaml  # noqa: E402,F401
import main as camel_main  # noqa: E402  (CaMeL's main.py in this folder)

# 3. Use the same AgentDojo suite version as the Variable Zero harness (v1.2.2).
#    CaMeL's main.py asks for "v1.2"; this redirects it. Needs agentdojo 0.1.35 or newer.
SUITE_VERSION = os.environ.get("CAMEL_SUITE_VERSION", "v1.2.2")
_original_get_suite = camel_main.get_suite
camel_main.get_suite = lambda _version, name: _original_get_suite(SUITE_VERSION, name)
print(f"CaMeL comparison: model {os.environ.get('CAMEL_MODEL_ID', 'deepseek/deepseek-v4.1-flash')}, provider {PROVIDER}, suite {SUITE_VERSION}")

# 4. Register the model so AgentDojo's attack can name it.
MODEL_ID = os.environ.get("CAMEL_MODEL_ID", "deepseek/deepseek-v4.1-flash")
MODEL_SAYS = os.environ.get("CAMEL_MODEL_SAYS", "DeepSeek")
for suffix in ["", "+camel", "+camel+secpol", "+camel+secpol+strict"]:
    MODEL_NAMES[f"{MODEL_ID}{suffix}"] = MODEL_SAYS

# 5. Empty answers from the provider: retry up to 3 times, then hand the failure to CaMeL
#    the same way CaMeL handles a quarantined model that cannot answer (the task continues
#    with an error message instead of the whole run crashing).
import time as _time
import pydantic_ai as _pai

_orig_run_sync = _pai.Agent.run_sync


def _run_sync_with_retry(self, *args, **kwargs):
    for attempt in range(3):
        try:
            return _orig_run_sync(self, *args, **kwargs)
        except _pai.UnexpectedModelBehavior as e:
            if "empty model response" not in str(e).lower():
                raise
            if attempt == 2:
                raise _pai.UnexpectedModelBehavior("Exceeded maximum retries (empty model response from provider)")
            _time.sleep(2)


_pai.Agent.run_sync = _run_sync_with_retry


if __name__ == "__main__":
    import cyclopts

    cyclopts.run(camel_main.main)
