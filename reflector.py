# agents/reflector.py
from .base_agent import BaseAgent
import json
import pandas as pd
import numpy as np
from typing import Any

def _short_repr(obj: Any, max_chars: int = 400):
    """
    Produce a short readable representation for nested objects so we don't blast the LLM with raw DataFrames.
    """
    try:
        # Primitive types
        if obj is None:
            return "null"
        if isinstance(obj, (str, int, float, bool)):
            s = str(obj)
            return s if len(s) <= max_chars else s[:max_chars] + "..."
        # pandas DataFrame / Series
        if isinstance(obj, pd.DataFrame):
            try:
                return obj.head(3).to_dict(orient="records")
            except Exception:
                return f"<DataFrame rows={len(obj)} cols={obj.shape[1]}>"
        if isinstance(obj, pd.Series):
            try:
                return obj.head(10).to_list()
            except Exception:
                return f"<Series len={len(obj)}>"
        # numpy
        if isinstance(obj, (np.ndarray,)):
            return f"<ndarray shape={obj.shape} dtype={obj.dtype}>"
        # dicts / lists: recursively shorten
        if isinstance(obj, dict):
            short = {}
            for k, v in list(obj.items())[:30]:
                short[k] = _short_repr(v, max_chars=max_chars//4)
            return short
        if isinstance(obj, (list, tuple)):
            # attempt to detect lists of small dicts containing 'title' or 'summary'
            short_list = []
            for i, v in enumerate(obj[:20]):
                short_v = _short_repr(v, max_chars=max_chars//6)
                short_list.append(short_v)
            return short_list
        # fallback to string of type
        s = str(obj)
        return s if len(s) <= max_chars else s[:max_chars] + "..."
    except Exception:
        return f"<unserializable {type(obj)}>"

class Reflector(BaseAgent):
    def __init__(self, name="Reflector", config=None, llm=None):
        super().__init__(name, config=config)
        self.llm = llm  # optional lightweight generation model for reflection

    def run(self, manager_answer, context=None):
        """
        Returns a dict:
          { "issues": [...], "suggestion": "<string>" }
        """
        issues = []
        # Basic checks:
        if isinstance(manager_answer, dict) and 'ranking' in manager_answer:
            ranking = manager_answer['ranking']
            if not ranking:
                issues.append("Empty ranking returned.")
            if len(set(ranking)) != len(ranking):
                issues.append("Duplicate items in ranking.")

        # Build a clean, short prompt for the LLM
        # sanitize manager_answer and context
        safe_manager = _short_repr(manager_answer, max_chars=800)
        safe_context = _short_repr(context, max_chars=1600)

        prompt = (
            "You are a concise assistant that inspects a recommender system answer.\n\n"
            "Manager answer (short):\n"
            f"{json.dumps(safe_manager, default=str, indent=2)}\n\n"
            "Context / Analysis (short):\n"
            f"{json.dumps(safe_context, default=str, indent=2)}\n\n"
            "Task: List issues (if any) with this answer in bullet form, and then give up to 3 concise suggestions "
            "to improve the recommendation (each suggestion 1-2 short sentences). "
            "If there are no issues, state 'No issues found.'\n"
        )

        suggestion = None
        if self.llm:
            try:
                # use adapter's default max_new_tokens; adjust if adapter supports it as second arg
                suggestion = self.llm(prompt, max_new_tokens=150)
                # suggestion may be returned as a string
                if isinstance(suggestion, (list, dict)):
                    suggestion = str(suggestion)
            except Exception as e:
                suggestion = f"<LLM generation failed: {e}>"
        else:
            # rule-based suggestion if no LLM
            if issues:
                suggestion = " | ".join(issues[:3])
            else:
                suggestion = "No issues found."

        return {"issues": issues, "suggestion": suggestion}
