# agents/searcher.py
from .base_agent import BaseAgent
import wikipedia

class Searcher(BaseAgent):
    def __init__(self, name="Searcher", config=None):
        super().__init__(name, config=config)

    def run(self, query, topk=3):
        # Use wikipedia lib to search and summarize
        try:
            hits = wikipedia.search(query, results=topk)
            summaries = []
            for h in hits:
                try:
                    page = wikipedia.page(h, auto_suggest=False)
                    summaries.append({"title": h, "summary": page.summary[:800], "url": page.url})
                except Exception:
                    continue
            return {"text": summaries}
        except Exception as e:
            return {"text": [], "error": str(e)}

