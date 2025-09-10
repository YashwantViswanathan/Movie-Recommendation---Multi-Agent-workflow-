# agents/interpreter.py
from .base_agent import BaseAgent

class Interpreter(BaseAgent):
    def __init__(self, name="Interpreter", config=None, summarizer=None):
        super().__init__(name, config=config)
        self.summarizer = summarizer

    def run(self, conversation_history):
        # Truncate and summarize the last few turns
        last = '\n'.join(conversation_history[-6:])
        if self.summarizer:
            summary = self.summarizer(last)
        else:
            # simple heuristic: return last user utterance as the task prompt
            summary = conversation_history[-1] if conversation_history else ""
        return {"task_prompt": summary}

