# agents/base_agent.py
from abc import ABC, abstractmethod

class BaseAgent(ABC):
    def __init__(self, name, config=None):
        self.name = name
        self.config = config or {}

    @abstractmethod
    def run(self, **kwargs):
        """Run the agent for a given subtask. Return a dict with 'text' and optional structured fields."""
        pass

