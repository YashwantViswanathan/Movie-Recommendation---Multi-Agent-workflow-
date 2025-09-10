# agents/manager.py
from .base_agent import BaseAgent
import random

class Manager(BaseAgent):
    def __init__(self, name="Manager", config=None, agents=None, llm=None):
        super().__init__(name, config=config)
        self.agents = agents or {}
        self.llm = llm

    def run(self, task):
        """
        task: dict with keys: 'type' ('rating'/'sequential'/'explain'/'chat'), 'user_id', 'candidates', ...
        Manager will:
         - call Analyst for user/item analysis
         - call Searcher if extra info needed
         - produce an answer (ranking or rating)
         - optionally run Reflector and iterate
        """
        # 1. interpret the task
        user_id = task.get('user_id')
        candidates = task.get('candidates', [])
        role_out = {}
        if 'analyst' in self.agents:
            analyst = self.agents['analyst']
            role_out['analysis'] = analyst.run(user_id=user_id)
        # Simple baseline ranking: popularity among candidates from interactions (could be improved)
        if self.agents.get('analyst') and self.agents['analyst'].interactions_df is not None:
            df = self.agents['analyst'].interactions_df
            pop = df[df.itemId.isin(candidates)].groupby('itemId').rating.mean().sort_values(ascending=False)
            ranking = pop.index.tolist()
            # append remaining candidates randomly
            remaining = [c for c in candidates if c not in ranking]
            random.shuffle(remaining)
            ranking.extend(remaining)
        else:
            ranking = candidates[:]
        answer = {"ranking": ranking, "meta": role_out}
        # call reflector if present
        if 'reflector' in self.agents:
            refl = self.agents['reflector']
            ref_out = refl.run(manager_answer=answer, context=role_out.get('analysis'))
            # If reflector found issues, try a second pass (very simple rule)
            if ref_out.get('issues'):
                # tweak: move top popular item to top (no-op here)
                pass
            answer['reflection'] = ref_out
        return answer

