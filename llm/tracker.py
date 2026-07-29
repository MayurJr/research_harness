import os
import datetime
import threading
from collections import defaultdict


class TokenTracker:
    def __init__(self):
        # category -> {"prompt": 0, "completion": 0}
        self.usage = defaultdict(lambda: {"prompt": 0, "completion": 0})
        self._lock = threading.Lock()

    def add(self, category: str, prompt: int, completion: int):
        with self._lock:
            self.usage[category]["prompt"] += prompt
            self.usage[category]["completion"] += completion

    def dump_to_log(self, log_dir="logs", provider: str = "unknown", model: str = "unknown"):
        """
        Write token usage and cost breakdown to a timestamped log file.

        Parameters
        ----------
        log_dir:
            Directory to write logs into.
        provider:
            Provider name, used to look up cost rates.
        model:
            Model name, included in the cost summary.
        """
        import config

        if not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"token_usage_{timestamp}.log")

        # Look up cost rates for this provider
        rates = config.COST_PER_1K_TOKENS.get(provider, {"prompt": 0.0, "completion": 0.0})

        total_prompt = 0
        total_completion = 0

        lines = []
        # Specify a logical order for the output if these categories exist
        order = ["Planning", "Extraction", "Synthesis", "Report Assembly"]
        categories = sorted(self.usage.keys(), key=lambda x: order.index(x) if x in order else 99)

        for category in categories:
            counts = self.usage[category]
            p = counts["prompt"]
            c = counts["completion"]
            total_prompt += p
            total_completion += c

            lines.append(f"{category}:")
            lines.append(f"  prompt: {p:,}")
            lines.append(f"  completion: {c:,}\n")

        lines.append("TOTAL:")
        lines.append(f"  prompt: {total_prompt:,}")
        lines.append(f"  completion: {total_completion:,}")
        lines.append(f"  total: {total_prompt + total_completion:,} tokens\n")

        # Cost estimation
        prompt_cost = (total_prompt / 1000) * rates["prompt"]
        completion_cost = (total_completion / 1000) * rates["completion"]
        total_cost = prompt_cost + completion_cost

        lines.append("COST:")
        lines.append(f"  provider: {provider} ({model})")
        lines.append(f"  prompt cost: ${prompt_cost:.6f}")
        lines.append(f"  completion cost: ${completion_cost:.6f}")
        lines.append(f"  estimated total: ${total_cost:.6f}\n")

        with open(log_file, "w") as f:
            f.write("\n".join(lines))

        return log_file


tracker = TokenTracker()
