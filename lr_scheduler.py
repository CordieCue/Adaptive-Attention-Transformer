"""Optional inverse-square-root learning-rate schedule with linear warmup."""


class NoamScheduler:
    def __init__(self, optimizer, hidden_dim: int, warmup_steps: int = 4000,
                 factor: float = 1.0):
        if hidden_dim < 1 or warmup_steps < 1 or factor <= 0:
            raise ValueError("hidden_dim, warmup_steps, and factor must be positive")
        self.optimizer = optimizer
        self.hidden_dim = hidden_dim
        self.warmup_steps = warmup_steps
        self.factor = factor
        self.step_count = 0

    def rate(self, step: int) -> float:
        if step < 1:
            return 0.0
        return (self.factor * self.hidden_dim ** -0.5
                * min(step ** -0.5, step * self.warmup_steps ** -1.5))

    def step(self) -> float:
        self.step_count += 1
        lr = self.rate(self.step_count)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        return lr
