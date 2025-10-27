from dataclasses import dataclass


@dataclass
class EncoderRefresh:
    interval: int = 5
    duration: int = 1
    warmup: int = 0

    def should_refresh(self, episode: int) -> bool:
        if episode < self.warmup:
            return False
        if self.interval <= 0:
            return False
        phase = (episode - self.warmup) % self.interval
        return phase < self.duration

