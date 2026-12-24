from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(1729, ge=0, lt=2**32)
    version: str = Field(min_length=1)
    protocol: Literal["planner", "extended"] = "planner"
    prompt: Literal["basic", "guided", "checklist"] = "basic"
    policy_tokenizer: str = ".runtime/Qwen3-4B"
    families: PositiveInt = 128
    bundle_variants: bool = False
    heldout: int = Field(12, ge=4)
    variants: list[Literal["direct", "progressive", "ambiguous", "recovery"]] = [
        "direct",
        "progressive",
        "ambiguous",
        "recovery",
    ]
    stages: list[Literal[1, 2, 3, 4]] = [1, 2, 3, 4]
    lengths: tuple[PositiveInt, PositiveInt] = (2, 22)
    depth: tuple[int, int] = (1, 6)
    tools: tuple[PositiveInt, PositiveInt] = (2, 10)
    branches: tuple[int, int] = (0, 4)
    events: tuple[int, int] = (0, 3)
    checks: tuple[int, int] = (0, 2)
    missing: tuple[int, int] = (0, 3)
    distractions: tuple[int, int] = (0, 3)
    changes: list[Literal["stock", "policy", "delay", "correction"]] = [
        "stock",
        "policy",
        "delay",
        "correction",
    ]
    exploration: float = Field(0.15, gt=0, lt=1)
    replay: float = Field(0.15, gt=0, lt=1)
    samples: int = Field(3, ge=2)
    policy_samples: PositiveInt = 1
    concurrency: PositiveInt = 16
    retries: int = Field(2, ge=0)
    action_tokens: PositiveInt = 96
    temperature: float = Field(0.85, gt=0, le=2)
    constrained_roles: list[Literal["teacher", "policy", "judge"]] = ["teacher", "judge"]
    teacher_calculator: bool = True
    alternatives: int = Field(4, ge=2)
    nodes: PositiveInt = 2
    repeats: int = Field(3, ge=2)
    stability: float = Field(1.0, gt=0.5, le=1)
    min_quality: float = Field(0.8, ge=0, le=1)
    lexical: float = Field(0.86, gt=0, lt=1)
    semantic: float = Field(0.995, gt=0, le=1)
    chain_cap: PositiveInt = 64
    endpoints: dict[str, tuple[str, str]]
    guided: bool = True
    filtering: bool = True
    repair: bool = True
    adaptive: bool = True

    @model_validator(mode="after")
    def validate_generation(self):
        if self.protocol == "planner" and self.bundle_variants:
            raise ValueError("Interaction bundles require the extended protocol")
        if not self.stages or not self.changes or not self.variants or self.replay + self.exploration >= 1:
            raise ValueError("Invalid sampling support")
        if any(len(set(items)) != len(items) for items in (self.variants, self.changes, self.stages)):
            raise ValueError("Duplicate sampling controls")
        if set(self.endpoints) != {"teacher", "policy", "judge", "embedding"}:
            raise ValueError("Configure all four model endpoints")
        for key, maximum in {
            "lengths": 100,
            "depth": 10,
            "tools": 20,
            "branches": 4,
            "events": 3,
            "checks": 2,
            "missing": 3,
            "distractions": 3,
        }.items():
            low, high = getattr(self, key)
            if not 0 <= low <= high <= maximum:
                raise ValueError(key)
        return self
