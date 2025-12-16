from __future__ import annotations
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
from .recommender import TuningAgent

app = FastAPI(title="AutoTuning.AI - ECU Recommendation Agent", version="1.0")

agent = TuningAgent(cfg_path="config.yaml", model_path="models/xgb_model.joblib")


class RecommendRequest(BaseModel):
    # default prevents 422
    config: Dict[str, Any] = Field(default_factory=dict,
                                   description="Current ECU values (partial allowed)")
    goal: Optional[str] = Field(None,
                                description="Optional: 'minimize' or 'maximize'")


class RecommendResponse(BaseModel):
    current_score: float
    best_score: float
    deltas: Dict[str, float]
    new_config: Dict[str, float]
    rationale: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/schema")
def schema():
    return {
        "target": agent.cfg["train"]["target"],
        "direction": agent.cfg["train"]["direction"],
        "tunable_params": agent.tunable,
        "step_sizes": agent.step_sizes,
        "bounds": agent.bounds,
        "required_features": agent.feature_cols,
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):

    if req.goal:
        goal = req.goal.strip().lower()
        if goal not in ("minimize", "maximize"):
            raise HTTPException(status_code=400,
                                detail="goal must be 'minimize' or 'maximize'")
        agent.direction = goal

    # ⬇️ THIS IS THE FIX
    rec = agent.recommend(
        req.config,
        max_iters=5,
        num_candidates=10
    )

    return RecommendResponse(
        current_score=rec.current_score,
        best_score=rec.best_score,
        deltas=rec.deltas,
        new_config=rec.new_config,
        rationale=rec.rationale,
    )

@app.post("/score")
def score(req: RecommendRequest):
    s = agent._score(req.config or {})
    return {
        "score": s,
        "target": agent.cfg["train"]["target"],
        "direction": agent.direction,
    }
