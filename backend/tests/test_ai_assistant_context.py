import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

from app.api.v1.routes import ai
from app.api.v1.routes.ai import AssistantRequest, ask_fitness_assistant
from app.api.v1.routes.analyses import AnalysisResponse
from app.schemas.assistant import AssistantReply, FitnessContextFact
from app.cv.contracts import MistakeResult


class FakeAnalysisService:
    def __init__(self, history):
        self.history = history
        self.requested_user = None

    async def list_for_user(self, *, user_id, limit, offset, exercise_key):
        self.requested_user = user_id
        return self.history


class FakeAssistantService:
    def __init__(self):
        self.context = None

    def answer(self, question, context, history=None):
        self.context = context
        return AssistantReply(answer="ركز على ثبات الحركة.")


def completed_analysis(analysis_id, mistakes, status="completed"):
    return AnalysisResponse(
        analysis_id=analysis_id,
        exercise_key="shoulder_press",
        status=status,
        created_at=datetime.now(timezone.utc),
        total_reps=3,
        overall_score=82.0,
        mistakes=mistakes,
    )


def test_assistant_receives_owned_analysis_mistakes_and_respects_fact_limits(monkeypatch):
    long_message = "خطأ في وضع الذراع " + ("تفصيل " * 100)
    analysis_service = FakeAnalysisService([
        completed_analysis("owned-analysis", [
            MistakeResult(code="elbow_flare", message=long_message, occurrences=4),
        ]),
        completed_analysis("unfinished-analysis", [
            MistakeResult(code="ignored", message="لا يضاف التحليل غير المكتمل", occurrences=2),
        ], status="processing"),
    ])
    assistant_service = FakeAssistantService()
    monkeypatch.setattr(ai, "_enforce_ai_rate_limit", lambda user_id: None)
    monkeypatch.setattr(ai, "get_assistant_service", lambda: assistant_service)

    asyncio.run(ask_fitness_assistant(
        AssistantRequest(question="إيه الأخطاء اللي أركز عليها؟"),
        SimpleNamespace(id="user-123"),
        analysis_service,
    ))

    assert analysis_service.requested_user == "user-123"
    facts = assistant_service.context
    mistake_fact = next(fact for fact in facts if "_mistake_0" in fact.id)
    assert mistake_fact.id == "owned-analysis_mistake_0"
    assert "تكررت 4 مرة" in mistake_fact.statement
    assert "التفاصيل" not in mistake_fact.statement or len(mistake_fact.statement) <= 500
    assert all(len(fact.id) <= 80 for fact in facts)
    assert all(len(fact.statement) <= 500 for fact in facts)
    assert not any(fact.id.startswith("unfinished-analysis") for fact in facts)


def test_fitness_context_fact_schema_bounds_text():
    fact = FitnessContextFact(id="mistake", statement="حافظ على وضع الكوع.")
    assert len(fact.id) <= 80
    assert len(fact.statement) <= 500
