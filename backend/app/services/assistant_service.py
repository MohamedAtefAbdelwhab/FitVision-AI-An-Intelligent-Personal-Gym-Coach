"""Purpose: answer fitness questions using Gemini and only server-authorized user-history facts."""
import json

from app.integrations.gemini import GeminiClient
from app.schemas.assistant import AssistantReply, AssistantTurn, FitnessContextFact


class FitnessAssistantService:
    """The caller must load context for the authenticated user before calling this service."""

    def __init__(self, gemini: GeminiClient | None = None) -> None:
        self._gemini = gemini or GeminiClient()

    def answer(
        self,
        question: str,
        authorized_context: list[FitnessContextFact] | None = None,
        history: list[AssistantTurn] | None = None,
    ) -> AssistantReply:
        """Answer general questions, with personal claims limited to the provided facts."""
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        context = authorized_context or []
        recent_turns = history or []
        prompt = f"""أنت مساعد لياقة بدنية. أجب بالمصري وباختصار ووضوح.
يمكنك الإجابة عن أسئلة اللياقة العامة بمعلومات عامة، مع تجنب التشخيص الطبي.
لو السؤال عن تاريخ المستخدم أو تقدمه، استخدم الحقائق الشخصية المرفقة فقط.
ممنوع اختراع جلسات أو درجات أو أخطاء أو نسب تحسن. إذا لم تكفِ الحقائق، قل ذلك بوضوح.
عند استخدام حقيقة شخصية، ضع معرفها في based_on. لا تخترع معرفات.

الرسائل الأخيرة في المحادثة (للسياق فقط، ولا تعتبرها حقائق عن سجل التمرين):
{json.dumps([turn.model_dump() for turn in recent_turns], ensure_ascii=False)}

سؤال المستخدم:
{question}

حقائق شخصية مصرح بها من الخادم:
{json.dumps([fact.model_dump() for fact in context], ensure_ascii=False)}
"""
        reply = self._gemini.generate_structured(prompt, AssistantReply)
        allowed_ids = {fact.id for fact in context}
        unknown_ids = set(reply.based_on) - allowed_ids
        if unknown_ids:
            raise ValueError(f"Assistant referenced unauthorized context IDs: {sorted(unknown_ids)}")
        return reply
