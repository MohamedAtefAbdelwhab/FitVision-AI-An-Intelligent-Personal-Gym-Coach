"""Purpose: turn persisted CV evidence into a grounded Egyptian Arabic report and spoken transcript."""
import json

from app.integrations.gemini import GeminiClient
from app.schemas.ai import AnalysisFacts, EvidenceFact, ReportPoint, WorkoutReport


class ReportService:
    """Generate explanations from server-loaded CV facts; never evaluate the video itself."""

    def __init__(self, gemini: GeminiClient | None = None) -> None:
        self._gemini = gemini or GeminiClient()

    @staticmethod
    def _facts_with_summary(facts: AnalysisFacts) -> list[EvidenceFact]:
        evidence = list(facts.evidence)
        known = {fact.id for fact in evidence}
        if facts.total_reps is not None and "total_reps" not in known:
            evidence.append(EvidenceFact(id="total_reps", statement=f"عدد التكرارات المسجل: {facts.total_reps}"))
        if facts.overall_score is not None and "overall_score" not in known:
            evidence.append(EvidenceFact(id="overall_score", statement=f"الدرجة المسجلة: {facts.overall_score:g} من 100"))
        return evidence

    def generate(self, facts: AnalysisFacts) -> WorkoutReport:
        """Create the report using only the facts supplied by the authorized backend caller."""
        evidence = self._facts_with_summary(facts)
        if not evidence:
            raise ValueError("Cannot create a grounded report without stored CV facts")
        allowed_ids = {fact.id for fact in evidence}
        prompt = f"""أنت مساعد لياقة يشرح تقرير تمرين بعد انتهائه باللهجة المصرية.
اكتب شرحًا بسيطًا ومشجعًا بناءً على الأدلة المرفقة فقط.
ممنوع اختراع عدد تكرارات أو درجة أو خطأ أو ملاحظة غير موجودة في الأدلة.
كل نقطة في التقرير لازم تشير إلى evidence_ids صحيحة من القائمة.
استخدم coaching_cue فقط إذا كان موجودًا للدليل نفسه. لا تضف نصائح طبية.
لو البيانات لا تثبت نقطة إيجابية أو تحسين، اترك القائمة المناسبة فارغة بدل التخمين.
اكتب نصًا طبيعيًا قصيرًا يصلح للقراءة الصوتية. لا تقرأ معرفات الأدلة.

بيانات التمرين:
{json.dumps({'exercise_key': facts.exercise_key, 'exercise_name': facts.exercise_name}, ensure_ascii=False)}

الأدلة:
{json.dumps([fact.model_dump(exclude_none=True) for fact in evidence], ensure_ascii=False)}
"""
        report = self._gemini.generate_structured(prompt, WorkoutReport)
        return report.validate_evidence(allowed_ids)

    @staticmethod
    def spoken_text(report: WorkoutReport) -> str:
        """Return the transcript intended for the TTS provider."""
        return report.as_spoken_text()
