import json 
from openai import OpenAI

client = OpenAI()

JUDGE_SYSTEM = """" You are an expert evaluator for AI-generated software artefacts.
You will be given a rubric and an artefact to score.
 
Respond ONLY with a JSON object:
{
  "score": 0-100,
  "passed": true or false,
  "issues": ["specific problem 1", "specific problem 2"],
  "strengths": ["what was done well 1", "what was done well 2"],
  "reasoning": "2-3 sentence overall explanation"
}
 
Be concrete and specific — no vague praise or criticism.
Respond ONLY with valid JSON. No markdown fences.
"""
def call_judge(
        rubric: str,
        content: str,
        pass_threshold: int = 70,
) -> dict:
    """
    Call GPT-4o as an impartial judge

    Args:
        rubric: What to look for — criteria, expectations, red flags.
        content: The agent output to evaluate (serialised as a string)
        pass_threshold: Minimum score to set passed=True(default 70)

        Returns:
            EvalResult dict.
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content":f"RUBRIC:\n{rubric}\n\nARTEFACT TO EVALUATE:\n{content}"},
        ],
        temperature=0,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    result = json.loads(raw)

    result["passed"] = result.get("score", 0) >= pass_threshold

    return result